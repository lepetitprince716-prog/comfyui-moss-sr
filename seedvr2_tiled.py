from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F

VALID_COLOR_CORRECTIONS = ("lab", "wavelet", "adain", "none")


def compute_tile_coords(length: int, tile_size: int, overlap: int) -> list[int]:
    if length < 1:
        raise ValueError(f"length must be >= 1, got {length}")
    if tile_size < 64:
        raise ValueError(f"tile_size must be >= 64, got {tile_size}")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError(f"overlap must be in [0, tile_size), got overlap={overlap}, tile_size={tile_size}")
    if length <= tile_size:
        return [0]
    step = tile_size - overlap
    n_tiles = math.ceil((length - overlap) / step)
    span = length - tile_size
    return [int(round(i * span / (n_tiles - 1))) for i in range(n_tiles)]


def make_1d_cosine_weights(length: int, coords: list[int], tile_size: int) -> list[torch.Tensor]:
    n = len(coords)
    if n == 1:
        return [torch.ones(min(length, tile_size), dtype=torch.float32)]

    max_ramp = max(1, tile_size // 2)
    weights: list[torch.Tensor] = []
    for i, start in enumerate(coords):
        w = torch.ones(tile_size, dtype=torch.float32)
        if i > 0:
            ov_left = min((coords[i - 1] + tile_size) - start, max_ramp)
            if ov_left > 0:
                t = (torch.arange(ov_left, dtype=torch.float32) + 0.5) / float(ov_left)
                w[:ov_left] *= 0.5 * (1.0 - torch.cos(math.pi * t))
        if i < n - 1:
            ov_right = min((start + tile_size) - coords[i + 1], max_ramp)
            if ov_right > 0:
                t = (torch.arange(ov_right, dtype=torch.float32) + 0.5) / float(ov_right)
                w[-ov_right:] *= 0.5 * (1.0 + torch.cos(math.pi * t))
        weights.append(w)
    return weights


def _resize_bhwc(x: torch.Tensor, height: int, width: int, *, antialias: bool = False) -> torch.Tensor:
    nchw = x.permute(0, 3, 1, 2)
    kwargs = {"antialias": True} if antialias else {}
    out = F.interpolate(nchw, size=(height, width), mode="bicubic", align_corners=False, **kwargs)
    return out.permute(0, 2, 3, 1).clamp(0.0, 1.0).contiguous()


def tiled_seedvr2_upscale_bhwc(
    image: torch.Tensor,
    tile_runner: Callable[[torch.Tensor, int], torch.Tensor],
    *,
    seed: int = 0,
    tile_size: int = 1536,
    overlap: int = 256,
    prepass_2k_mix: float = 0.0,
    prepass_min_side: int = 2048,
) -> torch.Tensor:
    if image.ndim != 4:
        raise ValueError(f"Expected 4D BHWC image tensor, got shape {tuple(image.shape)}")
    batch, height, width, channels = image.shape
    if channels < 3:
        raise ValueError(f"Expected >= 3 channels, got {channels}")
    mix = float(prepass_2k_mix)
    if not (0.0 <= mix <= 1.0):
        raise ValueError(f"prepass_2k_mix must be in [0.0, 1.0], got {prepass_2k_mix}")

    orig_dtype = image.dtype
    orig_device = image.device

    # Pad odd dimensions to even so SeedVR2PostProcessing's mod-2 crop never drops a pixel.
    pad_h = height % 2
    pad_w = width % 2
    work = image[..., :3].detach().to(device="cpu", dtype=torch.float32)
    if pad_h or pad_w:
        work = F.pad(work.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h), mode="replicate").permute(0, 2, 3, 1)
    wh, ww = work.shape[1], work.shape[2]

    ys = compute_tile_coords(wh, tile_size, overlap)
    xs = compute_tile_coords(ww, tile_size, overlap)
    wys = make_1d_cosine_weights(wh, ys, tile_size)
    wxs = make_1d_cosine_weights(ww, xs, tile_size)
    single_tile = len(ys) == 1 and len(xs) == 1
    run_prepass = mix > 0.0 and max(wh, ww) > int(prepass_min_side)
    half_h = max(64, (wh // 2) & ~1)
    half_w = max(64, (ww // 2) & ~1)

    out_frames: list[torch.Tensor] = []
    for b in range(batch):
        frame = work[b : b + 1]
        frame_seed = (int(seed) + b * 1009) & 0x7FFFFFFFFFFFFFFF
        if run_prepass:
            half_in = _resize_bhwc(frame, half_h, half_w, antialias=True)
            pre_seed = (frame_seed + 10007) & 0x7FFFFFFFFFFFFFFF
            half_out = tile_runner(half_in, pre_seed).detach().to(device="cpu", dtype=torch.float32)
            half_mix = (half_in * (1.0 - mix) + half_out[:, :half_h, :half_w, :3] * mix).clamp(0.0, 1.0)
            frame = _resize_bhwc(half_mix, wh, ww, antialias=False)
        if single_tile:
            res = tile_runner(frame, frame_seed).detach().to(device="cpu", dtype=torch.float32)
            out_frames.append(res[:, :height, :width, :3])
            continue

        acc = torch.zeros((1, wh, ww, 3), dtype=torch.float32)
        wsum = torch.zeros((1, wh, ww, 1), dtype=torch.float32)
        for yi, y0 in enumerate(ys):
            th = int(wys[yi].shape[0])
            wy = wys[yi].view(1, th, 1, 1)
            for xi, x0 in enumerate(xs):
                tw = int(wxs[xi].shape[0])
                wx = wxs[xi].view(1, 1, tw, 1)
                w2d = wy * wx
                tile_in = frame[:, y0 : y0 + th, x0 : x0 + tw, :].contiguous()
                tile_seed = (frame_seed + yi * 7 + xi) & 0x7FFFFFFFFFFFFFFF
                tile_out = tile_runner(tile_in, tile_seed).detach().to(device="cpu", dtype=torch.float32)
                acc[:, y0 : y0 + th, x0 : x0 + tw, :] += tile_out[:, :th, :tw, :3] * w2d
                wsum[:, y0 : y0 + th, x0 : x0 + tw, :] += w2d

        blended = (acc / wsum.clamp_min(1e-6)).clamp(0.0, 1.0)
        out_frames.append(blended[:, :height, :width, :])

    result = torch.cat(out_frames, dim=0)
    if channels > 3:
        alpha = image[..., 3:].detach().to(device="cpu", dtype=torch.float32)
        result = torch.cat([result, alpha], dim=-1)
    return result.to(device=orig_device, dtype=orig_dtype)


def make_comfy_seedvr2_tile_runner(
    model,
    vae,
    *,
    color_correction: str = "lab",
    vae_tile_threshold: int = 1536,
) -> Callable[[torch.Tensor, int], torch.Tensor]:
    if color_correction not in VALID_COLOR_CORRECTIONS:
        raise ValueError(f"Unsupported color_correction={color_correction!r}; expected one of {VALID_COLOR_CORRECTIONS}")

    import nodes as comfy_nodes
    from comfy_extras.nodes_seedvr import (
        SeedVR2Conditioning,
        SeedVR2PostProcessing,
        SeedVR2Preprocess,
    )

    def run_tile(tile_bhwc: torch.Tensor, tile_seed: int) -> torch.Tensor:
        pre = SeedVR2Preprocess.execute(tile_bhwc)[0]
        use_tiled_vae = max(int(pre.shape[-3]), int(pre.shape[-2])) > int(vae_tile_threshold)
        if use_tiled_vae:
            latent = comfy_nodes.VAEEncodeTiled().encode(vae, pre, 512, 64, 64, 8)[0]
        else:
            latent = {"samples": vae.encode(pre)}
        cond = SeedVR2Conditioning.execute(model, latent)
        pos, neg = cond[0], cond[1]
        sampled = comfy_nodes.common_ksampler(
            model,
            int(tile_seed),
            1,
            1.0,
            "euler",
            "simple",
            pos,
            neg,
            latent,
            denoise=1.0,
        )[0]
        if use_tiled_vae:
            dec = comfy_nodes.VAEDecodeTiled().decode(vae, sampled, 512, 64, 64, 8)[0]
        else:
            dec = vae.decode(sampled["samples"])
            if dec.ndim == 5:
                dec = dec.reshape(-1, dec.shape[-3], dec.shape[-2], dec.shape[-1])
        post = SeedVR2PostProcessing.execute(dec, tile_bhwc, color_correction)[0]
        return post

    return run_tile
