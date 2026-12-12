"""Phase-correct 2x/4x FLUX.2 latent super-resolution in unnormalized 32-channel space."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

MODEL_NAME = "Flux2-LatentSR-32ch"
RAW_SPACE = "flux2-raw32-8x"
PACKED_SPACE = "flux2-bn-packed128-16x"


def _work_float(z: Tensor) -> Tensor:
    return z if z.dtype == torch.float64 else z.float()


def _bn_stats(z: Tensor, mean: Tensor | list[float], var: Tensor | list[float], eps: float) -> tuple[Tensor, Tensor]:
    m = torch.as_tensor(mean, device=z.device, dtype=z.dtype).reshape(1, 128, 1, 1)
    v = torch.as_tensor(var, device=z.device, dtype=z.dtype).reshape(1, 128, 1, 1)
    return m, (v + eps).sqrt()


def extract_vae_bn_stats(vae_or_model) -> tuple[Tensor, Tensor, float]:
    """Extract packed 128-channel BN stats from a ComfyUI or Diffusers FLUX.2 VAE."""
    fsm = getattr(vae_or_model, "first_stage_model", vae_or_model)
    bn = getattr(fsm, "bn", None)
    if bn is None:
        raise ValueError("VAE does not expose FLUX.2 packed BatchNorm statistics (.bn)")
    eps = float(getattr(bn, "eps", getattr(getattr(fsm, "config", None), "batch_norm_eps", 1e-4)))
    return bn.running_mean.detach().float(), bn.running_var.detach().float(), eps


def unpatchify_flux2_latent(
    z128: Tensor,
    bn_mean: Tensor | list[float] | None = None,
    bn_var: Tensor | list[float] | None = None,
    eps: float = 1e-4,
) -> Tensor:
    """Invert phase-wise BN in FP32 (when provided) and unpack [B,128,H,W] -> [B,32,2H,2W] with (C, dy, dx) layout."""
    b, c, h, w = z128.shape
    if c != 128:
        raise ValueError(f"Expected packed 128-channel FLUX.2 latent, got {c} channels")
    if (bn_mean is None) != (bn_var is None):
        raise ValueError("Supply both bn_mean and bn_var, or neither")
    if bn_mean is not None and bn_var is not None:
        z128 = _work_float(z128)
        mean, std = _bn_stats(z128, bn_mean, bn_var, eps)
        z128 = z128 * std + mean
    return z128.reshape(b, 32, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, 32, 2 * h, 2 * w)


def repatchify_flux2_latent(
    z32: Tensor,
    bn_mean: Tensor | list[float] | None = None,
    bn_var: Tensor | list[float] | None = None,
    eps: float = 1e-4,
) -> Tensor:
    """Pack [B,32,2H,2W] -> [B,128,H,W] with (C, dy, dx) layout and apply phase-wise BN in FP32 (when provided)."""
    b, c, h, w = z32.shape
    if c != 32 or h % 2 or w % 2:
        raise ValueError(f"Expected 32 channels and even spatial dimensions, got {tuple(z32.shape)}")
    if (bn_mean is None) != (bn_var is None):
        raise ValueError("Supply both bn_mean and bn_var, or neither")
    z128 = z32.reshape(b, 32, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, 128, h // 2, w // 2)
    if bn_mean is not None and bn_var is not None:
        z128 = _work_float(z128)
        mean, std = _bn_stats(z128, bn_mean, bn_var, eps)
        z128 = (z128 - mean) / std
    return z128


def _haar(x: Tensor) -> tuple[Tensor, Tensor]:
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return (a + b + c + d) * 0.5, torch.stack((a - b + c - d, a + b - c - d, a - b - c + d), dim=2) * 0.5


def _match_haar_variance(src: Tensor, dst: Tensor) -> Tensor:
    ll, bands = _haar(dst)
    source_var = _haar(src)[1].var(dim=(-2, -1), correction=0, keepdim=True)
    dst_var = bands.var(dim=(-2, -1), correction=0, keepdim=True)
    gain = torch.where(dst_var > 1e-12, (source_var / dst_var.clamp_min(1e-12)).sqrt(), 1.0)
    mean = bands.mean(dim=(-2, -1), keepdim=True)
    x, y, xy = ((bands - mean) * gain + mean).unbind(2)
    phases = torch.stack((ll + x + y + xy, ll - x + y - xy, ll + x - y - xy, ll - x - y + xy), dim=2)
    return F.pixel_shuffle(phases.flatten(1, 2) * 0.5, 2)


def upscale_flux2_latent_32ch(
    z128: Tensor,
    scale_h: float,
    scale_w: float,
    mode: str = "bicubic",
    *,
    bn_mean: Tensor | list[float] | None = None,
    bn_var: Tensor | list[float] | None = None,
    eps: float = 1e-4,
    antialias: bool = False,
    match_hf_variance: bool = False,
) -> Tensor:
    """Zero-training phase-correct interpolation on the unpacked 8x FLUX.2 lattice."""
    if scale_h <= 0 or scale_w <= 0:
        raise ValueError("Scale factors must be positive")
    src = unpatchify_flux2_latent(_work_float(z128), bn_mean, bn_var, eps)
    ph, pw = z128.shape[-2:]
    size = 2 * max(1, round(ph * scale_h)), 2 * max(1, round(pw * scale_w))
    if size == src.shape[-2:]:
        return z128
    kwargs = {"align_corners": False, "antialias": antialias} if mode in ("bilinear", "bicubic") else {}
    if antialias and not kwargs:
        raise ValueError("Antialiasing requires bilinear or bicubic interpolation")
    dst = F.interpolate(src, size=size, mode=mode, **kwargs)
    if match_hf_variance:
        dst = _match_haar_variance(src, dst)
    return repatchify_flux2_latent(dst, bn_mean, bn_var, eps).to(z128.dtype)


class ResidualBlock(nn.Module):
    def __init__(self, width: int, channel_attention: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Conv2d(width, 4 * width, 1)
        self.project = nn.Conv2d(4 * width, width, 1)
        self.layer_scale = nn.Parameter(torch.full((width,), 1e-2))
        self.attention = (
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(width, max(1, width // 16), 1),
                nn.SiLU(),
                nn.Conv2d(max(1, width // 16), width, 1),
                nn.Sigmoid(),
            )
            if channel_attention
            else None
        )

    def forward(self, x: Tensor) -> Tensor:
        y = self.depthwise(x)
        y = self.norm(y.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).to(x.dtype)
        y = self.project(F.gelu(self.expand(y)))
        if self.attention is not None:
            y = y * self.attention(y)
        return x + y * self.layer_scale.to(y.dtype)[None, :, None, None]


class Flux2LatentSR32(nn.Module):
    """2x residual ConvNeXt upsampler in raw 32-channel FLUX.2 latent space with FiLM sharpness control."""

    def __init__(
        self,
        in_ch: int = 32,
        hidden: int = 256,
        num_blocks: int = 20,
        scale: int = 2,
        *,
        channel_attention: bool = False,
        use_hff: bool = True,
    ):
        super().__init__()
        if in_ch != 32 or scale != 2:
            raise ValueError("Flux2-LatentSR-32ch supports raw 32-channel latents and 2x scale only")
        self.architecture = dict(
            in_ch=in_ch,
            hidden=hidden,
            num_blocks=num_blocks,
            scale=scale,
            channel_attention=channel_attention,
            use_hff=use_hff,
        )
        self.stem = nn.Conv2d(in_ch, hidden, 3, padding=1)
        self.film = nn.Linear(1, 2 * hidden, bias=False) if use_hff else None
        self.blocks = nn.Sequential(*(ResidualBlock(hidden, channel_attention) for _ in range(num_blocks)))
        self.head = nn.Conv2d(hidden, in_ch * scale**2, 3, padding=1)
        self.shuffle = nn.PixelShuffle(scale)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, raw: Tensor, hff: Tensor | float | None = None) -> Tensor:
        skip = F.interpolate(raw, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.stem(raw)
        if self.film is not None and hff is not None:
            strength = torch.as_tensor(hff, device=x.device, dtype=x.dtype).reshape(-1, 1)
            gain, bias = self.film(strength.clamp(0.0, 1.5) - 1.0).chunk(2, dim=1)
            x = x * (1.0 + gain[:, :, None, None]) + bias[:, :, None, None]
        residual = self.shuffle(self.head(self.blocks(x)))
        return skip + residual.to(skip.dtype)


def load_latent_sr(path: str | Path, device: str | torch.device = "cpu", dtype: torch.dtype | None = None) -> tuple[Flux2LatentSR32, dict]:
    """Load an exported Flux2-LatentSR-32ch safetensors checkpoint and validate its schema."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        if "architecture" not in meta:
            raise ValueError(f"Missing 'architecture' metadata in {path}")
        config = json.loads(meta["architecture"])
    if (config.get("model"), config.get("format_version"), config.get("latent_space")) != (MODEL_NAME, 1, RAW_SPACE):
        raise ValueError(f"Incompatible LatentSR weight format: {config.get('model')!r}")
    model = Flux2LatentSR32(**config["architecture"])
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    model = model.to(device=device, dtype=dtype).eval()
    return model, config


@torch.no_grad()
def upscale_packed_latent(
    packed_128: Tensor,
    model: Flux2LatentSR32,
    *,
    bn_mean: Tensor | list[float],
    bn_var: Tensor | list[float],
    bn_eps: float = 1e-4,
    hff: float = 1.0,
    hops: int = 1,
) -> Tensor:
    """Upscale a packed [B,128,H,W] FLUX.2 latent by 2x (hops=1) or 4x (hops=2) in raw 32-channel space."""
    if hops not in (1, 2):
        raise ValueError(f"hops must be 1 (2x) or 2 (4x), got {hops}")
    param = next(model.parameters())
    raw = unpatchify_flux2_latent(packed_128, bn_mean, bn_var, bn_eps).to(device=param.device, dtype=param.dtype)
    for _ in range(hops):
        raw = model(raw, hff)
    out = repatchify_flux2_latent(raw.float(), bn_mean, bn_var, bn_eps)
    return out.to(device=packed_128.device, dtype=packed_128.dtype)
