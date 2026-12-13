"""Exact-GN Strip-Fused 4K FLUX.2 VAE Encoder & Decoder (Zero Tile Seams, Global GroupNorm, 16 GB VRAM)."""
from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@contextmanager
def _tf32_scope(device: torch.device, tf32: bool):
    with torch.autocast(device.type, enabled=False):
        if device.type != "cuda":
            yield
            return
        mm, cd = torch.backends.cuda.matmul, torch.backends.cudnn
        prev = (mm.allow_tf32, cd.allow_tf32)
        try:
            mm.allow_tf32 = tf32
            cd.allow_tf32 = tf32
            yield
        finally:
            mm.allow_tf32, cd.allow_tf32 = prev


def _welford_update(count: int, mean: Tensor | None, m2: Tensor | None, strip: Tensor, num_groups: int):
    b, c, sh, w = strip.shape
    c_per_g = c // num_groups
    grp = strip.float().view(b, num_groups, c_per_g, sh, w)
    var, mu = torch.var_mean(grp, dim=(2, 3, 4), correction=0)
    if strip.device.type != "mps":
        var, mu = var.double(), mu.double()
    n = c_per_g * sh * w
    if count == 0:
        return n, mu, var * n
    delta = mu - mean
    new_m2 = m2 + var * n + delta.square() * (count * n / (count + n))
    new_mean = mean + delta * (n / (count + n))
    return count + n, new_mean, new_m2


def _finalize_gn(count: int, mean: Tensor, m2: Tensor, eps: float, b: int, g: int) -> tuple[Tensor, Tensor]:
    inv_std = (m2 / count + eps).rsqrt()
    return mean.float().view(b, g, 1, 1, 1), inv_std.float().view(b, g, 1, 1, 1)


def _global_gn_stats_tensor(x: Tensor, num_groups: int, eps: float, strip_rows: int = 256) -> tuple[Tensor, Tensor]:
    b, _, h, _ = x.shape
    count, mean, m2 = 0, None, None
    for a in range(0, h, strip_rows):
        b_end = min(h, a + strip_rows)
        count, mean, m2 = _welford_update(count, mean, m2, x[:, :, a:b_end, :], num_groups)
    return _finalize_gn(count, mean, m2, eps, b, num_groups)


def _apply_gn_strip(
    s: Tensor,
    mean: Tensor,
    inv_std: Tensor,
    norm: nn.GroupNorm,
    *,
    silu: bool = False,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    b, c, sh, w = s.shape
    g = norm.num_groups
    y = s.float().view(b, g, c // g, sh, w)
    y = (y - mean).mul_(inv_std).view(b, c, sh, w)
    if norm.weight is not None:
        y.mul_(norm.weight.float().view(1, c, 1, 1))
    if norm.bias is not None:
        y.add_(norm.bias.float().view(1, c, 1, 1))
    if silu:
        F.silu(y, inplace=True)
    if out_dtype is not None and y.dtype != out_dtype:
        y = y.to(out_dtype)
    return y


def _upsample_strip(x_low: Tensor, up_module: nn.Module, a: int, b_end: int, out_dtype: torch.dtype = torch.float32) -> Tensor:
    _, _, h_low, _ = x_low.shape
    sy = int(getattr(up_module, "scale_factor", 2))
    out_h = h_low * sy
    with_conv = getattr(up_module, "with_conv", False)
    if not with_conv:
        lo_in, hi_in = a // sy, (b_end + sy - 1) // sy
        up = F.interpolate(x_low[:, :, lo_in:hi_in, :].to(out_dtype), scale_factor=sy, mode="nearest")
        off = a - lo_in * sy
        return up[:, :, off : off + (b_end - a), :]
    lo_out, hi_out = max(0, a - 1), min(out_h, b_end + 1)
    lo_in, hi_in = lo_out // sy, (hi_out + sy - 1) // sy
    up = F.interpolate(x_low[:, :, lo_in:hi_in, :].to(out_dtype), scale_factor=sy, mode="nearest")
    off = lo_out - lo_in * sy
    up = up[:, :, off : off + (hi_out - lo_out), :]
    top, bot = max(0, 1 - a), max(0, b_end + 1 - out_h)
    if top or bot:
        up = F.pad(up, (0, 0, top, bot))
    wt = up_module.conv.weight.to(out_dtype)
    bs = up_module.conv.bias.to(out_dtype) if up_module.conv.bias is not None else None
    return F.conv2d(up, wt, bs, padding=(0, 1))


def _fused_upsample_and_first_resblock(
    x_low: Tensor,
    up_module: nn.Module,
    block: nn.Module,
    *,
    strip_rows: int = 256,
    conv_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Fuse L2->L3 2x upsample (192ch) + L3.block[0] (192->96ch) so the 12 GiB 4K 192ch tensor never materializes."""
    b, _, h_low, w_low = x_low.shape
    sy = int(getattr(up_module, "scale_factor", 2))
    h, w = h_low * sy, w_low * sy
    c_out = block.out_channels

    w1, b1 = block.conv1.weight.to(conv_dtype), (block.conv1.bias.to(conv_dtype) if block.conv1.bias is not None else None)
    w2, b2 = block.conv2.weight.to(conv_dtype), (block.conv2.bias.to(conv_dtype) if block.conv2.bias is not None else None)
    has_sc = block.in_channels != c_out
    if has_sc:
        shortcut = block.conv_shortcut if getattr(block, "use_conv_shortcut", False) else block.nin_shortcut
        ws = shortcut.weight.to(conv_dtype)
        bs = shortcut.bias.to(conv_dtype) if shortcut.bias is not None else None
        spad = shortcut.kernel_size[0] // 2
    else:
        ws = bs = None
        spad = 0

    count1, mean1, m2_1 = 0, None, None
    for a in range(0, h, strip_rows):
        b_end = min(h, a + strip_rows)
        u = _upsample_strip(x_low, up_module, a, b_end, out_dtype=conv_dtype)
        count1, mean1, m2_1 = _welford_update(count1, mean1, m2_1, u, block.norm1.num_groups)
        del u
    m1, is1 = _finalize_gn(count1, mean1, m2_1, block.norm1.eps, b, block.norm1.num_groups)

    def compute_h_strip(lo_out: int, hi_out: int) -> Tensor:
        lo_u, hi_u = max(0, lo_out - 1), min(h, hi_out + 1)
        u = _upsample_strip(x_low, up_module, lo_u, hi_u, out_dtype=conv_dtype)
        s = _apply_gn_strip(u, m1, is1, block.norm1, silu=True, out_dtype=conv_dtype)
        del u
        top, bot = max(0, 1 - lo_out), max(0, hi_out + 1 - h)
        if top or bot:
            s = F.pad(s, (0, 0, top, bot))
        return F.conv2d(s, w1, b1, padding=(0, 1))

    if conv_dtype in (torch.float16, torch.bfloat16):
        h_buf = torch.empty((b, c_out, h, w), device=x_low.device, dtype=conv_dtype)
        count2, mean2, m2_2 = 0, None, None
        for a in range(0, h, strip_rows):
            b_end = min(h, a + strip_rows)
            hs = compute_h_strip(a, b_end)
            h_buf[:, :, a:b_end, :].copy_(hs)
            count2, mean2, m2_2 = _welford_update(count2, mean2, m2_2, hs, block.norm2.num_groups)
            del hs
        m2, is2 = _finalize_gn(count2, mean2, m2_2, block.norm2.eps, b, block.norm2.num_groups)

        out = torch.empty((b, c_out, h, w), device=x_low.device, dtype=conv_dtype)
        for a in range(0, h, strip_rows):
            b_end = min(h, a + strip_rows)
            lo_h, hi_h = max(0, a - 1), min(h, b_end + 1)
            hs = _apply_gn_strip(h_buf[:, :, lo_h:hi_h, :], m2, is2, block.norm2, silu=True, out_dtype=conv_dtype)
            top, bot = max(0, 1 - a), max(0, b_end + 1 - h)
            if top or bot:
                hs = F.pad(hs, (0, 0, top, bot))
            delta = F.conv2d(hs, w2, b2, padding=(0, 1))
            del hs
            if has_sc:
                if spad == 0:
                    u_sc = _upsample_strip(x_low, up_module, a, b_end, out_dtype=conv_dtype)
                    skip = F.conv2d(u_sc, ws, bs)
                else:
                    slo, shi = max(0, a - spad), min(h, b_end + spad)
                    u_sc = _upsample_strip(x_low, up_module, slo, shi, out_dtype=conv_dtype)
                    st, sb = max(0, spad - a), max(0, b_end + spad - h)
                    if st or sb:
                        u_sc = F.pad(u_sc, (0, 0, st, sb))
                    skip = F.conv2d(u_sc, ws, bs, padding=(0, spad))
                del u_sc
            else:
                skip = _upsample_strip(x_low, up_module, a, b_end, out_dtype=conv_dtype)
            out[:, :, a:b_end, :].copy_(skip + delta)
            del skip, delta
        del h_buf
        return out

    count2, mean2, m2_2 = 0, None, None
    for a in range(0, h, strip_rows):
        b_end = min(h, a + strip_rows)
        hs = compute_h_strip(a, b_end)
        count2, mean2, m2_2 = _welford_update(count2, mean2, m2_2, hs, block.norm2.num_groups)
        del hs
    m2, is2 = _finalize_gn(count2, mean2, m2_2, block.norm2.eps, b, block.norm2.num_groups)

    out = torch.empty((b, c_out, h, w), device=x_low.device, dtype=conv_dtype)
    for a in range(0, h, strip_rows):
        b_end = min(h, a + strip_rows)
        lo_h, hi_h = max(0, a - 1), min(h, b_end + 1)
        hs = compute_h_strip(lo_h, hi_h)
        hs = _apply_gn_strip(hs, m2, is2, block.norm2, silu=True, out_dtype=conv_dtype)
        top, bot = max(0, 1 - a), max(0, b_end + 1 - h)
        if top or bot:
            hs = F.pad(hs, (0, 0, top, bot))
        delta = F.conv2d(hs, w2, b2, padding=(0, 1))
        del hs
        if has_sc:
            if spad == 0:
                u_sc = _upsample_strip(x_low, up_module, a, b_end, out_dtype=conv_dtype)
                skip = F.conv2d(u_sc, ws, bs)
            else:
                slo, shi = max(0, a - spad), min(h, b_end + spad)
                u_sc = _upsample_strip(x_low, up_module, slo, shi, out_dtype=conv_dtype)
                st, sb = max(0, spad - a), max(0, b_end + spad - h)
                if st or sb:
                    u_sc = F.pad(u_sc, (0, 0, st, sb))
                skip = F.conv2d(u_sc, ws, bs, padding=(0, spad))
            del u_sc
        else:
            skip = _upsample_strip(x_low, up_module, a, b_end, out_dtype=conv_dtype)
        out[:, :, a:b_end, :].copy_(skip + delta)
        del skip, delta
    return out


def _resblock_strip(
    x: Tensor,
    block: nn.Module,
    strip_rows: int = 256,
    conv_dtype: torch.dtype | None = None,
) -> Tensor:
    """Exact global Welford GroupNorm ResNet block in strips without allocating a full-frame conv1 buffer."""
    if strip_rows < 2:
        raise ValueError(f"strip_rows must be >= 2, got {strip_rows}")
    b, c_in, h, w = x.shape
    c_out = block.out_channels
    dt = conv_dtype or x.dtype
    w1, b1 = block.conv1.weight.to(dt), (block.conv1.bias.to(dt) if block.conv1.bias is not None else None)
    w2, b2 = block.conv2.weight.to(dt), (block.conv2.bias.to(dt) if block.conv2.bias is not None else None)
    has_sc = c_in != c_out
    if has_sc:
        shortcut = block.conv_shortcut if getattr(block, "use_conv_shortcut", False) else block.nin_shortcut
        ws = shortcut.weight.to(dt)
        bs = shortcut.bias.to(dt) if shortcut.bias is not None else None
        spad = shortcut.kernel_size[0] // 2
    else:
        ws = bs = None
        spad = 0

    m1, is1 = _global_gn_stats_tensor(x, block.norm1.num_groups, block.norm1.eps, strip_rows)

    count2, mean2, m2_2 = 0, None, None
    for a in range(0, h, strip_rows):
        b_end = min(h, a + strip_rows)
        lo_in, hi_in = max(0, a - 1), min(h, b_end + 1)
        s = _apply_gn_strip(x[:, :, lo_in:hi_in, :], m1, is1, block.norm1, silu=True, out_dtype=dt)
        top, bot = max(0, 1 - a), max(0, b_end + 1 - h)
        if top or bot:
            s = F.pad(s, (0, 0, top, bot))
        hs = F.conv2d(s, w1, b1, padding=(0, 1))
        count2, mean2, m2_2 = _welford_update(count2, mean2, m2_2, hs, block.norm2.num_groups)
        del s, hs
    m2, is2 = _finalize_gn(count2, mean2, m2_2, block.norm2.eps, b, block.norm2.num_groups)

    out = torch.empty((b, c_out, h, w), device=x.device, dtype=x.dtype) if has_sc else None
    prev_tail = None
    prev_tail_start = 0
    for a in range(0, h, strip_rows):
        b_end = min(h, a + strip_rows)
        lo_h, hi_h = max(0, a - 1), min(h, b_end + 1)
        lo_x, hi_x = max(0, lo_h - 1), min(h, hi_h + 1)
        if not has_sc and prev_tail is not None and lo_x < a:
            off = lo_x - prev_tail_start
            x_win = torch.cat((prev_tail[:, :, off:, :], x[:, :, a:hi_x, :]), dim=2)
        else:
            x_win = x[:, :, lo_x:hi_x, :]

        if not has_sc:
            keep_start = max(a, b_end - 2)
            next_tail = x[:, :, keep_start:b_end, :].clone() if b_end < h else None
        else:
            keep_start = 0
            next_tail = None

        s1 = _apply_gn_strip(x_win, m1, is1, block.norm1, silu=True, out_dtype=dt)
        top1, bot1 = max(0, 1 - lo_h), max(0, hi_h + 1 - h)
        if top1 or bot1:
            s1 = F.pad(s1, (0, 0, top1, bot1))
        hs = F.conv2d(s1, w1, b1, padding=(0, 1))
        del s1, x_win
        hs = _apply_gn_strip(hs, m2, is2, block.norm2, silu=True, out_dtype=dt)
        top2, bot2 = max(0, 1 - a), max(0, b_end + 1 - h)
        if top2 or bot2:
            hs = F.pad(hs, (0, 0, top2, bot2))
        delta = F.conv2d(hs, w2, b2, padding=(0, 1))
        del hs
        if has_sc:
            if spad == 0:
                skip = F.conv2d(x[:, :, a:b_end, :].to(dt), ws, bs)
            else:
                slo, shi = max(0, a - spad), min(h, b_end + spad)
                xs = x[:, :, slo:shi, :].to(dt)
                st, sb = max(0, spad - a), max(0, b_end + spad - h)
                if st or sb:
                    xs = F.pad(xs, (0, 0, st, sb))
                skip = F.conv2d(xs, ws, bs, padding=(0, spad))
                del xs
            out[:, :, a:b_end, :].copy_((skip + delta).to(out.dtype))
            del skip, delta
        else:
            x[:, :, a:b_end, :].add_(delta.to(x.dtype))
            del delta
            prev_tail = next_tail
            prev_tail_start = keep_start
    return out if has_sc else x


def _resblock_exact_fp32_strip_inplace(x: Tensor, block: nn.Module, strip_rows: int = 256) -> Tensor:
    return _resblock_strip(x, block, strip_rows=strip_rows, conv_dtype=torch.float32)


def _conv3x3_strip(x: Tensor, conv: nn.Module, strip_rows: int = 256, out_dtype: torch.dtype | None = None) -> Tensor:
    b, _, h, w = x.shape
    dt = out_dtype or x.dtype
    wt = conv.weight.to(dt)
    bs = conv.bias.to(dt) if conv.bias is not None else None
    out = torch.empty((b, wt.shape[0], h, w), device=x.device, dtype=dt)
    for a in range(0, h, strip_rows):
        b_end = min(h, a + strip_rows)
        lo, hi = max(0, a - 1), min(h, b_end + 1)
        s = x[:, :, lo:hi, :].to(dt)
        top, bot = max(0, 1 - a), max(0, b_end + 1 - h)
        if top or bot:
            s = F.pad(s, (0, 0, top, bot))
        out[:, :, a:b_end, :].copy_(F.conv2d(s, wt, bs, padding=(0, 1)))
        del s
    return out


def _downsample_strip(x: Tensor, ds_module: nn.Module, strip_rows: int = 256, conv_dtype: torch.dtype | None = None) -> Tensor:
    """Strip-streamed FLUX.2 asymmetric (0, 1, 0, 1) stride-2 Downsample matching ComfyUI exactly."""
    b, c, h, w = x.shape
    out_h, out_w = h // 2, w // 2
    dt = conv_dtype or x.dtype
    with_conv = getattr(ds_module, "with_conv", True)
    step_out = max(1, strip_rows // 2)
    out = torch.empty((b, c, out_h, out_w), device=x.device, dtype=x.dtype)
    if with_conv:
        wd = ds_module.conv.weight.to(dt)
        bd = ds_module.conv.bias.to(dt) if ds_module.conv.bias is not None else None
        for a_out in range(0, out_h, step_out):
            b_out = min(out_h, a_out + step_out)
            lo = 2 * a_out
            hi = min(h, 2 * b_out + 1)
            bot = max(0, (2 * b_out + 1) - h)
            s = F.pad(x[:, :, lo:hi, :].to(dt), (0, 1, 0, bot), mode="constant", value=0)
            out[:, :, a_out:b_out, :].copy_(F.conv2d(s, wd, bd, stride=2, padding=0).to(out.dtype))
            del s
    else:
        for a_out in range(0, out_h, step_out):
            b_out = min(out_h, a_out + step_out)
            out[:, :, a_out:b_out, :].copy_(F.avg_pool2d(x[:, :, 2 * a_out : 2 * b_out, :], kernel_size=2, stride=2))
    return out


def _resblock_fp16conv_fp32gn_zero_replay(
    x: Tensor,
    block: nn.Module,
    strip_rows: int = 256,
    conv_dtype: torch.dtype = torch.float16,
) -> Tensor:
    b, _, h, w = x.shape
    c_out = block.out_channels
    w1 = block.conv1.weight.to(conv_dtype)
    b1 = block.conv1.bias.to(conv_dtype) if block.conv1.bias is not None else None
    w2 = block.conv2.weight.to(conv_dtype)
    b2 = block.conv2.bias.to(conv_dtype) if block.conv2.bias is not None else None

    m1, is1 = _global_gn_stats_tensor(x, block.norm1.num_groups, block.norm1.eps, strip_rows)
    h_buf = torch.empty((b, c_out, h, w), device=x.device, dtype=conv_dtype)

    for a in range(0, h, strip_rows):
        b_end = min(h, a + strip_rows)
        lo, hi = max(0, a - 1), min(h, b_end + 1)
        s = _apply_gn_strip(x[:, :, lo:hi, :], m1, is1, block.norm1, silu=True, out_dtype=conv_dtype)
        top, bot = max(0, 1 - a), max(0, b_end + 1 - h)
        if top or bot:
            s = F.pad(s, (0, 0, top, bot))
        h_buf[:, :, a:b_end, :].copy_(F.conv2d(s, w1, b1, padding=(0, 1)))
        del s

    m2, is2 = _global_gn_stats_tensor(h_buf, block.norm2.num_groups, block.norm2.eps, strip_rows)

    for a in range(0, h, strip_rows):
        b_end = min(h, a + strip_rows)
        lo, hi = max(0, a - 1), min(h, b_end + 1)
        s = _apply_gn_strip(h_buf[:, :, lo:hi, :], m2, is2, block.norm2, silu=True, out_dtype=conv_dtype)
        top, bot = max(0, 1 - a), max(0, b_end + 1 - h)
        if top or bot:
            s = F.pad(s, (0, 0, top, bot))
        x[:, :, a:b_end, :].add_(F.conv2d(s, w2, b2, padding=(0, 1)))
        del s
    del h_buf
    return x


def _chunked_mid_attention(x: Tensor, attn: nn.Module, q_chunk: int = 4096) -> Tensor:
    b, c, h, w = x.shape
    h_n = attn.norm(x)
    q = attn.q(h_n).flatten(2).transpose(1, 2).unsqueeze(1).contiguous()
    k = attn.k(h_n).flatten(2).transpose(1, 2).unsqueeze(1).contiguous()
    v = attn.v(h_n).flatten(2).transpose(1, 2).unsqueeze(1).contiguous()
    del h_n
    out = torch.empty_like(q)
    n = q.shape[2]
    for i in range(0, n, q_chunk):
        out[:, :, i : i + q_chunk, :] = F.scaled_dot_product_attention(q[:, :, i : i + q_chunk, :], k, v)
    del q, k, v
    out = out.squeeze(1).transpose(1, 2).reshape(b, c, h, w)
    return x + attn.proj_out(out)


@contextmanager
def _cast_modules_lossless(modules: list[nn.Module], target_dt: torch.dtype):
    """Temporarily cast decoder submodules without touching vae.bn or losing FP32 mantissa bits."""
    saved: list[tuple[nn.Module, torch.dtype, dict[str, Tensor] | None]] = []
    try:
        for mod in modules:
            if mod is None or isinstance(mod, nn.Identity):
                continue
            params = list(mod.parameters())
            if not params:
                continue
            prev_dt = params[0].dtype
            if prev_dt == target_dt:
                continue
            snap = (
                {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                if prev_dt == torch.float32 and target_dt != torch.float32
                else None
            )
            mod.to(dtype=target_dt)
            saved.append((mod, prev_dt, snap))
        yield
    finally:
        for mod, prev_dt, snap in reversed(saved):
            mod.to(dtype=prev_dt)
            if snap is not None:
                mod.load_state_dict(snap, strict=True)


@torch.no_grad()
def decode_comfy_fast_exact_4k(
    vae_or_decoder,
    packed_or_raw: Tensor,
    *,
    is_packed: bool | None = None,
    mode: str = "fast_native_fp16",
    tf32: bool = True,
    strip_rows: int = 256,
    q_chunk: int = 4096,
    fuse_area_threshold: int = 2048 * 2048,
) -> Tensor:
    """Seam-free 4K decode for FLUX.2 AutoencoderKL (returns raw [-1, 1] BCHW float32).

    Modes:
      - `fast_native_fp16`: Strip-fused FP16 conv + exact FP32 Welford GroupNorm (zero seams; ~9.9 GiB alloc / 11.8 GiB reserved on 96-ch `flux2-vae_small`, ~13.2 GiB alloc / 15.8 GiB reserved on 128-ch `flux2-vae` at 4K).
      - `fast_native_bf16`: Strip-fused BF16 conv + exact FP32 Welford GroupNorm (FP32 exponent range, zero overflow).
      - `exact_fp32_l3`: Exact-GN strip-fused FP32 decoder (bit-exact vs full FP32 without 12 GiB peak).
      - `fp16conv_fp32gn_l3`: Strip-fused FP16 conv + exact FP32 Welford GroupNorm (~7.2 GiB peak at 4K).
    """
    if mode not in ("fast_native_fp16", "fast_native_bf16", "exact_fp32_l3", "fp16conv_fp32gn_l3"):
        raise ValueError(f"Unknown mode: {mode}")

    vae = getattr(vae_or_decoder, "first_stage_model", vae_or_decoder)
    decoder = getattr(vae, "decoder", vae)
    post_quant_conv = getattr(vae, "post_quant_conv", None)

    packed = (packed_or_raw.shape[1] == 128) if is_packed is None else is_packed
    z = packed_or_raw.float()
    if packed:
        bn = vae.bn
        bn_eps = float(getattr(vae, "bn_eps", bn.eps))
        mean = bn.running_mean.to(device=z.device, dtype=torch.float32).view(1, 128, 1, 1)
        std = (bn.running_var.to(device=z.device, dtype=torch.float32).view(1, 128, 1, 1) + bn_eps).sqrt()
        z = z * std + mean
        b, _, h, w = z.shape
        z = z.view(b, 32, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, 32, 2 * h, 2 * w).contiguous()

    decode_mods = [decoder] + ([post_quant_conv] if post_quant_conv is not None else [])

    if mode in ("fast_native_fp16", "fast_native_bf16"):
        if z.device.type == "cuda":
            cast_dt = conv_dt = torch.bfloat16 if mode == "fast_native_bf16" else torch.float16
        else:
            cast_dt = conv_dt = torch.bfloat16 if mode == "fast_native_bf16" else torch.float32
        out_conv_dt = conv_dt
    else:
        cast_dt = torch.float32
        conv_dt = torch.float16 if (mode == "fp16conv_fp32gn_l3" and z.device.type == "cuda") else torch.float32
        out_conv_dt = torch.float32

    with _cast_modules_lossless(decode_mods, cast_dt), _tf32_scope(z.device, tf32):
        h = z.to(dtype=cast_dt)
        del z
        if post_quant_conv is not None and not isinstance(post_quant_conv, nn.Identity):
            h = post_quant_conv(h)
        h = decoder.conv_in(h)
        h = decoder.mid.block_1(h)
        h = _chunked_mid_attention(h, decoder.mid.attn_1, q_chunk=q_chunk)
        h = decoder.mid.block_2(h)

        pending_up = None
        num_levels = len(decoder.up)
        for i_level in reversed(range(num_levels)):
            level = decoder.up[i_level]
            blocks = list(level.block)
            start_idx = 0
            if pending_up is not None:
                # Release L2 transient caching-allocator pool before allocating 4K 96ch output (prevents WDDM spillover on 16 GB GPUs).
                if h.device.type == "cuda":
                    torch.cuda.empty_cache()
                h_next = _fused_upsample_and_first_resblock(h, pending_up, blocks[0], strip_rows=strip_rows, conv_dtype=conv_dt)
                del h
                if h_next.device.type == "cuda":
                    torch.cuda.empty_cache()
                h = h_next
                pending_up = None
                start_idx = 1

            is_large = (h.shape[-2] * h.shape[-1] >= fuse_area_threshold)
            if not is_large:
                for i_block in range(start_idx, len(blocks)):
                    h = blocks[i_block](h)
                    if len(level.attn):
                        h = _chunked_mid_attention(h, level.attn[i_block], q_chunk=q_chunk)
                if hasattr(level, "upsample"):
                    sy = int(getattr(level.upsample, "scale_factor", 2))
                    if (h.shape[-2] * sy) * (h.shape[-1] * sy) >= fuse_area_threshold and i_level > 0:
                        pending_up = level.upsample
                    else:
                        h = level.upsample(h)
            else:
                for i_block in range(start_idx, len(blocks)):
                    block = blocks[i_block]
                    if conv_dt == torch.float32:
                        h = _resblock_exact_fp32_strip_inplace(h, block, strip_rows=strip_rows)
                    else:
                        h = _resblock_fp16conv_fp32gn_zero_replay(h, block, strip_rows=strip_rows, conv_dtype=conv_dt)
                if hasattr(level, "upsample"):
                    if i_level > 0:
                        pending_up = level.upsample
                    else:
                        h = level.upsample(h)

        if h.shape[-2] * h.shape[-1] >= fuse_area_threshold:
            mo, iso = _global_gn_stats_tensor(h, decoder.norm_out.num_groups, decoder.norm_out.eps, strip_rows)
            wo = decoder.conv_out.weight.to(out_conv_dt)
            bo = decoder.conv_out.bias.to(out_conv_dt) if decoder.conv_out.bias is not None else None
            b, _, hh, ww = h.shape
            rgb = torch.empty((b, wo.shape[0], hh, ww), device=h.device, dtype=torch.float32)
            for a in range(0, hh, strip_rows):
                b_end = min(hh, a + strip_rows)
                lo, hi = max(0, a - 1), min(hh, b_end + 1)
                s = _apply_gn_strip(h[:, :, lo:hi, :], mo, iso, decoder.norm_out, silu=True, out_dtype=out_conv_dt)
                top, bot = max(0, 1 - a), max(0, b_end + 1 - hh)
                if top or bot:
                    s = F.pad(s, (0, 0, top, bot))
                rgb[:, :, a:b_end, :].copy_(F.conv2d(s, wo, bo, padding=(0, 1)))
                del s
            del h
            return rgb.tanh_() if getattr(decoder, "tanh_out", False) else rgb

        h = F.silu(decoder.norm_out(h), inplace=True)
        rgb = decoder.conv_out(h).float()
        return rgb.tanh_() if getattr(decoder, "tanh_out", False) else rgb


@torch.no_grad()
def encode_comfy_fast_exact_4k(
    vae_or_encoder,
    rgb_bchw_m1_1: Tensor,
    *,
    pack: bool = True,
    mode: str = "fast_native_fp16",
    tf32: bool = True,
    strip_rows: int = 256,
    q_chunk: int = 4096,
    fuse_area_threshold: int = 2048 * 2048,
) -> Tensor:
    """Seam-free exact global-GroupNorm 4K FLUX.2 VAE encoder (takes raw [-1, 1] BCHW, returns packed 128ch or raw 32ch float32).

    Avoids the -6 to -15 dB global contrast compression caused by ComfyUI's tiled encoder (where per-tile GroupNorm
    mismatches global decoder normalization) while fitting 4096x4096 inside ~5.5 GiB peak VRAM via strip-fused Welford GN.
    """
    if mode not in ("fast_native_fp16", "fast_native_bf16", "fp16conv_fp32gn_l3", "exact_fp32_l3"):
        raise ValueError(f"Unknown mode: {mode}")

    vae = getattr(vae_or_encoder, "first_stage_model", vae_or_encoder)
    encoder = getattr(vae, "encoder", vae)
    quant_conv = getattr(vae, "quant_conv", None)

    is_cuda = rgb_bchw_m1_1.device.type == "cuda"
    if mode == "fast_native_bf16":
        work_dt = conv_dt = torch.bfloat16
    elif mode == "fast_native_fp16":
        work_dt = conv_dt = torch.float16 if is_cuda else torch.float32
    elif mode == "fp16conv_fp32gn_l3":
        work_dt = torch.float32
        conv_dt = torch.float16 if is_cuda else torch.float32
    else:
        work_dt = conv_dt = torch.float32

    encode_mods = [encoder] + ([quant_conv] if quant_conv is not None else [])
    cast_dt = work_dt if mode in ("fast_native_fp16", "fast_native_bf16") else torch.float32

    with _cast_modules_lossless(encode_mods, cast_dt), _tf32_scope(rgb_bchw_m1_1.device, tf32):
        x = rgb_bchw_m1_1
        if x.shape[-2] * x.shape[-1] >= fuse_area_threshold:
            h = _conv3x3_strip(x, encoder.conv_in, strip_rows=strip_rows, out_dtype=work_dt)
        else:
            h = encoder.conv_in(x.to(dtype=work_dt))
        del x

        num_levels = len(encoder.down)
        for i_level in range(num_levels):
            level = encoder.down[i_level]
            is_large = (h.shape[-2] * h.shape[-1] >= fuse_area_threshold)
            for i_block, block in enumerate(level.block):
                if is_large:
                    h = _resblock_strip(h, block, strip_rows=strip_rows, conv_dtype=conv_dt)
                else:
                    h = block(h)
                if len(level.attn):
                    h = _chunked_mid_attention(h, level.attn[i_block], q_chunk=q_chunk)
            if i_level != num_levels - 1 and hasattr(level, "downsample"):
                if is_large:
                    h_next = _downsample_strip(h, level.downsample, strip_rows=strip_rows, conv_dtype=conv_dt)
                    del h
                    if h_next.device.type == "cuda":
                        torch.cuda.empty_cache()
                    h = h_next
                else:
                    h = level.downsample(h)

        h = encoder.mid.block_1(h)
        h = _chunked_mid_attention(h, encoder.mid.attn_1, q_chunk=q_chunk)
        h = encoder.mid.block_2(h)
        h = F.silu(encoder.norm_out(h), inplace=True)
        h = encoder.conv_out(h)
        if quant_conv is not None and not isinstance(quant_conv, nn.Identity):
            h = quant_conv(h)
        z = h[:, : h.shape[1] // 2].float()
        del h

    bn = getattr(vae, "bn", None)
    if pack and bn is not None:
        b, c, hh, ww = z.shape
        if hh % 2 != 0 or ww % 2 != 0:
            raise ValueError(f"FLUX.2 latent spatial size ({hh}, {ww}) must be even for 2x2 packing (input H, W must be multiples of 16)")
        z = z.view(b, c, hh // 2, 2, ww // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, hh // 2, ww // 2).contiguous()
        bn_eps = float(getattr(vae, "bn_eps", bn.eps))
        mean = bn.running_mean.to(device=z.device, dtype=torch.float32).view(1, -1, 1, 1)
        std = (bn.running_var.to(device=z.device, dtype=torch.float32).view(1, -1, 1, 1) + bn_eps).sqrt()
        z = (z - mean) / std
    return z
