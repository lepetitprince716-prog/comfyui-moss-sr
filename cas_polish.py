"""Anti-ringing MTF restoration for FLUX.2 VAE decoding: Anisotropic Structure-Tensor Normal Deconvolution & CAS."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


@torch.no_grad()
def normal_directional_deconv_gpu(
    rgb: Tensor,
    *,
    beta: float = 0.40,
    spectral_balance: bool = True,
) -> Tensor:
    """Structure-tensor normal-only 1D inverse-MTF deconvolution with strict maximum principle.

    Sharpens strictly along the structure-tensor normal eigenvector weighted by local edge
    coherence (zero amplification on flat skin/gradients, zero along-edge staircase boost),
    clamped strictly to the 3x3 neighborhood [min, max] and RGB [0, 1] gamut.
    When ``spectral_balance=True`` (and H, W are divisible by 4), balances per-(y%4, x%4) phase
    updates so the 16 period-4 / Nyquist DFT frequencies (k*pi/2, l*pi/2) have zero net increment.
    """
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError("Expected BCHW RGB tensor with 3 channels")
    if not (0.0 <= beta <= 1.5):
        raise ValueError("beta must be in [0.0, 1.5]")
    if beta == 0.0:
        return rgb.clone()

    x = rgb.float()
    y = (x * x.new_tensor((0.2126, 0.7152, 0.0722)).view(1, 3, 1, 1)).sum(1, keepdim=True)
    p = F.pad(y, (1, 1, 1, 1), mode="replicate")
    w, e = p[:, :, 1:-1, :-2], p[:, :, 1:-1, 2:]
    n, s = p[:, :, :-2, 1:-1], p[:, :, 2:, 1:-1]
    gx, gy = (e - w) * 0.5, (s - n) * 0.5

    k1 = x.new_tensor((1.0, 2.0, 1.0))
    k = (k1[:, None] * k1[None, :] / 16.0).expand(3, 1, 3, 3)
    j = F.pad(torch.cat((gx * gx, gx * gy, gy * gy), dim=1), (1, 1, 1, 1), mode="replicate")
    a, b, c = F.conv2d(j, k, groups=3).chunk(3, dim=1)

    gap = torch.hypot(a - c, 2.0 * b)
    h = ((a - c) / gap.clamp_min(1e-20)).clamp(-1.0, 1.0)
    u, v = ((1.0 + h) * 0.5).sqrt(), ((1.0 - h) * 0.5).sqrt()
    diag = torch.where(
        b >= 0.0,
        p[:, :, 2:, 2:] + p[:, :, :-2, :-2],
        p[:, :, 2:, :-2] + p[:, :, :-2, 2:],
    )
    lap_n = u * (1.0 - v) * (e + w - 2.0 * y) + v * (1.0 - u) * (n + s - 2.0 * y) + u * v * (diag - 2.0 * y)
    coherence = gap / (a + c + 1e-8)
    q = -float(beta) * coherence * lap_n

    # Strict 3x3 neighborhood maximum principle + RGB [0, 1] gamut clamp
    lo = torch.maximum(-F.max_pool2d(-p, 3, 1) - y, -x.amin(1, keepdim=True))
    hi = torch.minimum(F.max_pool2d(p, 3, 1) - y, 1.0 - x.amax(1, keepdim=True))
    q = q.clamp(lo, hi)

    bsz, _, h_px, w_px = q.shape
    if spectral_balance and (h_px % 4 == 0) and (w_px % 4 == 0):
        z = q.reshape(bsz, 1, h_px // 4, 4, w_px // 4, 4)
        pos, neg = z.relu(), (-z).relu()
        p_sum, n_sum = pos.sum((2, 4), keepdim=True), neg.sum((2, 4), keepdim=True)
        m = torch.minimum(p_sum, n_sum)
        q = (pos * (m / (p_sum + (p_sum == 0))) - neg * (m / (n_sum + (n_sum == 0)))).reshape_as(y)

    return (x + q).to(rgb.dtype)


@torch.no_grad()
def anti_ringing_cas_gpu(
    rgb: Tensor,
    *,
    strength: float = 0.70,
    sharpness: float = 0.75,
) -> Tensor:
    """Apply isotropic luminance-only AMD FidelityFX CAS to BCHW float RGB in [0, 1]."""
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError("Expected BCHW RGB tensor with 3 channels")
    if not (0.0 <= strength <= 1.0):
        raise ValueError("strength must be in [0.0, 1.0]")
    if not (0.0 <= sharpness <= 1.0):
        raise ValueError("sharpness must be in [0.0, 1.0]")
    if strength == 0.0:
        return rgb.clone()

    x = rgb.float()
    luma = 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]
    pad = F.pad(luma, (1, 1, 1, 1), mode="replicate")
    c = luma
    n, s = pad[:, :, :-2, 1:-1], pad[:, :, 2:, 1:-1]
    w, e = pad[:, :, 1:-1, :-2], pad[:, :, 1:-1, 2:]
    nw, ne = pad[:, :, :-2, :-2], pad[:, :, :-2, 2:]
    sw, se = pad[:, :, 2:, :-2], pad[:, :, 2:, 2:]

    mn_cross = torch.minimum(torch.minimum(torch.minimum(n, s), torch.minimum(w, e)), c)
    mx_cross = torch.maximum(torch.maximum(torch.maximum(n, s), torch.maximum(w, e)), c)
    mn_full = torch.minimum(mn_cross, torch.minimum(torch.minimum(nw, ne), torch.minimum(sw, se)))
    mx_full = torch.maximum(mx_cross, torch.maximum(torch.maximum(nw, ne), torch.maximum(sw, se)))
    mn, mx = 0.5 * (mn_cross + mn_full), 0.5 * (mx_cross + mx_full)

    amp = (torch.minimum(mn, 1.0 - mx) / mx.clamp_min(1e-4)).clamp(0.0, 1.0).sqrt()
    peak = -1.0 / (8.0 - 3.0 * sharpness)
    weight = amp * peak
    luma_sharp = ((weight * (n + s + w + e) + c) / (1.0 + 4.0 * weight)).clamp(mn_full, mx_full)

    delta = (luma_sharp - luma) * float(strength)
    return (x + delta).clamp(0.0, 1.0).to(rgb.dtype)


@torch.no_grad()
def anti_ringing_polish_bhwc(
    image_bhwc: Tensor,
    *,
    mode: str = "normal_directional",
    strength: float = 0.40,
    sharpness: float = 0.75,
    spectral_balance: bool = True,
    use_gpu: bool = True,
) -> Tensor:
    """ComfyUI BHWC [0, 1] wrapper preserving alpha and auto-offloading CPU tensors to CUDA when available."""
    if image_bhwc.ndim != 4 or image_bhwc.shape[-1] not in (3, 4):
        raise ValueError("Expected BHWC image tensor with 3 or 4 channels")
    if mode not in ("normal_directional", "cas_isotropic"):
        raise ValueError(f"Unsupported polish mode: {mode!r}")
    if strength == 0.0:
        return image_bhwc.clone()

    orig_device = image_bhwc.device
    work_device = torch.device("cuda") if (use_gpu and orig_device.type == "cpu" and torch.cuda.is_available()) else orig_device
    rgb = image_bhwc[..., :3].to(device=work_device).movedim(-1, 1).contiguous()
    if mode == "normal_directional":
        out_rgb = normal_directional_deconv_gpu(rgb, beta=strength, spectral_balance=spectral_balance)
    else:
        out_rgb = anti_ringing_cas_gpu(rgb, strength=min(1.0, strength), sharpness=sharpness)
    out_bhwc = out_rgb.movedim(1, -1).to(device=orig_device)
    if image_bhwc.shape[-1] == 4:
        return torch.cat((out_bhwc, image_bhwc[..., 3:4]), dim=-1)
    return out_bhwc


# Backward-compatible alias
def anti_ringing_cas_bhwc(image_bhwc: Tensor, *, strength: float = 0.70, sharpness: float = 0.75) -> Tensor:
    return anti_ringing_polish_bhwc(image_bhwc, mode="cas_isotropic", strength=strength, sharpness=sharpness, use_gpu=False)
