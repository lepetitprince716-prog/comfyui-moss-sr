"""Edge-preserving O(HW) GPU Guided Frequency Lock for super-resolution color and lighting fidelity."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _work_float(x: Tensor) -> Tensor:
    return x if x.dtype == torch.float64 else x.float()


def _sum_last(x: Tensor, radius: int) -> Tensor:
    n = x.shape[-1]
    prefix = x.cumsum(-1)
    span = 2 * radius + 1
    if n <= span:
        pos = torch.arange(n, device=x.device)
        lo, hi = (pos - radius).clamp_min(0), (pos + radius + 1).clamp_max(n)
        prefix = F.pad(prefix, (1, 0))
        return prefix.index_select(-1, hi) - prefix.index_select(-1, lo)
    out = torch.empty_like(prefix)
    out[..., : radius + 1].copy_(prefix[..., radius:span])
    torch.sub(prefix[..., span:], prefix[..., :-span], out=out[..., radius + 1 : n - radius])
    torch.sub(prefix[..., -1:], prefix[..., n - span : n - radius - 1], out=out[..., n - radius :])
    return out


def _box_mean(x: Tensor, radius: int) -> Tensor:
    h, w = x.shape[-2:]
    row, col = (torch.arange(n, device=x.device) for n in (h, w))
    rows = (row + radius + 1).clamp_max(h) - (row - radius).clamp_min(0)
    cols = (col + radius + 1).clamp_max(w) - (col - radius).clamp_min(0)
    x = _sum_last(x.contiguous(), radius)
    x = _sum_last(x.transpose(-1, -2).contiguous(), radius)
    return x.div_((cols[:, None] * rows).to(x.dtype)).transpose(-1, -2)


def _color_matrix(x: Tensor, matrix: tuple[tuple[float, float, float], ...]) -> Tensor:
    return torch.einsum("ij,bjhw->bihw", x.new_tensor(matrix), x)


def _to_oklab(x: Tensor) -> Tensor:
    linear = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(0.0).pow(2.4))
    lms = _color_matrix(
        linear,
        (
            (0.4122214708, 0.5363325363, 0.0514459929),
            (0.2119034982, 0.6806995451, 0.1073969566),
            (0.0883024619, 0.2817188376, 0.6299787005),
        ),
    )
    return _color_matrix(
        lms.sign() * lms.abs().pow(1.0 / 3.0),
        (
            (0.2104542553, 0.7936177850, -0.0040720468),
            (1.9779984951, -2.4285922050, 0.4505937099),
            (0.0259040371, 0.7827717662, -0.8086757660),
        ),
    )


def _from_oklab(x: Tensor) -> Tensor:
    lms = _color_matrix(
        x,
        (
            (1.0, 0.3963377774, 0.2158037573),
            (1.0, -0.1055613458, -0.0638541728),
            (1.0, -0.0894841775, -1.2914855480),
        ),
    ).pow(3)
    linear = _color_matrix(
        lms,
        (
            (4.0767416621, -3.3077115913, 0.2309699292),
            (-1.2684380046, 2.6097574011, -0.3413193965),
            (-0.0041960863, -0.7034186147, 1.7076147010),
        ),
    )
    return torch.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear.clamp_min(0.0).pow(1.0 / 2.4) - 0.055)


@torch.no_grad()
def guided_freq_lock_gpu(
    refined_rgb: Tensor,
    anchor_rgb: Tensor,
    *,
    radius: int = 16,
    eps: float = 0.025,
    ok_lab: bool = False,
) -> Tensor:
    """Add an anchor-guided low-frequency correction to BCHW float sRGB while preserving SR high frequencies."""
    if refined_rgb.shape != anchor_rgb.shape or refined_rgb.ndim != 4 or refined_rgb.shape[1] != 3:
        raise ValueError("Expected two BCHW RGB images of the same shape")
    if radius < 1 or eps <= 0:
        raise ValueError("radius must be >= 1 and eps must be positive")
    refined, anchor = _work_float(refined_rgb), _work_float(anchor_rgb)
    if ok_lab:
        refined, anchor = _to_oklab(refined), _to_oklab(anchor)
        guide = anchor[:, :1]
    else:
        guide = (anchor * anchor.new_tensor((0.2126, 0.7152, 0.0722)).view(1, 3, 1, 1)).sum(1, keepdim=True)
    delta = anchor - refined
    stats = _box_mean(torch.cat((guide, guide.square(), delta, guide * delta), dim=1), radius)
    g, gg, d, gd = stats.split((1, 1, 3, 3), dim=1)
    slope = torch.addcmul(gd, g, d, value=-1.0) / torch.addcmul(gg, g, g, value=-1.0).clamp_min(eps)
    intercept = torch.addcmul(d, slope, g, value=-1.0)
    slope, intercept = _box_mean(torch.cat((slope, intercept), dim=1), radius).chunk(2, dim=1)
    locked = torch.addcmul(refined + intercept, slope, guide)
    return (_from_oklab(locked) if ok_lab else locked).to(refined_rgb.dtype)


@torch.no_grad()
def guided_freq_lock_bhwc(
    sr_bhwc: Tensor,
    source_bhwc: Tensor,
    *,
    radius: int = 16,
    eps: float = 0.025,
    ok_lab: bool = False,
) -> Tensor:
    """ComfyUI IMAGE ([B,H,W,C] in [0,1]) wrapper that upsamples source_bhwc bicubically to sr_bhwc size first."""
    sr = sr_bhwc.movedim(-1, 1)
    src = source_bhwc.movedim(-1, 1)
    if src.shape[-2:] != sr.shape[-2:]:
        src = F.interpolate(src.float(), size=sr.shape[-2:], mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
    locked = guided_freq_lock_gpu(sr, src.to(device=sr.device, dtype=sr.dtype), radius=radius, eps=eps, ok_lab=ok_lab)
    return locked.clamp_(0.0, 1.0).movedim(1, -1)
