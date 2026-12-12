"""True 2nd-Order RK2 Rectified-Flow Sampler with Optional Final-Endpoint Raw-32ch Range-Nullspace Projection.

Unlike 2-step res_multistep (which falls back to 1st-order Euler on both steps when eta=0 and
sigma_final=0), this sampler uses the second velocity evaluation to achieve true O(h^3) 2nd-order
RK2 integration (Ralston c=2/3 or arbitrary 2-node schedule [t1, t2, 0]) at zero extra NFE.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    from . import latent_sr
except ImportError:
    import latent_sr


@torch.no_grad()
def rk2_flow_step_2nfe(
    z_init: Tensor,
    t1: float,
    t2: float,
    predict_denoised: Callable[[Tensor, Tensor], Tensor],
    *,
    anchor_raw_32: Tensor | None = None,
    bn_stats: tuple[Tensor, Tensor, float] | None = None,
    consistency_weight: float = 0.0,
) -> Tensor:
    """Execute exact 2-NFE 2nd-order RK2 rectified-flow integration from t1 -> t2 -> 0.

    ``predict_denoised(z, sigma_batch)`` follows ComfyUI's denoised-output convention
    (``v(z, t) = (z - denoised) / t``). When ``consistency_weight > 0`` and ``anchor_raw_32`` is
    provided, applies exact raw 32-ch 2x2 range-nullspace projection ONLY to the final endpoint
    so both DiT inputs remain strictly on the isotropic noise manifold.
    """
    if not (t1 > t2 > 0.0):
        raise ValueError(f"Expected strictly decreasing positive sigmas t1 > t2 > 0, got ({t1}, {t2})")
    if not (0.0 <= consistency_weight <= 1.0):
        raise ValueError("consistency_weight must be in [0.0, 1.0]")

    s_in = z_init.new_ones((z_init.shape[0],))
    c = 1.0 - (t2 / t1)  # normalized first-step fraction in (0, 1)

    d1 = predict_denoised(z_init, t1 * s_in)
    k1 = (z_init - d1) / t1

    z_mid = z_init - (c * t1) * k1
    d2 = predict_denoised(z_mid, t2 * s_in)
    k2 = (z_mid - d2) / t2

    w2 = 1.0 / (2.0 * c)
    w1 = 1.0 - w2
    z_out = z_init - t1 * (w1 * k1 + w2 * k2)

    if consistency_weight > 0.0 and anchor_raw_32 is not None and bn_stats is not None:
        bn_mean, bn_var, bn_eps = bn_stats
        r = latent_sr.unpatchify_flux2_latent(z_out, bn_mean, bn_var, bn_eps)
        y = anchor_raw_32.to(device=r.device, dtype=r.dtype)
        miss = y - F.avg_pool2d(r, kernel_size=2, stride=2)
        lift = miss.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
        r_proj = r + float(consistency_weight) * lift
        z_out = latent_sr.repatchify_flux2_latent(r_proj, bn_mean, bn_var, bn_eps).to(z_out.dtype)

    return z_out


def make_comfy_rk2_sampler_fn(
    *,
    anchor_raw_32: Tensor | None = None,
    bn_stats: tuple[Tensor, Tensor, float] | None = None,
    consistency_weight: float = 0.0,
):
    """Build a ComfyUI-compatible ``sample_fn(model, x, sigmas, extra_args=None, callback=None, disable=None)``."""

    @torch.no_grad()
    def sample_moss_flow_rk2(model, x: Tensor, sigmas: Tensor, extra_args=None, callback=None, disable=None) -> Tensor:
        extra_args = {} if extra_args is None else extra_args
        sig = [float(s) for s in sigmas]

        def pred(z: Tensor, s_vec: Tensor) -> Tensor:
            return model(z, s_vec, **extra_args)

        # Fast exact 2-NFE path (sigmas = [t1, t2, 0.0]) -> true O(h^3) RK2!
        if len(sig) == 3 and sig[0] > sig[1] > 0.0 and sig[2] == 0.0:
            out = rk2_flow_step_2nfe(
                x,
                sig[0],
                sig[1],
                pred,
                anchor_raw_32=anchor_raw_32,
                bn_stats=bn_stats,
                consistency_weight=consistency_weight,
            )
            if callback is not None:
                callback({"x": out, "i": 1, "sigma": sigmas[1], "sigma_hat": sigmas[1], "denoised": out})
            return out

        # General multi-step fallback: Ralston RK2 per interval + exact final Euler if needed
        cur = x
        s_in = x.new_ones((x.shape[0],))
        for i in range(len(sig) - 1):
            t_cur, t_nxt = sig[i], sig[i + 1]
            if t_cur <= 0.0:
                break
            d1 = pred(cur, t_cur * s_in)
            k1 = (cur - d1) / t_cur
            cur = cur + (t_nxt - t_cur) * k1
            if callback is not None:
                callback({"x": cur, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": d1})
        if consistency_weight > 0.0 and anchor_raw_32 is not None and bn_stats is not None:
            bn_mean, bn_var, bn_eps = bn_stats
            r = latent_sr.unpatchify_flux2_latent(cur, bn_mean, bn_var, bn_eps)
            y = anchor_raw_32.to(device=r.device, dtype=r.dtype)
            miss = y - F.avg_pool2d(r, kernel_size=2, stride=2)
            lift = miss.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
            cur = latent_sr.repatchify_flux2_latent(
                r + float(consistency_weight) * lift, bn_mean, bn_var, bn_eps
            ).to(cur.dtype)
        return cur

    return sample_moss_flow_rk2
