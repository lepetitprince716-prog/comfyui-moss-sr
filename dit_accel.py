"""Low-sigma DiT acceleration for MOSS-Image-Base SR: Shifted 2D Window Attention + Group Residual Delta Reuse."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Callable, Iterable

import torch
from torch import Tensor

_HW_OPTION_KEY = "_moss_sr_latent_hw"


@dataclass(frozen=True)
class SRDiTPreset:
    window_size: int
    global_blocks: tuple[int, ...]
    max_sigma: float
    delta_start: int = 0
    delta_end: int = 0
    delta_reuse_from_step: int = 1
    delta_scale: float = 1.0


PRESETS: dict[str, SRDiTPreset] = {
    "off": SRDiTPreset(window_size=0, global_blocks=(), max_sigma=0.0),
    "window64": SRDiTPreset(window_size=64, global_blocks=(0, 20, 41), max_sigma=0.45),
    "window32": SRDiTPreset(window_size=32, global_blocks=(0, 20, 41), max_sigma=0.45),
    "turbo_delta": SRDiTPreset(
        window_size=32,
        global_blocks=(0, 20, 41),
        max_sigma=0.45,
        delta_start=22,
        delta_end=36,
        delta_reuse_from_step=1,
        delta_scale=1.0,
    ),
    "turbo_delta_4k": SRDiTPreset(
        window_size=32,
        global_blocks=(),
        max_sigma=0.45,
        delta_start=22,
        delta_end=36,
        delta_reuse_from_step=1,
        delta_scale=1.0,
    ),
    "turbo_delta18": SRDiTPreset(
        window_size=32,
        global_blocks=(0, 20, 41),
        max_sigma=0.45,
        delta_start=20,
        delta_end=38,
        delta_reuse_from_step=1,
        delta_scale=1.0,
    ),
}
PRESET_NAMES = (*PRESETS.keys(), "custom")


@contextlib.contextmanager
def _pause_comfy_malloc_graph():
    """Keep persistent cache allocations outside ComfyUI's aimdo malloc_graph block scope."""
    try:
        import comfy.model_prefetch as mp  # type: ignore

        cm = mp.pause_malloc_graph(sync=False)
    except Exception:
        cm = contextlib.nullcontext()
    with cm:
        yield


def _axis_segments(length: int, window: int, shifted: bool) -> list[tuple[int, int]]:
    if length <= window:
        return [(0, length)]
    cuts = [0]
    pos = (window // 2) if shifted else window
    while pos < length:
        cuts.append(pos)
        pos += window
    if cuts[-1] != length:
        cuts.append(length)
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:])]


def build_window_boxes(h: int, w: int, window: int, shifted: bool) -> list[tuple[int, int, int, int]]:
    """Exact disjoint 2D partition of [0, h) x [0, w) with zero wrap-around and zero overlap."""
    if h == w and shifted and h == 4 * window:
        half = window // 2
        boxes: list[tuple[int, int, int, int]] = []
        for y0 in range(half, h - half, window):
            for x0 in range(half, w - half, window):
                boxes.append((y0, y0 + window, x0, x0 + window))
        mid_x = w // 2
        boxes.extend([
            (0, half, 0, mid_x),
            (0, half, mid_x, w),
            (h - half, h, 0, mid_x),
            (h - half, h, mid_x, w),
            (half, h - half, 0, half),
            (half, h - half, w - half, w),
        ])
        return boxes

    if h == w and shifted and h == 2 * window:
        half = window // 2
        return [
            (half, h - half, half, w - half),
            (0, half, 0, w),
            (h - half, h, 0, w),
            (half, h - half, 0, half),
            (half, h - half, w - half, w),
        ]

    ys = _axis_segments(h, window, shifted)
    xs = _axis_segments(w, window, shifted)
    return [(y0, y1, x0, x1) for y0, y1 in ys for x0, x1 in xs]


def shifted_window_attention_core(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    heads: int,
    *,
    h: int,
    w: int,
    window: int,
    shifted: bool,
    attn_fn: Callable,
    attn_kwargs: dict,
) -> Tensor:
    """Apply exact disjoint 2D Window Attention on image tokens + full global attention on context tokens."""
    b, total, c = q.shape
    img_tokens = h * w
    if total < img_tokens:
        return attn_fn(q, k, v, heads, **attn_kwargs)
    ctx_len = total - img_tokens

    q_img = q[:, :img_tokens, :].view(b, h, w, c)
    k_img = k[:, :img_tokens, :].view(b, h, w, c)
    v_img = v[:, :img_tokens, :].view(b, h, w, c)

    q_ctx = q[:, img_tokens:, :] if ctx_len > 0 else None
    k_ctx = k[:, img_tokens:, :] if ctx_len > 0 else None
    v_ctx = v[:, img_tokens:, :] if ctx_len > 0 else None

    out_img = torch.empty_like(q_img)

    if not shifted and h % window == 0 and w % window == 0:
        nh, nw = h // window, w // window
        nwins = nh * nw
        qw = q_img.view(b, nh, window, nw, window, c).permute(0, 1, 3, 2, 4, 5).reshape(b * nwins, window * window, c).contiguous()
        kw = k_img.view(b, nh, window, nw, window, c).permute(0, 1, 3, 2, 4, 5).reshape(b * nwins, window * window, c).contiguous()
        vw = v_img.view(b, nh, window, nw, window, c).permute(0, 1, 3, 2, 4, 5).reshape(b * nwins, window * window, c).contiguous()
        if ctx_len > 0:
            kt = k_ctx.unsqueeze(1).expand(b, nwins, ctx_len, c).reshape(b * nwins, ctx_len, c)
            vt = v_ctx.unsqueeze(1).expand(b, nwins, ctx_len, c).reshape(b * nwins, ctx_len, c)
            kw = torch.cat((kw, kt), dim=1).contiguous()
            vw = torch.cat((vw, vt), dim=1).contiguous()
        ow = attn_fn(qw, kw, vw, heads, **attn_kwargs)
        out_img.copy_(ow.view(b, nh, nw, window, window, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, c))
    else:
        boxes = build_window_boxes(h, w, window, shifted)
        by_area: dict[int, list[tuple[int, int, int, int]]] = {}
        for box in boxes:
            area = (box[1] - box[0]) * (box[3] - box[2])
            by_area.setdefault(area, []).append(box)
        for area, group in by_area.items():
            g = len(group)
            qw = torch.cat([q_img[:, y0:y1, x0:x1, :].reshape(b, area, c) for y0, y1, x0, x1 in group], dim=0).contiguous()
            kw = torch.cat([k_img[:, y0:y1, x0:x1, :].reshape(b, area, c) for y0, y1, x0, x1 in group], dim=0).contiguous()
            vw = torch.cat([v_img[:, y0:y1, x0:x1, :].reshape(b, area, c) for y0, y1, x0, x1 in group], dim=0).contiguous()
            if ctx_len > 0:
                kt = k_ctx.repeat(g, 1, 1)
                vt = v_ctx.repeat(g, 1, 1)
                kw = torch.cat((kw, kt), dim=1).contiguous()
                vw = torch.cat((vw, vt), dim=1).contiguous()
            ow = attn_fn(qw, kw, vw, heads, **attn_kwargs)
            for gi, (y0, y1, x0, x1) in enumerate(group):
                out_img[:, y0:y1, x0:x1, :].copy_(ow[gi * b : (gi + 1) * b].view(b, y1 - y0, x1 - x0, c))

    out_img_flat = out_img.reshape(b, img_tokens, c)
    if ctx_len == 0:
        return out_img_flat
    out_ctx = attn_fn(q_ctx.contiguous(), k.contiguous(), v.contiguous(), heads, **attn_kwargs)
    return torch.cat((out_img_flat, out_ctx), dim=1)


def make_moss_window_attn_override(
    *,
    latent_hw: tuple[int, int] | None = None,
    window_size: int = 32,
    global_blocks: Iterable[int] = (0, 20, 41),
    max_sigma: float = 0.45,
    base_attn_fn: Callable | None = None,
    stats: dict | None = None,
) -> Callable:
    """Create a ComfyUI `optimized_attention_override` hook for MOSS-Image-Base low-sigma resampling.

    When `latent_hw` is None, reads `(H, W)` dynamically from `transformer_options["_moss_sr_latent_hw"]`
    (injected by `install_low_sigma_sr_accel`), supporting arbitrary aspect ratios and resolutions.
    """
    global_set = set(global_blocks)

    def override(original_func, *args, **kwargs):
        q, k, v, heads = args[0], args[1], args[2], args[3]
        t_opts = kwargs.get("transformer_options") or {}
        block_idx = t_opts.get("block_index")
        sigmas = t_opts.get("sigmas")
        sigma_val = float(sigmas.flatten()[0].item()) if sigmas is not None else 0.0
        mask = kwargs.get("mask")
        hw = latent_hw if latent_hw is not None else t_opts.get(_HW_OPTION_KEY)

        raw_q = q.tensor if hasattr(q, "tensor") else q
        raw_k = k.tensor if hasattr(k, "tensor") else k
        raw_v = v.tensor if hasattr(v, "tensor") else v

        use_fn = base_attn_fn if base_attn_fn is not None else original_func
        clean_kwargs = {kk: vv for kk, vv in kwargs.items() if kk not in ("transformer_options", "preferred_attention")}

        if hw is None:
            if stats is not None:
                stats["global_calls"] = stats.get("global_calls", 0) + 1
            return base_attn_fn(raw_q, raw_k, raw_v, heads, **clean_kwargs) if base_attn_fn is not None else original_func(*args, **kwargs)

        h, w = int(hw[0]), int(hw[1])
        img_tokens = h * w
        is_image_block = (
            block_idx is not None
            and raw_q.ndim == 3
            and raw_q.shape[1] >= img_tokens
            and mask is None
            and sigma_val <= max_sigma
        )
        if not is_image_block or block_idx in global_set or window_size <= 0 or window_size >= max(h, w):
            if stats is not None:
                stats["global_calls"] = stats.get("global_calls", 0) + 1
            if base_attn_fn is not None:
                return base_attn_fn(raw_q, raw_k, raw_v, heads, **clean_kwargs)
            return original_func(*args, **kwargs)

        if stats is not None:
            stats["window_calls"] = stats.get("window_calls", 0) + 1
        shifted = (int(block_idx) % 2) == 1
        return shifted_window_attention_core(
            raw_q,
            raw_k,
            raw_v,
            heads,
            h=h,
            w=w,
            window=window_size,
            shifted=shifted,
            attn_fn=use_fn,
            attn_kwargs=clean_kwargs,
        )

    return override


class GroupResidualDeltaCache:
    """Single-tensor contiguous middle-block residual reuse across low-sigma resampling steps."""

    def __init__(
        self,
        start_block: int,
        end_block: int,
        *,
        reuse_from_step: int = 1,
        delta_scale: float = 1.0,
        max_sigma: float = 0.45,
    ):
        if not (0 <= start_block < end_block):
            raise ValueError("Require 0 <= start_block < end_block")
        self.start_block = start_block
        self.end_block = end_block
        self.reuse_from_step = reuse_from_step
        self.delta_scale = delta_scale
        self.max_sigma = max_sigma
        self.reset()

    def reset(self) -> None:
        self._step_index = -1
        self._last_sigma: float | None = None
        self._run_token: int | None = None
        self._cached_shape: tuple[int, ...] | None = None
        self._h_in: dict[tuple[int, ...], Tensor] = {}
        self._cached_delta: dict[tuple[int, ...], Tensor] = {}
        self.blocks_executed = 0
        self.blocks_skipped = 0

    def install(self, model_patcher) -> None:
        for i in range(self.start_block, self.end_block):
            model_patcher.set_model_patch_replace(self._make_hook(i), "dit", "single_block", i)

    @staticmethod
    def _is_final_step(sample_sigmas, cur_sigma: float) -> bool:
        if sample_sigmas is None or not hasattr(sample_sigmas, "numel") or sample_sigmas.numel() < 2:
            return False
        pos = sample_sigmas.flatten()
        pos = pos[pos > 0]
        if pos.numel() == 0:
            return False
        return abs(cur_sigma - float(pos.min().item())) <= 1e-6

    def _make_hook(self, block_idx: int):
        def hook(block_args: dict, extra: dict):
            t_opts = block_args.get("transformer_options") or {}
            sigmas = t_opts.get("sigmas")
            sample_sigmas = t_opts.get("sample_sigmas")
            cur_sigma = float(sigmas.flatten()[0].item()) if sigmas is not None else -1.0
            cond_key = tuple(t_opts.get("cond_or_uncond", (0,)))
            img = block_args["img"]

            if cur_sigma > self.max_sigma:
                self.blocks_executed += 1
                return extra["original_block"](block_args)

            run_token = id(sample_sigmas) if sample_sigmas is not None else None
            is_last_step = self._is_final_step(sample_sigmas, cur_sigma)

            if block_idx == self.start_block:
                shape = tuple(img.shape)
                new_run = (
                    self._last_sigma is None
                    or cur_sigma > self._last_sigma + 1e-7
                    or (self._cached_shape is not None and self._cached_shape != shape)
                    or (run_token is not None and self._run_token is not None and run_token != self._run_token)
                )
                if new_run:
                    with _pause_comfy_malloc_graph():
                        self._h_in.clear()
                        self._cached_delta.clear()
                    self._step_index = 0
                    self._last_sigma = cur_sigma
                    self._run_token = run_token
                    self._cached_shape = shape
                elif abs(cur_sigma - self._last_sigma) > 1e-7:
                    self._step_index += 1
                    self._last_sigma = cur_sigma

            cached = self._cached_delta.get(cond_key)
            if (
                self._step_index >= self.reuse_from_step
                and cached is not None
                and cached.shape == img.shape
            ):
                self.blocks_skipped += 1
                if block_idx == self.start_block:
                    # Update x in-place so no tensor allocated inside ComfyUI's malloc_scope="block" escapes.
                    delta = cached
                    if delta.dtype != img.dtype or delta.device != img.device:
                        with _pause_comfy_malloc_graph():
                            delta = delta.to(device=img.device, dtype=img.dtype)
                    if self.delta_scale == 1.0:
                        img.add_(delta)
                    else:
                        img.add_(delta, alpha=self.delta_scale)
                if is_last_step and block_idx == self.end_block - 1:
                    with _pause_comfy_malloc_graph():
                        self._cached_delta.pop(cond_key, None)
                        self._h_in.pop(cond_key, None)
                return {"img": img}

            if block_idx == self.start_block and not is_last_step:
                with _pause_comfy_malloc_graph():
                    self._h_in[cond_key] = img.detach().clone()

            self.blocks_executed += 1
            out = extra["original_block"](block_args)

            if block_idx == self.end_block - 1 and cond_key in self._h_in:
                with _pause_comfy_malloc_graph():
                    h_in = self._h_in.pop(cond_key)
                    if not is_last_step:
                        self._cached_delta[cond_key] = (out["img"].detach() - h_in).to(dtype=torch.bfloat16)
            return out

        return hook


def install_low_sigma_sr_accel(
    model_patcher,
    *,
    window_size: int = 32,
    global_blocks: Iterable[int] = (0, 20, 41),
    max_sigma: float = 0.45,
    delta_span: tuple[int, int] | None = None,
    delta_reuse_from_step: int = 1,
    delta_scale: float = 1.0,
    stats: dict | None = None,
):
    """Clone `model_patcher` and attach auto-HW Shifted-Window Attention and optional Group Delta Reuse."""
    dut = model_patcher.clone()
    if window_size <= 0 and delta_span is None:
        return dut

    if window_size > 0:
        prev_wrapper = dut.model_options.get("model_function_wrapper")

        def _hw_wrapper(model_function, params):
            x = params["input"]
            c = dict(params["c"])
            t_opts = dict(c.get("transformer_options") or {})
            t_opts[_HW_OPTION_KEY] = (int(x.shape[-2]), int(x.shape[-1]))
            c["transformer_options"] = t_opts
            if prev_wrapper is not None:
                next_params = dict(params)
                next_params["c"] = c
                return prev_wrapper(model_function, next_params)
            return model_function(x, params["timestep"], **c)

        dut.set_model_unet_function_wrapper(_hw_wrapper)
        override = make_moss_window_attn_override(
            latent_hw=None,
            window_size=window_size,
            global_blocks=global_blocks,
            max_sigma=max_sigma,
            stats=stats,
        )
        dut.model_options.setdefault("transformer_options", {})["optimized_attention_override"] = override

    if delta_span is not None and delta_span[1] > delta_span[0]:
        cache = GroupResidualDeltaCache(
            delta_span[0],
            delta_span[1],
            reuse_from_step=delta_reuse_from_step,
            delta_scale=delta_scale,
            max_sigma=max_sigma,
        )
        cache.install(dut)

    return dut
