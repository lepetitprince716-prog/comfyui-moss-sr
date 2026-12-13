"""ComfyUI V3 nodes for MOSS-Image-Base Turbo v1 super-resolution and 4K decoding."""
from __future__ import annotations

from pathlib import Path
import threading

import torch
from comfy_api.latest import ComfyExtension, io
import folder_paths

from . import cas_polish, dit_accel, freq_lock, latent_sr, rk2_sampler, seedvr2_tiled, vae_4k

_LATENT_SR_CACHE: dict[tuple[str, str], tuple[latent_sr.Flux2LatentSR32, dict]] = {}
_CACHE_LOCK = threading.Lock()
_BICUBIC_FALLBACK = "none (bicubic_32ch)"


def _list_latent_sr_models() -> list[str]:
    names: list[str] = []
    for folder in ("latent_upscale_models", "upscale_models"):
        try:
            for item in folder_paths.get_filename_list(folder):
                if item.lower().endswith(".safetensors") and item not in names:
                    names.append(item)
        except Exception:
            pass
    return names + [_BICUBIC_FALLBACK]


def _resolve_latent_sr_path(name: str) -> Path:
    for folder in ("latent_upscale_models", "upscale_models"):
        try:
            p = folder_paths.get_full_path(folder, name)
            if p and Path(p).is_file():
                return Path(p)
        except Exception:
            pass
    p = Path(name).expanduser()
    if p.is_file():
        return p
    raise FileNotFoundError(f"Could not find LatentSR checkpoint {name!r} in latent_upscale_models or upscale_models")


def _get_cached_latent_sr(name: str, device: torch.device) -> tuple[latent_sr.Flux2LatentSR32, dict]:
    path = _resolve_latent_sr_path(name)
    key = (str(path.resolve()), str(device))
    with _CACHE_LOCK:
        cached = _LATENT_SR_CACHE.get(key)
        if cached is not None:
            return cached
        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        model, cfg = latent_sr.load_latent_sr(path, device=device, dtype=dtype)
        _LATENT_SR_CACHE[key] = (model, cfg)
        return model, cfg


def _parse_block_list(spec: str) -> tuple[int, ...]:
    out: list[int] = []
    for tok in spec.split(","):
        s = tok.strip()
        if s:
            out.append(int(s))
    return tuple(out)


class MOSSLatentSRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        options = _list_latent_sr_models()
        preferred = next(
            (n for n in options if "MOSS-Flux2-LatentSR-32ch-v2" in n),
            next((n for n in options if "MOSS-Flux2-LatentSR-32ch" in n), options[0]),
        )
        return io.Schema(
            node_id="MOSSLatentSRUpscale",
            display_name="MOSS FLUX.2 Latent SR Upscale (32ch)",
            category="latent/upscale",
            description=(
                "Phase-correct 2x or 4x latent super-resolution in unnormalized 32-channel FLUX.2 space. "
                "Supports trained Flux2-LatentSR-32ch weights (1-hop 2x or 2-hop 4x with sharpness control) "
                "or zero-training 32-channel bicubic interpolation."
            ),
            inputs=[
                io.Latent.Input("samples"),
                io.Vae.Input("vae"),
                io.Combo.Input("model_name", options=options, default=preferred),
                io.Combo.Input("scale", options=["2x", "4x"], default="2x"),
                io.Float.Input(
                    "sharpness_hff",
                    default=1.0,
                    min=0.0,
                    max=1.5,
                    step=0.05,
                    tooltip="FiLM high-frequency sharpness control for Flux2-LatentSR-32ch (1.0 neutral, <1.0 softer, >1.0 crisper).",
                ),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(
        cls,
        samples: dict,
        vae,
        model_name: str,
        scale: str = "2x",
        sharpness_hff: float = 1.0,
    ) -> io.NodeOutput:
        z = samples["samples"]
        bn_mean, bn_var, bn_eps = latent_sr.extract_vae_bn_stats(vae)
        hops = 2 if scale == "4x" else 1
        if model_name == _BICUBIC_FALLBACK:
            factor = 4.0 if hops == 2 else 2.0
            up = latent_sr.upscale_flux2_latent_32ch(
                z, factor, factor, mode="bicubic", bn_mean=bn_mean, bn_var=bn_var, eps=bn_eps
            )
        else:
            dev = z.device if z.device.type != "cpu" else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
            model, _ = _get_cached_latent_sr(model_name, dev)
            up = latent_sr.upscale_packed_latent(
                z, model, bn_mean=bn_mean, bn_var=bn_var, bn_eps=bn_eps, hff=sharpness_hff, hops=hops
            )
        out = samples.copy()
        out["samples"] = up
        return io.NodeOutput(out)


class MOSSSRDiTAccelerate(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MOSSSRDiTAccelerate",
            display_name="MOSS SR DiT Accelerate (Window + Delta)",
            category="advanced/model",
            description=(
                "Accelerates low-sigma 2K/4K MOSS-Image-Base resampling via alternating shifted 2D window attention "
                "(auto-detecting arbitrary aspect ratios) and optional middle-block residual delta reuse. "
                "Inactive above max_sigma and fully compatible with MOSS-Image-Base style/character LoRAs."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("preset", options=list(dit_accel.PRESET_NAMES), default="turbo_delta"),
                io.Int.Input("window_size", optional=True, default=32, min=0, max=256, step=8),
                io.String.Input("global_blocks", optional=True, default="0,20,41"),
                io.Float.Input("max_sigma", optional=True, default=0.45, min=0.0, max=1.0, step=0.01),
                io.Int.Input("delta_start_block", optional=True, default=0, min=0, max=41, step=1),
                io.Int.Input("delta_end_block", optional=True, default=0, min=0, max=42, step=1),
                io.Float.Input("delta_scale", optional=True, default=1.0, min=0.0, max=1.5, step=0.05),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        preset: str = "turbo_delta",
        window_size: int = 32,
        global_blocks: str = "0,20,41",
        max_sigma: float = 0.45,
        delta_start_block: int = 0,
        delta_end_block: int = 0,
        delta_scale: float = 1.0,
    ) -> io.NodeOutput:
        if preset == "custom":
            ws = int(window_size)
            gblocks = _parse_block_list(global_blocks)
            msig = float(max_sigma)
            dspan = (int(delta_start_block), int(delta_end_block)) if delta_end_block > delta_start_block else None
            dscale = float(delta_scale)
            dstep = 1
        elif preset in dit_accel.PRESETS:
            p = dit_accel.PRESETS[preset]
            ws = p.window_size
            gblocks = p.global_blocks
            msig = p.max_sigma
            dspan = (p.delta_start, p.delta_end) if p.delta_end > p.delta_start else None
            dscale = p.delta_scale
            dstep = p.delta_reuse_from_step
        else:
            raise ValueError(f"Unknown preset {preset!r}")

        patched = dit_accel.install_low_sigma_sr_accel(
            model,
            window_size=ws,
            global_blocks=gblocks,
            max_sigma=msig,
            delta_span=dspan,
            delta_reuse_from_step=dstep,
            delta_scale=dscale,
        )
        return io.NodeOutput(patched)


def _release_vram_for_4k_vae(target_device: torch.device, needed_gb: float) -> None:
    if target_device.type != "cuda":
        return
    try:
        import comfy.model_management as mm  # type: ignore

        mm.free_memory(int(needed_gb * (1024**3)), target_device)
    except Exception:
        pass
    torch.cuda.empty_cache()


class MOSSFastExact4KVAEDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MOSSFastExact4KVAEDecode",
            display_name="MOSS Fast Exact-GN 4K VAE Decode",
            category="latent",
            description=(
                "Seam-free exact GroupNorm 4K FLUX.2 VAE decoder that fuses Level-2 upsample with Level-3 block 0 "
                "so the 12 GiB 4K 192-channel tensor never materializes on 16 GB GPUs."
            ),
            inputs=[
                io.Latent.Input("samples"),
                io.Vae.Input("vae"),
                io.Combo.Input(
                    "mode",
                    options=["fast_native_fp16", "fast_native_bf16", "fp16conv_fp32gn_l3", "exact_fp32_l3"],
                    default="fast_native_fp16",
                ),
                io.Int.Input("strip_rows", default=256, min=64, max=1024, step=64),
                io.Boolean.Input("allow_tf32", default=True),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        samples: dict,
        vae,
        mode: str = "fast_native_fp16",
        strip_rows: int = 256,
        allow_tf32: bool = True,
    ) -> io.NodeOutput:
        z = samples["samples"]
        fsm = getattr(vae, "first_stage_model", vae)
        target_device = torch.device("cuda") if torch.cuda.is_available() else z.device
        prev_device = next(fsm.parameters()).device
        try:
            _release_vram_for_4k_vae(target_device, 10.5)
            if prev_device != target_device:
                fsm.to(device=target_device)
            fsm.eval()
            raw = vae_4k.decode_comfy_fast_exact_4k(
                vae,
                z.to(device=target_device),
                is_packed=None,
                mode=mode,
                tf32=allow_tf32,
                strip_rows=int(strip_rows),
            )
            img = raw.clamp(-1.0, 1.0).add(1.0).mul(0.5).permute(0, 2, 3, 1).contiguous().cpu()
        finally:
            if prev_device != target_device:
                fsm.to(device=prev_device)
            if target_device.type == "cuda":
                torch.cuda.empty_cache()
        return io.NodeOutput(img)


class MOSSFastExact4KVAEEncode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MOSSFastExact4KVAEEncode",
            display_name="MOSS Fast Exact-GN 4K VAE Encode",
            category="latent",
            description=(
                "Seam-free exact global-GroupNorm 4K FLUX.2 VAE encoder that fits 4096x4096 on 16 GB GPUs "
                "without tiled GroupNorm contrast compression (-6 to -15 dB loss in standard VAEEncodeTiled)."
            ),
            inputs=[
                io.Image.Input("pixels"),
                io.Vae.Input("vae"),
                io.Combo.Input(
                    "mode",
                    options=["fast_native_fp16", "fast_native_bf16", "fp16conv_fp32gn_l3", "exact_fp32_l3"],
                    default="fast_native_fp16",
                ),
                io.Int.Input("strip_rows", default=256, min=64, max=1024, step=64),
                io.Boolean.Input("allow_tf32", default=True),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(
        cls,
        pixels: torch.Tensor,
        vae,
        mode: str = "fast_native_fp16",
        strip_rows: int = 256,
        allow_tf32: bool = True,
    ) -> io.NodeOutput:
        if hasattr(vae, "vae_encode_crop_pixels"):
            pixels = vae.vae_encode_crop_pixels(pixels)
        fsm = getattr(vae, "first_stage_model", vae)
        target_device = torch.device("cuda") if torch.cuda.is_available() else pixels.device
        prev_device = next(fsm.parameters()).device
        try:
            _release_vram_for_4k_vae(target_device, 6.5)
            if prev_device != target_device:
                fsm.to(device=target_device)
            fsm.eval()
            rgb = pixels[:, :, :, :3].permute(0, 3, 1, 2).contiguous().to(device=target_device, dtype=torch.float32)
            rgb = vae.process_input(rgb) if hasattr(vae, "process_input") else rgb.mul(2.0).sub(1.0)
            z = vae_4k.encode_comfy_fast_exact_4k(
                vae,
                rgb,
                pack=True,
                mode=mode,
                tf32=allow_tf32,
                strip_rows=int(strip_rows),
            ).cpu()
        finally:
            if prev_device != target_device:
                fsm.to(device=prev_device)
            if target_device.type == "cuda":
                torch.cuda.empty_cache()
        return io.NodeOutput({"samples": z})


class MOSSGuidedFreqLock(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MOSSGuidedFreqLock",
            display_name="MOSS Guided Frequency Lock",
            category="image/postprocessing",
            description=(
                "Edge-preserving O(HW) guided filter that locks low-frequency color and lighting to the base image "
                "while preserving crisp high-frequency super-resolution details."
            ),
            inputs=[
                io.Image.Input("sr_image"),
                io.Image.Input("source_image"),
                io.Int.Input("radius", default=16, min=1, max=64, step=1),
                io.Float.Input("eps", default=0.025, min=1e-5, max=0.5, step=0.005),
                io.Boolean.Input("ok_lab", default=False),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        sr_image: torch.Tensor,
        source_image: torch.Tensor,
        radius: int = 16,
        eps: float = 0.025,
        ok_lab: bool = False,
    ) -> io.NodeOutput:
        locked = freq_lock.guided_freq_lock_bhwc(
            sr_image, source_image, radius=int(radius), eps=float(eps), ok_lab=bool(ok_lab)
        )
        return io.NodeOutput(locked)


class MOSSAntiRingingCAS(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MOSSAntiRingingCAS",
            display_name="MOSS Anti-Ringing MTF Polish (Normal / CAS)",
            category="image/postprocessing",
            description=(
                "Anti-ringing MTF restoration for FLUX.2 VAE decoding. Default 'normal_directional' performs "
                "structure-tensor normal-only 1D deconvolution strictly clamped to the 3x3 neighborhood and "
                "[0, 1] RGB gamut with 16-point period-4 spectral balance; 'cas_isotropic' provides AMD CAS."
            ),
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("mode", options=["normal_directional", "cas_isotropic"], default="normal_directional"),
                io.Float.Input(
                    "strength",
                    default=0.40,
                    min=0.0,
                    max=1.5,
                    step=0.05,
                    tooltip="Normal deconvolution beta (0.35-0.50 recommended) or CAS blend weight in [0, 1] (0 = identity).",
                ),
                io.Float.Input(
                    "sharpness",
                    default=0.75,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="Adaptive peak sharpness used only in cas_isotropic mode.",
                ),
                io.Boolean.Input("spectral_balance", default=True),
                io.Boolean.Input("use_gpu", default=True),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        mode: str = "normal_directional",
        strength: float = 0.40,
        sharpness: float = 0.75,
        spectral_balance: bool = True,
        use_gpu: bool = True,
    ) -> io.NodeOutput:
        polished = cas_polish.anti_ringing_polish_bhwc(
            image,
            mode=str(mode),
            strength=float(strength),
            sharpness=float(sharpness),
            spectral_balance=bool(spectral_balance),
            use_gpu=bool(use_gpu),
        )
        return io.NodeOutput(polished)


class MOSSFlowRK2Sampler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MOSSFlowRK2Sampler",
            display_name="MOSS Flow RK2 Sampler (2-NFE 2nd-Order)",
            category="sampling/custom_sampling/samplers",
            description=(
                "True O(h^3) 2nd-order RK2 rectified-flow sampler for 2-NFE low-sigma refinement "
                "(e.g. Ralston [0.26, 0.0867, 0.0] or [0.26, 0.11, 0.0]), avoiding 2-step Euler fallback, "
                "with optional final-endpoint raw 32-channel 2x2 range-nullspace projection."
            ),
            inputs=[
                io.Float.Input(
                    "consistency_weight",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="Optional raw 32ch 2x2 range-nullspace projection weight applied ONLY to final endpoint (0 = off).",
                ),
                io.Latent.Input("anchor_latent", optional=True),
                io.Vae.Input("vae", optional=True),
            ],
            outputs=[io.Sampler.Output()],
        )

    @classmethod
    def execute(
        cls,
        consistency_weight: float = 0.0,
        anchor_latent: dict | None = None,
        vae=None,
    ) -> io.NodeOutput:
        import comfy.samplers

        anchor_raw = None
        bn_stats = None
        w = float(consistency_weight)
        if w > 0.0 and anchor_latent is not None and vae is not None:
            bn_mean, bn_var, bn_eps = latent_sr.extract_vae_bn_stats(vae)
            bn_stats = (bn_mean, bn_var, bn_eps)
            anc = anchor_latent["samples"]
            anchor_raw = (
                latent_sr.unpatchify_flux2_latent(anc, bn_mean, bn_var, bn_eps)
                if anc.shape[1] == 128
                else anc.float()
            ).detach()
        fn = rk2_sampler.make_comfy_rk2_sampler_fn(
            anchor_raw_32=anchor_raw, bn_stats=bn_stats, consistency_weight=w
        )
        return io.NodeOutput(comfy.samplers.KSAMPLER(fn))


class MOSSSeedVR2TiledUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MOSSSeedVR2TiledUpscale",
            display_name="MOSS SeedVR2 Tiled 4K Upscale (Cosine-Feathered)",
            category="image/upscaling",
            description=(
                "1-step native SeedVR2 4K restoration with cosine-feathered overlapping tiles (default 1536px / 256px "
                "overlap) for zero-seam, low-VRAM dual-domain upscaling on 12-16 GB GPUs. Feed 4x Lanczos for "
                "photorealistic photography, or 4xNomos2_realplksr for clean anime/illustration linework."
            ),
            inputs=[
                io.Image.Input("image"),
                io.Model.Input("model"),
                io.Vae.Input("vae"),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, step=1),
                io.Int.Input("tile_size", default=1536, min=512, max=4096, step=64),
                io.Int.Input("overlap", default=256, min=64, max=512, step=32),
                io.Combo.Input(
                    "color_correction",
                    options=list(seedvr2_tiled.VALID_COLOR_CORRECTIONS),
                    default="lab",
                ),
                io.Float.Input(
                    "prepass_2k_mix",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    optional=True,
                    tooltip="Optional half-resolution SeedVR2 pre-pass blend before 4K tiling (0.0 = fast 1-pass; 0.5 = sharper photorealistic eyes/lashes without 2-stage over-smoothing).",
                ),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        model,
        vae,
        seed: int = 0,
        tile_size: int = 1536,
        overlap: int = 256,
        color_correction: str = "lab",
        prepass_2k_mix: float = 0.0,
    ) -> io.NodeOutput:
        runner = seedvr2_tiled.make_comfy_seedvr2_tile_runner(
            model, vae, color_correction=color_correction
        )
        out = seedvr2_tiled.tiled_seedvr2_upscale_bhwc(
            image,
            runner,
            seed=int(seed),
            tile_size=int(tile_size),
            overlap=int(overlap),
            prepass_2k_mix=float(prepass_2k_mix),
        )
        return io.NodeOutput(out)


class MOSSSuperResolutionExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            MOSSLatentSRUpscale,
            MOSSSRDiTAccelerate,
            MOSSFastExact4KVAEDecode,
            MOSSFastExact4KVAEEncode,
            MOSSGuidedFreqLock,
            MOSSAntiRingingCAS,
            MOSSFlowRK2Sampler,
            MOSSSeedVR2TiledUpscale,
        ]


async def comfy_entrypoint() -> MOSSSuperResolutionExtension:
    return MOSSSuperResolutionExtension()
