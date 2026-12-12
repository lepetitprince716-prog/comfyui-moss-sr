# comfyui-moss-sr

ComfyUI custom nodes and reference workflows for fast **1K → 2K** and **1K → 4K** super-resolution on **MOSS-Image-Base Turbo v1** (and compatible FLUX.2 32-channel latent backbones), preserving third-party `MOSS-Image-Base` style and character LoRAs without retraining.

[简体中文](README.zh-CN.md) · [Quickstart](#installation--model-downloads) · [Workflows](#included-api-workflows) · [Benchmarks](#benchmarks-nvidia-rtx-5080-16-gb-comfyui-v0460) · [Weights & Figures on Hugging Face](https://huggingface.co/kefallrain/comfyui-moss-sr)

- **Flagship 4K Quality Pipeline** (`moss_sr_4k_pixel_seeded_frontier.api.json`): **3.43–3.52 s** warm 4K SR stage (**8.29 s** median full 1K → 4K end-to-end on RTX 5080 16 GB) using only a single `4.5 MB` `2xHFA2k_LUDVAE_SPAN` upscaler, exact global-GN 2K VAE encoding, 2-NFE RK2 DiT refinement, and post-SPAN 4K frequency locking.
- **Fastest 4K Pipeline** (`moss_sr_4k_fast_frontier.api.json`): **2.45 s** warm 4K SR stage using the `44.6 MB` 32-channel latent upsampler `MOSS-Flux2-LatentSR-32ch-v1.safetensors`.
- **Seam-Free 4K FLUX.2 VAE Encode & Decode on 16 GB GPUs**: Eliminates spatial tile seams and the `13.1–16.4 dB` contrast collapse caused by tiled FLUX.2 VAE encoding (`41.86–41.88 dB` 4K roundtrip PSNR at `5.99 GiB` peak alloc).

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-sr/resolve/main/assets/01-4k-pixel-seeded-1to1-showcase.png" alt="Flagship 4K pixel-seeded 1:1 micro-detail comparison" width="100%">
</p>

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-sr/resolve/main/assets/02-4k-lora-preservation-1to1.png" alt="Third-party MOSS-Image-Base style LoRA preservation at 4096x4096" width="100%">
</p>

## Overview

`comfyui-moss-sr` provides seven modular ComfyUI V3 nodes designed for 16 GB consumer GPUs:

1. **Phase-Correct 32-Channel Latent Super-Resolution (`MOSSLatentSRUpscale`)**
   Unpacks FLUX.2's `128ch` (`16×`) BatchNorm-normalized latent back to the true `32ch` (`8×`) spatial lattice in FP32, applies a 2× residual ConvNeXt upsampler (`MOSS-Flux2-LatentSR-32ch-v1.safetensors`, 11.15M parameters) with FiLM sharpness modulation (`sharpness_hff` in `[0.0, 1.5]`), and re-packs with exact VAE BatchNorm statistics. Supports 1-hop (`2×`) and 2-hop (`4×`) latent upscaling, plus a zero-weights `none (bicubic_32ch)` fallback.
2. **Low-Sigma Shifted-Window & Group-Delta DiT Acceleration (`MOSSSRDiTAccelerate`)**
   Accelerates low-sigma (`sigma <= 0.45`) 2K/4K DiT refinement by alternating disjoint 2D shifted-window self-attention with configurable global anchor blocks and middle-block residual delta reuse across refinement steps. Includes `turbo_delta` (2K) and `turbo_delta_4k` (native 4K, zero global blocks) presets. Automatically reads `(H, W)` per forward call to support square and non-square aspect ratios, stays inactive during high-sigma 1K generation, and remains compatible with `MOSS-Image-Base` LoRAs.
3. **True 2nd-Order 2-NFE Rectified-Flow Sampler (`MOSSFlowRK2Sampler`)**
   Performs exact `O(h^3)` 2nd-order Runge-Kutta integration for 2-NFE low-sigma refinement (such as Ralston `[0.26, 0.0867, 0.0]` or `[0.26, 0.11, 0.0]`), avoiding silent 1st-order Euler fallback on zero-terminal schedules. Includes optional final-endpoint raw 32-channel 2×2 range-nullspace consistency projection.
4. **Seam-Free Exact-GN 4K FLUX.2 VAE Decode (`MOSSFastExact4KVAEDecode`)**
   Decodes `4096×4096` FLUX.2 latents on 16 GB GPUs without spatial tile seams or OOM. Provides single-pass native FP16/BF16 decoding (`fast_native_fp16` / `fast_native_bf16`) and strip-fused Level-2→Level-3 exact Welford GroupNorm decoding (`fp16conv_fp32gn_l3` / `exact_fp32_l3`) that avoids materializing the 12 GiB 4K 192-channel intermediate tensor. Keeps `vae.bn` statistics in FP32 and losslessly restores FP32 decoder weights after temporary half-precision runs.
5. **Seam-Free Exact-GN 4K FLUX.2 VAE Encode (`MOSSFastExact4KVAEEncode`)**
   Encodes `4096×4096` images into FLUX.2 latents with exact global Welford GroupNorm in strips (`5.99 GiB` peak alloc in FP16/BF16), eliminating the `13.1–16.4 dB` 4K encode-decode roundtrip PSNR drop and global contrast compression introduced when tiled encoding changes per-tile normalization and attention context. `exact_fp32_l3` matches full-frame FP32 encoding within `<1e-5` max latent error on unit-test inputs, while `fast_native_fp16` and `fast_native_bf16` preserve the same `41.86–41.88 dB` 4K roundtrip PSNR in half the time and VRAM.
6. **Anisotropic Directional & Anti-Ringing Polish (`MOSSAntiRingingCAS`)**
   Sharpens decoded 2K/4K outputs without haloing or adding period-4/Nyquist grid energy. Default `normal_directional` mode computes luminance structure-tensor edge-weighted directional sharpening clamped strictly to the `3×3` local neighborhood and `[0, 1]` RGB gamut, and balances per-`(y mod 4, x mod 4)` phase updates to zero net sum so the sharpening increment contributes zero energy at the 16 period-4/Nyquist DFT bins. Also provides `cas_isotropic` (AMD CAS).
7. **Guided Frequency Lock (`MOSSGuidedFreqLock`)**
   Fast `O(HW)` edge-preserving guided filter that locks low-frequency color and lighting to the 1K base image while retaining high-frequency 2K/4K detail, eliminating multi-pass upscaler luminance/color drift.

## Installation & Model Downloads

1. Clone this repository into your ComfyUI `custom_nodes/` directory:
   ```sh
   git clone https://github.com/lepetitprince716-prog/comfyui-moss-sr.git ComfyUI/custom_nodes/comfyui-moss-sr
   ```
2. Download the required weights for your chosen workflow:

| Model | Target Directory | Size | License | Source / Usage |
|---|---|---:|---|---|
| `moss_base_turbo_v1_int8_convrot.safetensors` *(or BF16 / LoRA)* | `ComfyUI/models/diffusion_models/` | 5.4 GB | Apache-2.0 | [MOSS-Image-Base Turbo v1 (Hugging Face)](https://huggingface.co/kefallrain?search_models=moss-turbo) — base 1K & 2K DiT |
| `2xHFA2k_LUDVAE_SPAN.safetensors` | `ComfyUI/models/upscale_models/` | 4.5 MB | CC-BY-4.0 | [Phips/2xHFA2k_LUDVAE_SPAN](https://huggingface.co/Phips/2xHFA2k_LUDVAE_SPAN) — required for `pixel_seeded_frontier` & `fast_frontier` |
| `MOSS-Flux2-LatentSR-32ch-v1.safetensors` | `ComfyUI/models/latent_upscale_models/` | 44.6 MB | Apache-2.0 | [kefallrain/comfyui-moss-sr](https://huggingface.co/kefallrain/comfyui-moss-sr) — optional; required for `fast_frontier`, `2k_turbo`, and `4k_hybrid` |
| `flux2-vae_small.safetensors` *(or `flux2-vae.safetensors`)* | `ComfyUI/models/vae/` | 168 MB | Apache-2.0 | Standard FLUX.2 32-channel VAE |
| `qwen3.5_9b_bf16.safetensors` *(or slim W4A8/W8A16)* | `ComfyUI/models/text_encoders/` | 18 GB / 4.9 GB | Apache-2.0 | Reference workflows use stock `CLIPLoader`; on 16 GB GPUs, pairing with [comfyui-moss-accel](https://github.com/lepetitprince716-prog/comfyui-moss-accel) slim Qwen3.5-9B loaders avoids text-encoder offloading overhead |

3. Restart ComfyUI. The seven nodes appear under `latent/upscale`, `advanced/model`, `sampling/custom_sampling/samplers`, `latent`, and `image/postprocessing`.

## Included API Workflows

- **`workflows/moss_sr_4k_pixel_seeded_frontier.api.json`** *(Recommended 4K Quality Flagship)*: 1K Turbo generation → `2xHFA2k_LUDVAE_SPAN` (crisp 2K pixel seed) → `MOSSFastExact4KVAEEncode` (global-GN 2K FP16 encode) → 2K generative DiT refinement (`MOSSSRDiTAccelerate (turbo_delta)` + `MOSSFlowRK2Sampler`, Ralston `[0.26, 0.0867, 0.0]`) → `VAEDecode` → `2xHFA2k_LUDVAE_SPAN` (`2K → 4K`) → post-SPAN 4K `MOSSGuidedFreqLock (radius=32)`. Needs only the single `4.5 MB` SPAN weight.
- **`workflows/moss_sr_4k_pixel_seeded_frontier_lora.api.json`** *(Flagship 4K + Third-Party LoRA)*: Same flagship pixel-seeded 4K graph with `LoraLoaderModelOnly` wired upstream of `ModelSamplingAuraFlow`, sharing the same `MOSS-Image-Base` style or character LoRA consistently across both 1K generation and 2K DiT refinement.
- `workflows/moss_sr_4k_fast_frontier.api.json` *(Fastest 4K)*: 1K → `MOSSLatentSRUpscale (2×)` → 2K generative DiT refinement (`MOSSFlowRK2Sampler`, Ralston `[0.26, 0.0867, 0.0]`) → `VAEDecode` → native 2× SPAN (`2xHFA2k_LUDVAE_SPAN`) → post-SPAN 4K `MOSSGuidedFreqLock (radius=32)`.
- `workflows/moss_sr_2k_turbo.api.json`: 1K 8-step Turbo generation → `MOSSLatentSRUpscale (2×, hff=1.0)` → `MOSSSRDiTAccelerate (turbo_delta)` 2-NFE → `VAEDecode` → `MOSSGuidedFreqLock`.
- `workflows/moss_sr_4k_hybrid.api.json`: Extends the 2K Turbo pipeline with Hop-2 `MOSSLatentSRUpscale (2×, sharpness_hff=0.85)` → `MOSSFastExact4KVAEDecode (fast_native_fp16)` → `MOSSGuidedFreqLock`.
- `workflows/moss_sr_4k_native_masterwork.api.json`: Full native 4K generative refinement via `MOSSSRDiTAccelerate (turbo_delta_4k)` + `MOSSFlowRK2Sampler` (`[0.24, 0.08, 0.0]`) → `MOSSFastExact4KVAEDecode (fast_native_fp16)` → `MOSSAntiRingingCAS (normal_directional, strength=0.40)` → `MOSSGuidedFreqLock`.

## Benchmarks (NVIDIA RTX 5080 16 GB, ComfyUI v0.46.0)

### Isolated Super-Resolution Stage Timings

Warm super-resolution stage timings measured on `moss_base_turbo_v1_int8_convrot.safetensors` + `flux2-vae_small.safetensors` starting from existing 1K latents/RGB and pre-encoded text conditioning (excluding base 1K generation, text encoding, and disk saving):

| Pipeline | Output | DiT Time | SR Stage Time | Notes |
|---|---|---:|---:|---|
| 2K 0-NFE (`LatentSR -> VAE -> FreqLock`, warm) | `2048×2048` | — | **0.47 s** | `12.6 ms` latent SR; fast preview |
| **2K Turbo Flagship (`turbo_delta` 2-NFE)** | `2048×2048` | **1.28 s** | **1.73 s** | `-28%` vs unaccelerated 2-NFE (`2.40 s`); faster than 2× RCAN (`1.87 s`) |
| 2K Shifted-Window Only (`window32` 2-NFE) | `2048×2048` | 1.51 s | 1.97 s | No delta reuse |
| **4K Pixel-Seeded Frontier (`2xSPAN -> Exact-GN 2K -> RK2 -> 2xSPAN -> 4K FreqLock`)** | `4096×4096` | **1.28–1.36 s** | **3.43–3.52 s** | Recommended quality flagship (`207 ms` 2K SPAN + `821–826 ms` Exact-GN encode + `1.28–1.36 s` DiT + `432 ms` 2K VAE + `634 ms` 4K SPAN + `55 ms` 4K FreqLock; single `4.5 MB` model, `slope 0.984–0.996`) |
| **4K Fast Frontier (`LatentSR-v1 -> RK2 -> 2xSPAN -> 4K FreqLock`)** | `4096×4096` | **1.30 s** | **2.45 s** | Fastest 4K (`15 ms` LatentSR + `1.30 s` DiT + `432 ms` 2K VAE + `640 ms` 4K SPAN + `55 ms` 4K FreqLock; `slope 0.978–0.994`) |
| 4K 0-NFE (`2-hop LatentSR -> fast_native_fp16 -> FreqLock`) | `4096×4096` | — | **4.47 s** | `69–77 ms` for both latent hops combined |
| **4K Hybrid Flagship (`turbo_delta` + Hop-2 `hff=0.85`)** | `4096×4096` | **1.28 s** | **5.73–5.76 s** | `1.7×` faster than 4× RCAN (`9.61–9.94 s`), `12.49 GiB` peak alloc, zero seams |
| **4K Native DiT Stage (`turbo_delta_4k` 2-NFE + `fast_native_fp16`)** | `4096×4096` | **5.06–5.73 s** | **10.8–11.5 s** | 4K DiT + 4K VAE stage only; full two-stage `2K + 4K` workflow adds the `~1.9 s` 2K pass |
| 2:3 Portrait (`640×960 -> 1280×1920 -> 2560×3840`) | `1280×1920` / `2560×3840` | **0.76 s** | 1.83 s (4× VAE+Lock) | Non-square auto-HW verified seam-free |

### End-to-End 30-Scene 4K Production Benchmark (`moss_sr_4k_pixel_seeded_frontier`)

Measured end-to-end through ComfyUI v0.46.0 on RTX 5080 16 GB across 30 high-detail `4096×4096` renders (including 22 base Turbo v1 scenes across varied illustration/mechanical/cel/ukiyo-e/mural styles and 8 scenes across four third-party `MOSS-Image-Base` style LoRAs at `0.85` strength, with slim W4A8 text encoding and lossless PNG saving):

| Metric | 30-Image Result (`4096×4096`) |
|---|---|
| **Warm End-to-End Time (1K 8-step + 4K SR + PNG save)** | **8.29 s** median · **8.42 s** mean (`8.11–9.28 s`; first cold load `26.34 s`) |
| **1K ↔ 4K Fidelity (`PSNR`, 4K downsampled vs. 1K base)** | **30.98 dB** mean (`27.33–34.53 dB`) |
| **Global Color Drift (`|mean RGB bias|`, 0–255 scale)** | **0.027 RGB** mean · **0.130 RGB** max |
| **Contrast Preservation (`std_4K_down / std_1K`)** | **1.0011** mean (`0.9951–1.0289`) |
| **VRAM / Stability** | `11.6 GiB / 16.3 GiB` steady-state, zero OOM, zero tile seams |

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-sr/resolve/main/assets/03-4k-gallery-grid.jpg" alt="4x3 gallery of 4096x4096 renders produced with moss_sr_4k_pixel_seeded_frontier" width="100%">
</p>

### Standalone 4K FLUX.2 VAE Decode Modes (`4096×4096`, RTX 5080 16 GB)

| Mode | Decode Time | Peak Alloc | Precision / Notes |
|---|---:|---:|---|
| `fast_native_fp16` | **3.47–4.68 s** | 6.59 GiB | Single-pass native FP16, zero seams, zero NaN |
| `fast_native_bf16` | 3.73 s | 6.62 GiB | Single-pass native BF16 (FP32 exponent range) |
| `fp16conv_fp32gn_l3` | 13.16 s | 7.23 GiB | Strip-fused FP16 conv + exact FP32 Welford GroupNorm |
| `exact_fp32_l3` (`allow_tf32=True` / `False`) | 15.59 s / 18.14 s | 12.87 / 12.11 GiB | Strip-fused FP32 (avoids 12 GiB 192-ch intermediate; matches full FP32 within `<2e-5` on unit tests) |

### Standalone 4K FLUX.2 VAE Encode & Roundtrip PSNR (`4096×4096`, RTX 5080 16 GB)

All encoded 4K latents were decoded uniformly with `MOSSFastExact4KVAEDecode (fast_native_fp16)` on a `4096×4096` anime test image:

| Encoder | Encode Time | Peak Alloc | 4K Roundtrip PSNR | Contrast Slope / Notes |
|---|---:|---:|---:|---|
| **`MOSSFastExact4KVAEEncode` (`fast_native_fp16`)** | **7.66 s** | **5.99 GiB** | **41.86 dB** | `0.982` slope (`+16.43 dB` vs tiled-512) |
| **`MOSSFastExact4KVAEEncode` (`fast_native_bf16`)** | **7.78 s** | **5.99 GiB** | **41.88 dB** | `0.982` slope |
| `MOSSFastExact4KVAEEncode` (`fp16conv_fp32gn_l3`) | 15.52 s | 11.06 GiB | 41.88 dB | `0.982` slope (`0.0007` latent RMSE vs FP32) |
| `MOSSFastExact4KVAEEncode` (`exact_fp32_l3`) | 15.64 s | 11.56 GiB | 41.87 dB | `0.982` slope (exact FP32 reference) |
| ComfyUI `VAEEncodeTiled` (`tile=512, overlap=64`) | 3.87 s | 0.46 GiB | 25.43 dB | `0.787` slope (`-16.43 dB` contrast compression) |
| ComfyUI `VAEEncodeTiled` (`tile=1024, overlap=64`) | 3.66 s | 0.84 GiB | 28.75 dB | `0.868` slope (`-13.11 dB` contrast compression) |

### Standalone 2× SPAN & 4K Post-Processing Timings (RTX 5080 16 GB)

| Operator | Resolution | Median Time | Peak Alloc | Notes |
|---|---|---:|---:|---|
| `2xHFA2k_LUDVAE_SPAN` (`ImageUpscaleWithModel`) | `1024 -> 2048` | **192.0 ms** | 0.96 GiB | ComfyUI native tiled FP32 execution |
| `2xHFA2k_LUDVAE_SPAN` (`ImageUpscaleWithModel`) | `2048 -> 4096` | **543.6 ms** | 1.00 GiB | `634–691 ms` inside end-to-end 4K pipelines |
| `MOSSAntiRingingCAS` (`normal_directional`, `0.40`) | `4096×4096` | **17.5 ms** / **58.4 ms** | 2.00 / 2.19 GiB | GPU kernel / full ComfyUI node (with CPU↔GPU copy) |
| `MOSSAntiRingingCAS` (`cas_isotropic`, `0.70`) | `4096×4096` | **10.0 ms** / **36.2 ms** | 1.69 / 1.88 GiB | GPU kernel / full ComfyUI node (with CPU↔GPU copy) |

### `MOSS-Flux2-LatentSR-32ch-v1` Held-Out Crop Metrics

Evaluated on held-out `512×512` center crops against decoded HR latents, compared with raw-latent bilinear upsampling:

- **1-hop 2×**: `28.78 dB` PSNR (`+8.99 dB` over bilinear, `LPIPS 0.1517`) on 10 held-out anime crops; `26.06 dB` (`+7.11 dB`) across combined anime and DIV2K crops.
- **2-hop chained 4×**: `24.13 dB` PSNR (`+7.59 dB` over bilinear, `LPIPS 0.3297`) on 10 held-out anime crops; `22.29 dB` (`+6.15 dB`) combined.

## Node Parameters & Presets

- **`MOSSSRDiTAccelerate` presets**:
  - `turbo_delta` *(default)*: `window_size=32`, `global_blocks=(0, 20, 41)`, `max_sigma=0.45`, delta reuse blocks `[22, 36)`.
  - `turbo_delta18`: `window_size=32`, `global_blocks=(0, 20, 41)`, delta reuse blocks `[20, 38)`.
  - `turbo_delta_4k`: `window_size=32`, `global_blocks=()`, `max_sigma=0.45`, delta reuse blocks `[22, 36)` for native 4K refinement.
  - `window32` / `window64`: shifted-window attention only without delta reuse.
  - `off` / `custom`: disable acceleration or configure block ranges explicitly.
- **`MOSSLatentSRUpscale` `sharpness_hff`**:
  - Use `1.0` for 1K → 2K and `0.85` for Hop-2 2K → 4K after DiT refinement.
- **`MOSSAntiRingingCAS` `strength`**:
  - Use `0.35–0.50` (`default 0.40`) in `normal_directional` mode with `spectral_balance=True`.

## Known Limitations

- Super-resolution faithfully sharpens the 1K base generation and does not repair anatomical or prop errors introduced during 1K sampling.
- Very small distant faces in the 1K image (under `~40 px` tall) may sharpen into coarse features under generic 4K SR; follow wide shots with a dedicated face detailer when needed.
- On extremely dense high-frequency pearl, sequin, or fine filigree clusters, the default `0.26` 2K refinement sigma can look slightly crisp; lowering the starting sigma to `0.22–0.24` softens micro-contrast while keeping edges clean.
- In extreme high-contrast dense lace patterns, a faint 4–8 px micro-weave can appear at 1:1–2× zoom on 0-NFE or 2-hop latent-only 4K outputs; prefer `moss_sr_4k_pixel_seeded_frontier.api.json` or `moss_sr_4k_fast_frontier.api.json`.
- Setting Hop-2 `sharpness_hff` above `0.90` on an already-refined 2K latent can introduce mild dark/bright ringing along high-contrast rim lights.
- `MOSSFastExact4KVAEEncode` requires input dimensions divisible by 16 when packing into FLUX.2 128-channel latents (handled automatically by the ComfyUI node via `vae_encode_crop_pixels`).
- `MOSSSRDiTAccelerate` resets its residual delta cache when `sigma` increases or latent spatial shape changes; reusing the exact same patched model back-to-back at the same resolution starting from a lower sigma than the prior run's ending sigma can reuse stale cached deltas.

## Running Tests

```sh
./check
```

## License

Code and `MOSS-Flux2-LatentSR-32ch-v1.safetensors` are released under the [Apache License 2.0](LICENSE). Third-party upscaler `2xHFA2k_LUDVAE_SPAN.safetensors` is distributed separately by its author under CC-BY-4.0.
