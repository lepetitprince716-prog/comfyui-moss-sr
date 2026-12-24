# comfyui-moss-sr

[![HF LatentSR](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fcomfyui-moss-sr%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20LatentSR&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/comfyui-moss-sr) [![HF Base Turbo](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fmoss-turbo-z3%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20Base%20Turbo&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/moss-turbo-z3) [![HF SFT Turbo](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fmoss-sft-turbo-v1%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20SFT%20Turbo&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/moss-sft-turbo-v1) [![HF Accel Suite](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fcomfyui-moss-accel%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20Accel%20Suite&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/comfyui-moss-accel) [![MOSS HF Collection](https://img.shields.io/badge/HF%20Collection-MOSS%20Suite-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/collections/kefallrain/moss-and-fast-image-gen-suite-6b1e1b23429ea80612c70a82)

Upscale MOSS-Image pictures from 1K to 4K in ComfyUI on a 16 GB GPU.

[简体中文](README.zh-CN.md) · [Install](#installation) · [Workflows](#workflows) · [Nodes](#nodes) · [Speed](#speed-and-memory) · [Weights and pictures on Hugging Face](https://huggingface.co/kefallrain/comfyui-moss-sr)

| You want | Workflow | Upscale time, RTX 5080 |
|---|---|---:|
| A good default (recommended) | `moss_sr_4k_pixel_seeded_frontier` | 3.5 s |
| The fastest 4K | `moss_sr_4k_fast_frontier` | 2.5 s |
| Photos | `moss_sr_4k_photo_seedvr2_tile1536` | 11.1 s |
| Anime and illustration | `moss_sr_4k_anime_seedvr2_tile1536` | 8.2 s |

Each workflow first draws a 1K picture with MOSS-Image-Base Turbo v1. The times cover only the step from 1K to 4K. Style and character LoRAs trained on MOSS-Image-Base work without changes.

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-sr/resolve/main/assets/01-4k-pixel-seeded-1to1-showcase.png" alt="Details of a 4K picture at full size" width="100%">
</p>

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-sr/resolve/main/assets/02-4k-lora-preservation-1to1.png" alt="Style LoRAs at 4096x4096" width="100%">
</p>

## Installation

1. Clone this repository into `custom_nodes`:
   ```sh
   git clone https://github.com/lepetitprince716-prog/comfyui-moss-sr.git ComfyUI/custom_nodes/comfyui-moss-sr
   ```
2. Download the files for your workflow. Every workflow needs these three:

   | File | Folder in `ComfyUI/models` | Size | License |
   |---|---|---:|---|
   | [moss_base_turbo_v1_int8_convrot.safetensors](https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/diffusion_models/moss_base_turbo_v1_int8_convrot.safetensors) | `diffusion_models` | 5.41 GB | Apache-2.0 |
   | [qwen3.5_9b_bf16.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) | `text_encoders` | 19.31 GB | Apache-2.0 |
   | [flux2-vae_small.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors) | `vae` | 0.25 GB | Apache-2.0 |

   On a 16 GB GPU you can use the smaller [qwen3.5_9b_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors) (9.75 GB) as the text encoder. Select it in the `CLIPLoader` node.

   Then add the files of the workflow you picked:

   | File | Folder in `ComfyUI/models` | Size | License | For |
   |---|---|---:|---|---|
   | [2xHFA2k_LUDVAE_SPAN.safetensors](https://huggingface.co/Phips/2xHFA2k_LUDVAE_SPAN) | `upscale_models` | 4.5 MB | CC-BY-4.0 | default, default with LoRA, fastest |
   | [MOSS-Flux2-LatentSR-32ch-v1.safetensors](https://huggingface.co/kefallrain/comfyui-moss-sr) | `latent_upscale_models` | 44.6 MB | Apache-2.0 | fastest, 2K, hybrid, native 4K |
   | [seedvr2_3b_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/SeedVR2) | `diffusion_models` | 3.22 GB | Apache-2.0 | photos, anime |
   | [seedvr2_ema_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/SeedVR2) | `vae` | 478 MB | Apache-2.0 | photos, anime |
   | [4xNomos2_realplksr_dysample.pth](https://huggingface.co/Phips/4xNomos2_realplksr_dysample) | `upscale_models` | 28.3 MB | CC-BY-4.0 | anime |

3. Restart ComfyUI.

Tested with ComfyUI 0.42.1 and 0.46.0. The photo and anime workflows need 0.42.1 or newer.

## Workflows

The files are in `workflows/`, in ComfyUI's API format.

| File | What it does |
|---|---|
| `moss_sr_4k_pixel_seeded_frontier.api.json` | Recommended. Enlarges to 2K, lets the model redraw fine detail, then enlarges to 4K. |
| `moss_sr_4k_pixel_seeded_frontier_lora.api.json` | The same with a style or character LoRA. Select your LoRA in `LoraLoaderModelOnly`. |
| `moss_sr_4k_fast_frontier.api.json` | The fastest 4K. Enlarges the latent instead of the picture before the redraw. |
| `moss_sr_4k_photo_seedvr2_tile1536.api.json` | Photos. Restores skin, hair and eyelashes with SeedVR2. |
| `moss_sr_4k_anime_seedvr2_tile1536.api.json` | Anime and illustration. Keeps lines and flat colours clean, without photo grain. |
| `moss_sr_2k_turbo.api.json` | Stops at 2K. |
| `moss_sr_4k_hybrid.api.json` | The 2K workflow, then a second latent upscale to 4K. |
| `moss_sr_4k_native_masterwork.api.json` | Redraws once at 2K and again at 4K. The slowest of the MOSS-Image workflows. |

## Nodes

- **`MOSSLatentSRUpscale`** enlarges a FLUX.2 latent 2× or 4×. `sharpness_hff` sets the sharpness: use `1.0` from 1K to 2K and `0.85` from 2K to 4K.
- **`MOSSSRDiTAccelerate`** makes the redraw at 2K and 4K faster. Put it on the `MODEL` line. It does nothing while the 1K picture is drawn. Use `turbo_delta` at 2K and `turbo_delta_4k` at 4K.
- **`MOSSFlowRK2Sampler`** is a sampler for two-step redraws. Use it with sigmas such as `0.26, 0.0867, 0.0`.
- **`MOSSFastExact4KVAEDecode`** decodes a 4K FLUX.2 latent on a 16 GB GPU without tile seams.
- **`MOSSFastExact4KVAEEncode`** encodes a 4K picture without the seams and flat contrast that tiled encoding causes.
- **`MOSSAntiRingingCAS`** sharpens the final 2K or 4K picture without halos. Start at `0.40`.
- **`MOSSGuidedFreqLock`** gives the upscaled picture the colours and light of the 1K picture.
- **`MOSSSeedVR2TiledUpscale`** restores detail with SeedVR2 in overlapping tiles. Enlarge the picture first: 4× Lanczos for photos, `4xNomos2_realplksr_dysample` for anime.
  - `prepass_2k_mix`: `0.0` for anime or speed, `0.5` for sharper eyes and lashes in photos.
  - `tile_size`: `1536` by default. `4096` runs the picture in one piece.

`MOSSSRDiTAccelerate` has more presets: `turbo_delta18` reuses more blocks than `turbo_delta`, `window32` and `window64` reuse none, `custom` takes your own block ranges, and `off` turns it off.

## Speed and memory

RTX 5080 16 GB, ComfyUI 0.46.0, second and later runs. The times leave out the 1K picture, text encoding and saving.

| Workflow | Output | Upscale time |
|---|---|---:|
| `moss_sr_2k_turbo` | `2048×2048` | 1.73 s |
| `moss_sr_4k_fast_frontier` | `4096×4096` | 2.45 s |
| `moss_sr_4k_pixel_seeded_frontier` | `4096×4096` | 3.43–3.52 s |
| `moss_sr_4k_hybrid` | `4096×4096` | 5.73–5.76 s |
| `moss_sr_4k_anime_seedvr2_tile1536` | `4096×4096` | 8.18 s |
| `moss_sr_4k_photo_seedvr2_tile1536` | `4096×4096` | 11.09 s |
| `moss_sr_4k_native_masterwork`, 4K part only | `4096×4096` | 10.8–11.5 s |

`moss_sr_4k_native_masterwork` needs about 1.9 s more for its 2K part. `moss_sr_4k_hybrid` uses up to 12.49 GiB of VRAM, the SeedVR2 node 6.68 GiB.

### From prompt to saved 4K picture

30 pictures with `moss_sr_4k_pixel_seeded_frontier` on the RTX 5080, eight of them with style LoRAs:

| | Result |
|---|---|
| Time per picture | 8.29 s median (8.11–9.28 s), first picture 26.34 s |
| VRAM | 11.6 GiB |
| Difference from the 1K picture (PSNR) | 30.98 dB on average |
| Colour shift (0–255) | 0.027 on average, 0.130 at most |

This test used a 4.9 GB W4A8 text encoder. The workflow in this repository loads `qwen3.5_9b_bf16.safetensors`, so your time will differ.

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-sr/resolve/main/assets/03-4k-gallery-grid.jpg" alt="Twelve 4096x4096 pictures made with the recommended workflow" width="100%">
</p>

### RTX 4060 Ti 16 GB

ComfyUI 0.42.1 with `--fast fp16_accumulation --use-sage-attention`. The total includes the 1K picture and saving, with the prompt already encoded.

| Workflow | Upscale time | Total |
|---|---:|---:|
| `moss_sr_4k_fast_frontier` | 10.41 s | 16.46 s |
| `moss_sr_4k_pixel_seeded_frontier` | 13.66 s | 19.68 s |
| `moss_sr_4k_anime_seedvr2_tile1536` | 22.72 s | 28.46 s |
| `moss_sr_4k_photo_seedvr2_tile1536` | 24.80 s | 30.93 s |

### 4K VAE decode

`MOSSFastExact4KVAEDecode` at `4096×4096` on the RTX 5080:

| Mode | VAE | Time | Peak VRAM | Use |
|---|---|---:|---:|---|
| `fast_native_fp16` | `flux2-vae_small` | 6.70 s | 9.91 GiB | Default. Fits a 16 GB GPU. |
| `fast_native_fp16` | `flux2-vae` | 9.76–9.97 s | 13.16–13.27 GiB | The full-size VAE |
| `fast_native_bf16` | `flux2-vae` | 9.94 s | 13.16 GiB | Same speed, wider number range |
| `fp16conv_fp32gn_l3` | `flux2-vae_small` | 13.16 s | 7.23 GiB | Least VRAM |
| `exact_fp32_l3` | `flux2-vae_small` | 15.59–18.14 s | 12.11–12.87 GiB | Full precision |

### 4K VAE encode

A `4096×4096` anime picture was encoded and decoded again on the RTX 5080. Higher PSNR means closer to the original.

| Encoder | Time | Peak VRAM | PSNR |
|---|---:|---:|---:|
| `MOSSFastExact4KVAEEncode`, `fast_native_fp16` (default) | 7.66 s | 5.99 GiB | 41.86 dB |
| `MOSSFastExact4KVAEEncode`, `fast_native_bf16` | 7.78 s | 5.99 GiB | 41.88 dB |
| `MOSSFastExact4KVAEEncode`, `fp16conv_fp32gn_l3` | 15.52 s | 11.06 GiB | 41.88 dB |
| `MOSSFastExact4KVAEEncode`, `exact_fp32_l3` | 15.64 s | 11.56 GiB | 41.87 dB |
| ComfyUI `VAEEncodeTiled`, tile 512 | 3.87 s | 0.46 GiB | 25.43 dB |
| ComfyUI `VAEEncodeTiled`, tile 1024 | 3.66 s | 0.84 GiB | 28.75 dB |

### Latent upscaler

`MOSS-Flux2-LatentSR-32ch-v1` on ten anime crops that were not in its training data: 28.78 dB PSNR at 2×, 8.99 dB better than bilinear, and 24.13 dB at 4×, 7.59 dB better.

## Known limits

- Mistakes in the 1K picture, such as a wrong hand, stay in the 4K picture.
- Faces under about 40 px tall in the 1K picture can turn out coarse. Use a face detailer after the upscale.
- Dense pearls, sequins or filigree can look too crisp. Lower the first refinement sigma in `ManualSigmas` to `0.22–0.24`.
- A 4× latent upscale without a redraw can show a faint weave in dense lace. Use the recommended or the fastest workflow for such pictures.
- `sharpness_hff` above `0.90` on the second latent upscale can add dark or bright edges along strong rim light.

## Tests

```sh
MOSS_SR_PYTHON=/path/to/python ./check
```

The Python needs `torch`, `safetensors` and `numpy`.

## License

The code and `MOSS-Flux2-LatentSR-32ch-v1.safetensors` are released under the [Apache License 2.0](LICENSE). The other models come from their own authors: `SeedVR2` weights (`Comfy-Org/SeedVR2`) under Apache-2.0, `2xHFA2k_LUDVAE_SPAN` and `4xNomos2_realplksr_dysample` under CC-BY-4.0.
