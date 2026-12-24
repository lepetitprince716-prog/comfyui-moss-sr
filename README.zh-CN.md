# comfyui-moss-sr

[![HF LatentSR](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fcomfyui-moss-sr%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20LatentSR&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/comfyui-moss-sr) [![HF Base Turbo](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fmoss-turbo-z3%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20Base%20Turbo&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/moss-turbo-z3) [![HF SFT Turbo](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fmoss-sft-turbo-v1%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20SFT%20Turbo&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/moss-sft-turbo-v1) [![HF Accel Suite](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fcomfyui-moss-accel%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20Accel%20Suite&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/comfyui-moss-accel) [![MOSS HF Collection](https://img.shields.io/badge/HF%20Collection-MOSS%20Suite-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/collections/kefallrain/moss-and-fast-image-gen-suite-6b1e1b23429ea80612c70a82)

在 ComfyUI 里用 16 GB 显卡把 MOSS-Image 的图从 1K 放大到 4K。

[English](README.md) · [安装](#安装) · [工作流](#工作流) · [节点](#节点) · [速度](#速度和显存) · [Hugging Face 上的权重和图片](https://huggingface.co/kefallrain/comfyui-moss-sr)

| 你想要 | 工作流 | 放大耗时，RTX 5080 |
|---|---|---:|
| 默认选择（推荐） | `moss_sr_4k_pixel_seeded_frontier` | 3.5 s |
| 最快的 4K | `moss_sr_4k_fast_frontier` | 2.5 s |
| 照片 | `moss_sr_4k_photo_seedvr2_tile1536` | 11.1 s |
| 动漫和插画 | `moss_sr_4k_anime_seedvr2_tile1536` | 8.2 s |

每个工作流先用 MOSS-Image-Base Turbo v1 画一张 1K 图，表里只算从 1K 到 4K 的时间。在 MOSS-Image-Base 上训练的画风和角色 LoRA 可以直接用。

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-sr/resolve/main/assets/01-4k-pixel-seeded-1to1-showcase.png" alt="4K 图的原尺寸细节" width="100%">
</p>

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-sr/resolve/main/assets/02-4k-lora-preservation-1to1.png" alt="4096x4096 下的画风 LoRA" width="100%">
</p>

## 安装

1. 把本仓库克隆到 `custom_nodes`：
   ```sh
   git clone https://github.com/lepetitprince716-prog/comfyui-moss-sr.git ComfyUI/custom_nodes/comfyui-moss-sr
   ```
2. 下载工作流要用的文件。每个工作流都需要这三个：

   | 文件 | `ComfyUI/models` 下的文件夹 | 大小 | 许可 |
   |---|---|---:|---|
   | [moss_base_turbo_v1_int8_convrot.safetensors](https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/diffusion_models/moss_base_turbo_v1_int8_convrot.safetensors) | `diffusion_models` | 5.41 GB | Apache-2.0 |
   | [qwen3.5_9b_bf16.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) | `text_encoders` | 19.31 GB | Apache-2.0 |
   | [flux2-vae_small.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors) | `vae` | 0.25 GB | Apache-2.0 |

   16 GB 显卡可以改用更小的文本编码器 [qwen3.5_9b_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors)（9.75 GB），在 `CLIPLoader` 节点里选它。

   再按选好的工作流补上：

   | 文件 | `ComfyUI/models` 下的文件夹 | 大小 | 许可 | 用于 |
   |---|---|---:|---|---|
   | [2xHFA2k_LUDVAE_SPAN.safetensors](https://huggingface.co/Phips/2xHFA2k_LUDVAE_SPAN) | `upscale_models` | 4.5 MB | CC-BY-4.0 | 默认、默认加 LoRA、最快 |
   | [MOSS-Flux2-LatentSR-32ch-v1.safetensors](https://huggingface.co/kefallrain/comfyui-moss-sr) | `latent_upscale_models` | 44.6 MB | Apache-2.0 | 最快、2K、hybrid、原生 4K |
   | [seedvr2_3b_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/SeedVR2) | `diffusion_models` | 3.22 GB | Apache-2.0 | 照片、动漫 |
   | [seedvr2_ema_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/SeedVR2) | `vae` | 478 MB | Apache-2.0 | 照片、动漫 |
   | [4xNomos2_realplksr_dysample.pth](https://huggingface.co/Phips/4xNomos2_realplksr_dysample) | `upscale_models` | 28.3 MB | CC-BY-4.0 | 动漫 |

3. 重启 ComfyUI。

在 ComfyUI 0.42.1 和 0.46.0 上测试过。照片和动漫工作流需要 0.42.1 或更新的版本。

## 工作流

文件在 `workflows/` 里，是 ComfyUI 的 API 格式。

| 文件 | 做什么 |
|---|---|
| `moss_sr_4k_pixel_seeded_frontier.api.json` | 推荐。先放大到 2K，让模型重画细节，再放大到 4K。 |
| `moss_sr_4k_pixel_seeded_frontier_lora.api.json` | 同上，多一个画风或角色 LoRA。在 `LoraLoaderModelOnly` 里选你的 LoRA。 |
| `moss_sr_4k_fast_frontier.api.json` | 最快的 4K。重画之前放大的是 latent，不是图片。 |
| `moss_sr_4k_photo_seedvr2_tile1536.api.json` | 照片。用 SeedVR2 还原皮肤、头发和睫毛。 |
| `moss_sr_4k_anime_seedvr2_tile1536.api.json` | 动漫和插画。线条和平涂保持干净，不会加上照片颗粒。 |
| `moss_sr_2k_turbo.api.json` | 到 2K 为止。 |
| `moss_sr_4k_hybrid.api.json` | 在 2K 工作流之后，再放大一次 latent 到 4K。 |
| `moss_sr_4k_native_masterwork.api.json` | 在 2K 重画一次，在 4K 再重画一次。MOSS-Image 工作流里最慢的一个。 |

## 节点

- **`MOSSLatentSRUpscale`** 把 FLUX.2 latent 放大 2 倍或 4 倍。`sharpness_hff` 控制锐度：1K 到 2K 用 `1.0`，2K 到 4K 用 `0.85`。
- **`MOSSSRDiTAccelerate`** 让 2K 和 4K 的重画更快。接在 `MODEL` 线上，画 1K 图时不起作用。2K 用 `turbo_delta`，4K 用 `turbo_delta_4k`。
- **`MOSSFlowRK2Sampler`** 是给两步重画用的采样器，sigma 可以用 `0.26, 0.0867, 0.0`。
- **`MOSSFastExact4KVAEDecode`** 在 16 GB 显卡上解码 4K FLUX.2 latent，没有拼接缝。
- **`MOSSFastExact4KVAEEncode`** 编码 4K 图片，不会出现分块编码带来的拼接缝和发灰。
- **`MOSSAntiRingingCAS`** 锐化最后的 2K 或 4K 图，不产生白边。从 `0.40` 开始试。
- **`MOSSGuidedFreqLock`** 让放大后的图保持 1K 图的颜色和明暗。
- **`MOSSSeedVR2TiledUpscale`** 用 SeedVR2 按重叠的分块还原细节。先把图放大：照片用 4 倍 Lanczos，动漫用 `4xNomos2_realplksr_dysample`。
  - `prepass_2k_mix`：动漫或求快用 `0.0`，想让照片里的眼睛和睫毛更清楚用 `0.5`。
  - `tile_size`：默认 `1536`。`4096` 是整张图一次处理。

`MOSSSRDiTAccelerate` 还有几个预设：`turbo_delta18` 复用的块比 `turbo_delta` 多，`window32` 和 `window64` 不复用，`custom` 用你自己填的块范围，`off` 是关闭。

## 速度和显存

RTX 5080 16 GB，ComfyUI 0.46.0，第二次及之后的运行。时间不含画 1K 图、文本编码和存盘。

| 工作流 | 输出 | 放大耗时 |
|---|---|---:|
| `moss_sr_2k_turbo` | `2048×2048` | 1.73 s |
| `moss_sr_4k_fast_frontier` | `4096×4096` | 2.45 s |
| `moss_sr_4k_pixel_seeded_frontier` | `4096×4096` | 3.43–3.52 s |
| `moss_sr_4k_hybrid` | `4096×4096` | 5.73–5.76 s |
| `moss_sr_4k_anime_seedvr2_tile1536` | `4096×4096` | 8.18 s |
| `moss_sr_4k_photo_seedvr2_tile1536` | `4096×4096` | 11.09 s |
| `moss_sr_4k_native_masterwork`，只算 4K 部分 | `4096×4096` | 10.8–11.5 s |

`moss_sr_4k_native_masterwork` 的 2K 部分另外要约 1.9 s。`moss_sr_4k_hybrid` 最多用 12.49 GiB 显存，SeedVR2 节点最多用 6.68 GiB。

### 从提示词到存好的 4K 图

用 `moss_sr_4k_pixel_seeded_frontier` 在 RTX 5080 上画了 30 张，其中 8 张带画风 LoRA：

| | 结果 |
|---|---|
| 每张耗时 | 中位 8.29 s（8.11–9.28 s），第一张 26.34 s |
| 显存 | 11.6 GiB |
| 和 1K 图的差别（PSNR） | 平均 30.98 dB |
| 偏色（0–255） | 平均 0.027，最大 0.130 |

这次测试用的是 4.9 GB 的 W4A8 文本编码器。仓库里的工作流加载 `qwen3.5_9b_bf16.safetensors`，所以你的耗时会不同。

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-sr/resolve/main/assets/03-4k-gallery-grid.jpg" alt="用推荐工作流画的十二张 4096x4096 图" width="100%">
</p>

### RTX 4060 Ti 16 GB

ComfyUI 0.42.1，启动参数 `--fast fp16_accumulation --use-sage-attention`。总耗时包含画 1K 图和存盘，提示词已经编码好。

| 工作流 | 放大耗时 | 总耗时 |
|---|---:|---:|
| `moss_sr_4k_fast_frontier` | 10.41 s | 16.46 s |
| `moss_sr_4k_pixel_seeded_frontier` | 13.66 s | 19.68 s |
| `moss_sr_4k_anime_seedvr2_tile1536` | 22.72 s | 28.46 s |
| `moss_sr_4k_photo_seedvr2_tile1536` | 24.80 s | 30.93 s |

### 4K VAE 解码

`MOSSFastExact4KVAEDecode`，`4096×4096`，RTX 5080：

| 模式 | VAE | 耗时 | 峰值显存 | 说明 |
|---|---|---:|---:|---|
| `fast_native_fp16` | `flux2-vae_small` | 6.70 s | 9.91 GiB | 默认，16 GB 显卡放得下 |
| `fast_native_fp16` | `flux2-vae` | 9.76–9.97 s | 13.16–13.27 GiB | 完整大小的 VAE |
| `fast_native_bf16` | `flux2-vae` | 9.94 s | 13.16 GiB | 速度相同，数值范围更大 |
| `fp16conv_fp32gn_l3` | `flux2-vae_small` | 13.16 s | 7.23 GiB | 显存最少 |
| `exact_fp32_l3` | `flux2-vae_small` | 15.59–18.14 s | 12.11–12.87 GiB | 全精度 |

### 4K VAE 编码

在 RTX 5080 上把一张 `4096×4096` 动漫图编码再解码。PSNR 越高，越接近原图。

| 编码器 | 耗时 | 峰值显存 | PSNR |
|---|---:|---:|---:|
| `MOSSFastExact4KVAEEncode`，`fast_native_fp16`（默认） | 7.66 s | 5.99 GiB | 41.86 dB |
| `MOSSFastExact4KVAEEncode`，`fast_native_bf16` | 7.78 s | 5.99 GiB | 41.88 dB |
| `MOSSFastExact4KVAEEncode`，`fp16conv_fp32gn_l3` | 15.52 s | 11.06 GiB | 41.88 dB |
| `MOSSFastExact4KVAEEncode`，`exact_fp32_l3` | 15.64 s | 11.56 GiB | 41.87 dB |
| ComfyUI `VAEEncodeTiled`，分块 512 | 3.87 s | 0.46 GiB | 25.43 dB |
| ComfyUI `VAEEncodeTiled`，分块 1024 | 3.66 s | 0.84 GiB | 28.75 dB |

### latent 放大模型

`MOSS-Flux2-LatentSR-32ch-v1` 在十张没参与训练的动漫裁切图上：放大 2 倍 28.78 dB PSNR，比 bilinear 高 8.99 dB；放大 4 倍 24.13 dB，高 7.59 dB。

## 已知局限

- 1K 图里画错的地方，比如手，到 4K 还是错的。
- 1K 图里高度不到约 40 px 的脸，放大后可能粗糙。放大之后再用修脸节点处理。
- 密集的珍珠、亮片或细花纹可能太锐。把 `ManualSigmas` 里第一次重画的起始 sigma 降到 `0.22–0.24`。
- 只放大 latent 4 倍、不重画，密集的蕾丝上可能出现淡淡的织纹。这类图请用推荐的或最快的工作流。
- 第二次放大 latent 时，`sharpness_hff` 高于 `0.90` 可能在强轮廓光边缘产生暗边或亮边。

## 测试

```sh
MOSS_SR_PYTHON=/path/to/python ./check
```

这个 Python 需要 `torch`、`safetensors` 和 `numpy`。

## 许可

代码和 `MOSS-Flux2-LatentSR-32ch-v1.safetensors` 使用 [Apache License 2.0](LICENSE)。其他模型由各自作者发布：`SeedVR2` 权重（`Comfy-Org/SeedVR2`）使用 Apache-2.0，`2xHFA2k_LUDVAE_SPAN` 和 `4xNomos2_realplksr_dysample` 使用 CC-BY-4.0。
