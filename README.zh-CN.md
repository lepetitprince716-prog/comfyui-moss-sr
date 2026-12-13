# comfyui-moss-sr

面向 **MOSS-Image-Base Turbo v1**（及兼容 FLUX.2 32 通道隐空间的底座）的 ComfyUI 高速 **1K → 2K / 1K → 4K** 超分自定义节点与参考工作流，无需重训即可完整保留第三方 `MOSS-Image-Base` 画风与角色 LoRA。

[English](README.md) · [安装与模型下载](#安装与模型下载) · [内置工作流](#内置-api-工作流) · [性能实测](#实测基准nvidia-rtx-5080-16-gbcomfyui-v0460) · [Hugging Face 权重与示例图](https://huggingface.co/kefallrain/comfyui-moss-sr)

- **双域 4K SeedVR2 精修流程**（`moss_sr_4k_photo_seedvr2_tile1536.api.json` 与 `moss_sr_4k_anime_seedvr2_tile1536.api.json`）：基于 ComfyUI 原生 `SeedVR2-3B` 1 步复原模型，采用 C¹ 余弦羽化 `1536 px` 重叠分块（`256 px` 重叠、LAB 色彩锁定）与可选半分辨率预混（`prepass_2k_mix`），兼顾**真人写实摄影**（`4× Lanczos` + `prepass_2k_mix=0.5`：RTX 5080 16 GB 热态节点 **`11.09 s`**；RTX 4060 Ti 16 GB 纯超分 `24.80 s` / 端到端 `30.93 s`）与**动漫插画**（`4xNomos2_realplksr_dysample` + `prepass_2k_mix=0.0`：RTX 5080 16 GB 纯超分 **`8.18 s`**；RTX 4060 Ti 16 GB 纯超分 `22.72 s` / 端到端 `28.46 s`），峰值显存分配仅 **`6.67–6.68 GiB`**（预留 `8.55 GiB`）。单遍直出 4K（`tile_size=4096`）与 1-pass `Tile1536` 在 RTX 5080 16 GB 下热态仅 **`6.52 s`** 与 **`7.11 s`**。
- **高速旗舰画质 4K 流程**（`moss_sr_4k_pixel_seeded_frontier.api.json`）：仅需单只 `4.5 MB` 的 `2xHFA2k_LUDVAE_SPAN` 像素放大器，配合全图精确 GroupNorm 2K 编码、2-NFE RK2 生成式 DiT 精修与 4K 后置引导锁色，RTX 5080 16 GB 热态纯超分仅 **`3.43–3.52 s`**（含 1K 8 步生成与无损 PNG 存盘端到端中位 **`8.29 s`**）。
- **极速 4K 流程**（`moss_sr_4k_fast_frontier.api.json`）：配合 `44.6 MB` 的 32 通道隐空间放大器 `MOSS-Flux2-LatentSR-32ch-v1.safetensors`，热态纯超分仅 **`2.45 s`**。
- **16 GB 单卡零拼缝 4K FLUX.2 VAE 编解码**：根治 ComfyUI 默认分块编码（`VAEEncodeTiled`）导致的 `13.1–16.4 dB` 4K 往返 PSNR 暴跌与对比度发灰塌陷（`5.99 GiB` 峰值显存下保持 **`41.86–41.88 dB`** 往返精度）。

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-sr/resolve/main/assets/01-4k-pixel-seeded-1to1-showcase.png" alt="旗舰 4K 像素种子超分 1:1 显微细节对比" width="100%">
</p>

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-sr/resolve/main/assets/02-4k-lora-preservation-1to1.png" alt="第三方 MOSS-Image-Base 画师 LoRA 4K 笔触保真 1:1 对比" width="100%">
</p>

## 节点总览

`comfyui-moss-sr` 提供八个面向 12–16 GB 消费级显卡设计的模块化 ComfyUI V3 节点：

1. **相位对齐 32 通道隐空间超分（`MOSSLatentSRUpscale`）**
   在 FP32 下将 FLUX.2 的 `128ch`（`16×`）BatchNorm 隐空间还原回真实的 `32ch`（`8×`）空间网格，通过 2× 残差 ConvNeXt 上采样器（`MOSS-Flux2-LatentSR-32ch-v1.safetensors`，11.15M 参数，支持 `sharpness_hff` ∈ `[0.0, 1.5]` 锐度调制）放大后按精确 VAE BatchNorm 统计重新打包。支持单跳 2×、双跳 4× 及零权重 `none (bicubic_32ch)` 回退。
2. **低噪声偏移窗口与中层增量复用 DiT 加速（`MOSSSRDiTAccelerate`）**
   在低 `sigma <= 0.45` 的 2K/4K 精修阶段，以交替不相交 2D 偏移窗口自注意力配合全局锚点块与中层残差增量复用，内置 `turbo_delta`（2K）和 `turbo_delta_4k`（原生 4K）预设。每次前向自动读取 `(H, W)` 兼容任意长宽比，高噪声 1K 阶段自动旁路，且完整兼容 `MOSS-Image-Base` LoRA。
3. **二阶 2-NFE 流匹配采样器（`MOSSFlowRK2Sampler`）**
   针对 2 步零终点低噪声精修表（如 Ralston `[0.26, 0.0867, 0.0]`）提供严格 `O(h^3)` 二阶 Runge-Kutta 积分，避免在零终点时间表上静默退化为一阶欧拉步进；支持可选的终点 32 通道 2×2 零空间一致性投影。
4. **零拼缝全图精确 GN 4K VAE 解码（`MOSSFastExact4KVAEDecode`）**
   在 16 GB 显卡上无拼缝、无 OOM 解码 `4096×4096` FLUX.2 隐变量。所有模式（`fast_native_fp16`、`fast_native_bf16`、`fp16conv_fp32gn_l3`、`exact_fp32_l3`）均采用 L2→L3 条带融合精确 Welford GroupNorm，避免物化 12 GiB 的 4K 192 通道中间张量，防止 16 GB Windows 显卡溢出至 WDDM 共享内存。
5. **零拼缝全图精确 GN 4K VAE 编码（`MOSSFastExact4KVAEEncode`）**
   以条带方式保留整图精确 Welford GroupNorm 统计将 2K/4K 图像编码进 FLUX.2 隐空间（FP16/BF16 峰值仅 `5.99 GiB`），彻底消除分块编码引起的 `13.1–16.4 dB` 往返失真与对比度塌陷。`exact_fp32_l3` 在单测输入上与整图 FP32 最大误差 `<1e-5`，`fast_native_fp16/bf16` 以一半时间与显存保持同样的 `41.86–41.88 dB` 往返精度。
6. **各向异性定向防振铃锐化（`MOSSAntiRingingCAS`）**
   默认 `normal_directional` 模式基于亮度结构张量做边缘定向锐化，严格钳制在 `3×3` 邻域与 `[0, 1]` 色域内，并做 `(y mod 4, x mod 4)` 零和频谱平衡，避免白边振铃与周期 4 网格噪点；同时提供 `cas_isotropic`（AMD CAS）。
7. **引导频域锁色（`MOSSGuidedFreqLock`）**
   `O(HW)` 线性复杂度保边引导滤波，将最终 2K/4K 成图的低频色彩与明暗精准锚定回 1K 原图，同时完整保留 2K/4K 高频微细节，根除多次放大导致的暗偏与色漂。
8. **余弦羽化分块 SeedVR2 4K 复原节点（`MOSSSeedVR2TiledUpscale`）**
   调用 ComfyUI 原生 1 步 `SeedVR2` 复原管线，以 C¹ 余弦单位分解权重在 CPU 累加器上无缝拼接重叠分块（默认 `tile_size=1536`、`overlap=256`、`color_correction="lab"`，`4096×4096` 峰值显存分配仅 `6.67 GiB`）。提供可选滑条 `prepass_2k_mix`（默认 `0.0` 走极速单遍；设为 `0.5` 先做一次半分辨率预复原并与未磨皮半分辨率原图对半混合后再进 4K 分块，既显著拉锐 1:1 睫毛/虹膜又避免两阶段过度磨皮）。支持任意与奇数尺寸、无损保留 RGBA 透明通道、多图 batch 逐帧推理防误触发视频模式；任意单次尺寸 `> 1536 px`（覆盖 `2048 px` 预复原与 `tile_size=4096` 单遍直出 4K）自动切换分块 VAE 编解码避免 OOM 回退。真人写实搭配 `4× Lanczos`，动漫插画搭配 `4xNomos2_realplksr_dysample`。

## 安装与模型下载

1. 将本仓库克隆到 ComfyUI 的 `custom_nodes/` 目录：
   ```sh
   git clone https://github.com/lepetitprince716-prog/comfyui-moss-sr.git ComfyUI/custom_nodes/comfyui-moss-sr
   ```
2. 按需下载以下权重：

| 模型文件 | 放置目录 | 大小 | 许可 | 来源与用途 |
|---|---|---:|---|---|
| `moss_base_turbo_v1_int8_convrot.safetensors`（或 BF16 / LoRA） | `ComfyUI/models/diffusion_models/` | 5.4 GB | Apache-2.0 | [MOSS-Image-Base Turbo v1（Hugging Face）](https://huggingface.co/kefallrain?search_models=moss-turbo) — 1K 与 2K 精修底座 |
| `seedvr2_3b_int8_convrot.safetensors` | `ComfyUI/models/diffusion_models/` | 3.22 GB | Apache-2.0 | [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2) — 可选；`MOSSSeedVR2TiledUpscale` 双域 4K 工作流必需 |
| `seedvr2_ema_vae_fp16.safetensors` | `ComfyUI/models/vae/` | 478 MB | Apache-2.0 | [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2) — 可选；与 `seedvr2_3b_int8_convrot` 配套的 SeedVR2 EMA VAE |
| `4xNomos2_realplksr_dysample.pth` | `ComfyUI/models/upscale_models/` | 28.3 MB | CC-BY-4.0 | [Phips/4xNomos2_realplksr_dysample](https://huggingface.co/Phips/4xNomos2_realplksr_dysample) — 可选；`moss_sr_4k_anime_seedvr2_tile1536` 动漫干净线条 4× 预放大 |
| `2xHFA2k_LUDVAE_SPAN.safetensors` | `ComfyUI/models/upscale_models/` | 4.5 MB | CC-BY-4.0 | [Phips/2xHFA2k_LUDVAE_SPAN](https://huggingface.co/Phips/2xHFA2k_LUDVAE_SPAN) — `pixel_seeded_frontier` 与 `fast_frontier` 必需 |
| `MOSS-Flux2-LatentSR-32ch-v1.safetensors` | `ComfyUI/models/latent_upscale_models/` | 44.6 MB | Apache-2.0 | [kefallrain/comfyui-moss-sr](https://huggingface.co/kefallrain/comfyui-moss-sr) — 可选；`fast_frontier`、`2k_turbo` 与 `4k_hybrid` 必需 |
| `flux2-vae_small.safetensors`（或 `flux2-vae.safetensors`） | `ComfyUI/models/vae/` | 168 MB | Apache-2.0 | 标准 FLUX.2 32 通道 VAE |
| `qwen3.5_9b_bf16.safetensors`（或轻量 W4A8/W8A16） | `ComfyUI/models/text_encoders/` | 18 GB / 4.9 GB | Apache-2.0 | 参考工作流默认使用原生 `CLIPLoader`；16 GB 显卡建议配合 [comfyui-moss-accel](https://github.com/lepetitprince716-prog/comfyui-moss-accel) 的 Slim 文本编码器加载节点以省显存提速 |

3. 重启 ComfyUI，八个节点分别出现在 `latent/upscale`、`advanced/model`、`sampling/custom_sampling/samplers`、`latent`、`image/upscaling` 与 `image/postprocessing` 分类下。

## 内置 API 工作流

- **`workflows/moss_sr_4k_photo_seedvr2_tile1536.api.json`** *（4K 真人写实 — 双域 SeedVR2）*：1K 生成 → `4× Lanczos`（`ImageScaleBy`, `scale_by=4.0`）→ `MOSSSeedVR2TiledUpscale`（`seedvr2_3b_int8_convrot` + `seedvr2_ema_vae_fp16`，`tile_size=1536`、`overlap=256`、`color_correction="lab"`、`prepass_2k_mix=0.5`）。在零拼缝、严守人脸身份的前提下还原 1:1 4K 睫毛、皮肤毛孔与自然景深，避免纯两阶段磨皮感。
- **`workflows/moss_sr_4k_anime_seedvr2_tile1536.api.json`** *（4K 动漫插画 — 双域 SeedVR2）*：1K 生成 → `4xNomos2_realplksr_dysample`（`ImageUpscaleWithModel`）→ `MOSSSeedVR2TiledUpscale`（`tile_size=1536`、`overlap=256`、`color_correction="lab"`、`prepass_2k_mix=0.0`）。保持干净线条、纯净赛璐珞肤色与厚涂笔触，不引入写实噪点。
- **`workflows/moss_sr_4k_pixel_seeded_frontier.api.json`** *（高速 4K 画质旗舰）*：1K Turbo 生成 → `2xHFA2k_LUDVAE_SPAN`（2K 像素骨架）→ `MOSSFastExact4KVAEEncode`（全图 GN 2K FP16 编码）→ 2K 生成式 DiT 精修（`MOSSSRDiTAccelerate (turbo_delta)` + `MOSSFlowRK2Sampler`，Ralston `[0.26, 0.0867, 0.0]`）→ `VAEDecode` → `2xHFA2k_LUDVAE_SPAN`（2K→4K）→ 后置 4K `MOSSGuidedFreqLock (radius=32)`。仅需单只 `4.5 MB` SPAN 权重。
- **`workflows/moss_sr_4k_pixel_seeded_frontier_lora.api.json`** *（旗舰 4K + 第三方 LoRA）*：与上述旗舰图一致，并在 `ModelSamplingAuraFlow` 前串联 `LoraLoaderModelOnly`，让 1K 生成与 2K DiT 精修共享同一个 `MOSS-Image-Base` 画风/角色 LoRA。
- `workflows/moss_sr_4k_fast_frontier.api.json` *（极速 4K）*：1K → `MOSSLatentSRUpscale (2×)` → 2K 生成式 DiT 精修（`MOSSFlowRK2Sampler`）→ `VAEDecode` → 2× SPAN → 后置 4K `MOSSGuidedFreqLock`。
- `workflows/moss_sr_2k_turbo.api.json`：1K 8 步生成 → `MOSSLatentSRUpscale (2×, hff=1.0)` → `MOSSSRDiTAccelerate (turbo_delta)` 2-NFE → `VAEDecode` → `MOSSGuidedFreqLock`。
- `workflows/moss_sr_4k_hybrid.api.json`：在 2K Turbo 基础上接第二跳 `MOSSLatentSRUpscale (2×, sharpness_hff=0.85)` → `MOSSFastExact4KVAEDecode (fast_native_fp16)` → `MOSSGuidedFreqLock`。
- `workflows/moss_sr_4k_native_masterwork.api.json`：完整原生 4K 生成式 DiT 精修（`turbo_delta_4k` + `MOSSFlowRK2Sampler` `[0.24, 0.08, 0.0]`）→ `MOSSFastExact4KVAEDecode` → `MOSSAntiRingingCAS` → `MOSSGuidedFreqLock`。

## 实测基准（NVIDIA RTX 5080 16 GB，ComfyUI v0.46.0）

### 超分阶段独立耗时（热态）

基于 `moss_base_turbo_v1_int8_convrot.safetensors` + `flux2-vae_small.safetensors`，从既有 1K latent/RGB 与预编码条件出发（不含 1K 基图生成、文本编码与写盘）：

| 路线 | 输出分辨率 | DiT 耗时 | 超分阶段总耗时 | 说明 |
|---|---|---:|---:|---|
| 2K 0-NFE（`LatentSR -> VAE -> FreqLock`） | `2048×2048` | — | **0.47 s** | `12.6 ms` 隐空间放大；极速预览 |
| **2K Turbo 旗舰（`turbo_delta` 2-NFE）** | `2048×2048` | **1.28 s** | **1.73 s** | 较未加速 2-NFE（`2.40 s`）快 `-28%`；快于 2× RCAN（`1.87 s`） |
| 2K 仅偏移窗口（`window32` 2-NFE） | `2048×2048` | 1.51 s | 1.97 s | 不启用增量复用 |
| **4K 像素种子旗舰（`2xSPAN -> Exact-GN 2K -> RK2 -> 2xSPAN -> 4K FreqLock`）** | `4096×4096` | **1.28–1.36 s** | **3.43–3.52 s** | 推荐画质旗舰（仅需单只 `4.5 MB` 模型，`slope 0.984–0.996`） |
| **4K 极速前沿（`LatentSR-v1 -> RK2 -> 2xSPAN -> 4K FreqLock`）** | `4096×4096` | **1.30 s** | **2.45 s** | 最快 4K 路线（`15 ms` LatentSR + `1.30 s` DiT + `432 ms` VAE + `640 ms` SPAN + `55 ms` FreqLock） |
| 4K 0-NFE（双跳 `LatentSR -> fast_native_fp16 -> FreqLock`） | `4096×4096` | — | **4.47 s** | 两跳隐空间上采样合计 `69–77 ms` |
| **4K 混合旗舰（`turbo_delta` + 第二跳 `hff=0.85`）** | `4096×4096` | **1.28 s** | **5.73–5.76 s** | 较 4× RCAN（`9.61–9.94 s`）快 `1.7×`，峰值显存 `12.49 GiB`，零拼缝 |
| **4K 原生 DiT 阶段（`turbo_delta_4k` 2-NFE + `fast_native_fp16`）** | `4096×4096` | **5.06–5.73 s** | **10.8–11.5 s** | 仅 4K DiT + 4K VAE 阶段；双阶段完整流程另加 `~1.9 s` 2K 阶段 |
| 2:3 竖图（`640×960 -> 1280×1920 -> 2560×3840`） | `1280×1920` / `2560×3840` | **0.76 s** | 1.83 s（4× VAE+锁色） | 非方形自动分辨率检测，零拼缝 |

### 端到端 30 场景 4K 生产实测（`moss_sr_4k_pixel_seeded_frontier`）

在 RTX 5080 16 GB、ComfyUI v0.46.0 下连续完成 30 张高细节 `4096×4096` 实测（覆盖 22 张多样化纯 Base Turbo v1 复杂题材与 8 张挂载 4 个不同第三方 `MOSS-Image-Base` 画师 LoRA `@ 0.85` 的场景，配合轻量 W4A8 文本编码与无损 PNG 保存）：

| 指标 | 30 张实测结果（`4096×4096`） |
|---|---|
| **热态端到端总耗时（1K 8 步 + 4K 超分 + PNG 写盘）** | 中位 **`8.29 s`** · 均值 **`8.42 s`**（`8.11–9.28 s`；首张冷加载 `26.34 s`） |
| **1K ↔ 4K 保真度（4K 下采样 vs 1K 底图 PSNR）** | 均值 **`30.98 dB`**（`27.33–34.53 dB`） |
| **全局偏色（`\|mean RGB bias\|`，0–255 尺度）** | 均值 **`0.027 RGB`** · 最大 **`0.130 RGB`** |
| **对比度斜率（`std_4K_down / std_1K`）** | 均值 **`1.0011`**（`0.9951–1.0289`） |
| **显存与稳定性** | 稳态 `11.6 / 16.3 GiB`，零 OOM，零拼缝 |

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-sr/resolve/main/assets/03-4k-gallery-grid.jpg" alt="moss_sr_4k_pixel_seeded_frontier 4096x4096 成品展示墙" width="100%">
</p>

### 4K SeedVR2 双域复原耗时（`4096×4096`，RTX 5080 16 GB）

在 RTX 5080 16 GB（`PyTorch 2.10.0+cu130`，ComfyUI v0.46.0 `--use-sage-attention --fast fp16_accumulation`，`seedvr2_3b_int8_convrot.safetensors` + `seedvr2_ema_vae_fp16.safetensors`，`color_correction="lab"`，峰值显存由 `torch.cuda.max_memory_allocated/reserved` 实测）下测得：

| 模式 / 算子 | 分辨率 | 热态耗时 | 峰值显存（分配 / 预留） | 说明 |
|---|---|---:|---:|---|
| `4xNomos2_realplksr_dysample`（`ImageUpscaleWithModel`） | `1024 → 4096` | **1.08 s** | `1.13 / 1.63 GiB` | 3 次热态中位数（`1.07–1.09 s`） |
| **`MOSSSeedVR2TiledUpscale` 单遍直出 4K（`tile_size=4096, mix=0.0`）** | `4096×4096` | **6.52 s** | `6.82 / 8.53 GiB` | 单遍整图 4K，自动启用分块 VAE（`>1536 px`），零拼缝 |
| **`MOSSSeedVR2TiledUpscale` 真人 Tile1536（`1536/256, mix=0.0`）** | `4096×4096` | **7.11 s** | `6.67 / 8.55 GiB` | 极速单遍 `3×3` 余弦羽化分块（冷态 `17.74 s`），零拼缝 |
| **`MOSSSeedVR2TiledUpscale` 动漫 Tile1536（`4xNomos2` + `1536/256, mix=0.0`）** | `1024 → 4096` | **8.18 s** | `6.67 / 8.55 GiB` | `1.08 s` `4xNomos2` + `7.10 s` 节点（`moss_sr_4k_anime_seedvr2_tile1536.api.json`） |
| **`MOSSSeedVR2TiledUpscale` 真人 Tile1536（`1536/256, mix=0.5`）** | `4096×4096` | **11.09 s** | `6.68 / 8.55 GiB` | 半分辨率预混（`moss_sr_4k_photo_seedvr2_tile1536.api.json`），零 OOM 回退告警 |

### 独立 4K FLUX.2 VAE 编解码对照（`4096×4096`，RTX 5080 16 GB）

| 编码器 | 编码耗时 | 峰值显存 | 4K 往返 PSNR | 对比度斜率 / 说明 |
|---|---:|---:|---:|---|
| **`MOSSFastExact4KVAEEncode`（`fast_native_fp16`）** | **7.66 s** | **5.99 GiB** | **41.86 dB** | `0.982`（较 tiled-512 提升 `+16.43 dB`） |
| **`MOSSFastExact4KVAEEncode`（`fast_native_bf16`）** | **7.78 s** | **5.99 GiB** | **41.88 dB** | `0.982` |
| `MOSSFastExact4KVAEEncode`（`fp16conv_fp32gn_l3`） | 15.52 s | 11.06 GiB | 41.88 dB | `0.982`（与 FP32 隐变量 RMSE `0.0007`） |
| `MOSSFastExact4KVAEEncode`（`exact_fp32_l3`） | 15.64 s | 11.56 GiB | 41.87 dB | `0.982`（精确 FP32 基准） |
| ComfyUI `VAEEncodeTiled`（`tile=512, overlap=64`） | 3.87 s | 0.46 GiB | 25.43 dB | `0.787`（对比度严重压缩 `-16.43 dB`） |
| ComfyUI `VAEEncodeTiled`（`tile=1024, overlap=64`） | 3.66 s | 0.84 GiB | 28.75 dB | `0.868`（对比度压缩 `-13.11 dB`） |

独立 4K 条带融合解码模式耗时（RTX 5080 16 GB）：`fast_native_fp16` 在 `flux2-vae_small`（`96 ch`）下 **`6.70 s`**（峰值分配/预留 `9.91 / 11.82 GiB`，较非融合 `4.79 s` 的 `12.34 / 16.66 GiB` 预留降低 `4.84 GiB`，消除 16 GB 显卡 WDDM 溢出），在标准 `flux2-vae`（`128 ch`）下 **`9.76–9.97 s`**（`13.16–13.27 / 15.76–15.87 GiB`，稳装 16 GB 显存且快于非融合的 `11.86 s` / `22.16 GiB` 预留）；`fast_native_bf16`（`128 ch`）`9.94 s`（`13.16 / 15.76 GiB`）；`fp16conv_fp32gn_l3`（`96 ch`）`13.16 s`（`7.23 GiB` 分配）；`exact_fp32_l3`（`96 ch`）`15.59–18.14 s`（`12.11–12.87 GiB` 分配）。

### 同卡 4K 全路线速度对照与条带融合 VAE 解码（NVIDIA RTX 4060 Ti 16 GB，ComfyUI v0.42.1）

在同一张 RTX 4060 Ti 16 GB（`PyTorch 2.10.0+cu130`，ComfyUI v0.42.1 `--fast fp16_accumulation --use-sage-attention`，CLIP 条件命中缓存、含无损 4K PNG 存盘）下同口径并列测得；SeedVR2 峰值显存由进程内 `torch.cuda.max_memory_allocated/reserved` 实测：

| 4K 路线（`1K → 4096×4096`） | 1K 生成 | 4K 纯超分阶段 | 热态端到端 | 峰值显存（分配 / 预留） | 拆分耗时与对照说明 |
|---|---:|---:|---:|---:|---|
| **`moss_sr_4k_fast_frontier`** | `4.38 s` | **10.41 s** | **16.46 s** | — | 最快 4K（`0.03 s` LatentSR + `3.77 s` DiT + `2.19 s` VAE + `1.48 s` SPAN + `2.86 s` FreqLock；存盘 `1.66 s`） |
| **`moss_sr_4k_pixel_seeded_frontier`** | `4.28 s` | **13.66 s** | **19.68 s** | — | 高速旗舰基线（`0.44 s` 2K SPAN + `2.29 s` Exact-GN + `3.68 s` DiT + `2.82 s` VAE + `1.46 s` SPAN + `2.89 s` FreqLock；存盘 `1.75 s`） |
| **SeedVR2 单遍直出 4K（`tile_size=4096, mix=0.0`）** | `4.50 s` | **15.33 s** | **21.39 s** | `6.52 / 8.71 GiB` | 端到端为旗舰基线 `1.09×`（`0.37 s` Lanczos + `14.90 s` 节点；存盘 `1.55 s`；无 SageAttention 进程内 `19.99 s`） |
| **真人 SeedVR2 Tile1536（`1536/256, mix=0.0`）** | `4.38 s` | **20.54 s** | **26.47 s** | `6.67 / 8.71 GiB` | 端到端 `1.35×`（`0.32 s` Lanczos + `20.08 s` 节点；存盘 `1.56 s`；无 SageAttention 进程内 `21.45 s`） |
| **动漫 SeedVR2 Tile1536（`1536/256, mix=0.0`）** | `4.27 s` | **22.72 s** | **28.46 s** | `6.67 / 8.71 GiB` | 端到端 `1.45×`（`2.62 s` `4xNomos2_realplksr_dysample` + `20.04 s` 节点；存盘 `1.46 s`） |
| **真人 SeedVR2 Tile1536（`1536/256, mix=0.5`）** | `4.49 s` | **24.80 s** | **30.93 s** | `6.67 / 8.70 GiB` | 端到端 `1.57×`（`0.33 s` Lanczos + `24.42 s` 节点；存盘 `1.63 s`）；`moss_sr_4k_photo_seedvr2_tile1536.api.json` 默认配方 |

同卡（RTX 4060 Ti 16 GB）独立条带融合 `MOSSFastExact4KVAEDecode`（`4096×4096`）：`fast_native_fp16` **`15.44 s`**、峰值显存分配 **`9.72 GiB`**（较 `fp16conv_fp32gn_l3` `30.10 s` 快 `2.0×`，与 FP32 平均绝对差 `0.00024`，无 WDDM 显存溢出）。

## 已知局限

- 超分节点忠实放大 1K 底图细节，不会自动修复 1K 阶段生成的解剖或道具结构误差。
- 1K 原图中高度极小的远景人脸（约 `<40 px`）直接经通用 4K 超分后五官可能偏粗块，大远景人像建议配合专用局部修脸节点。
- 在极高密度的细小珍珠、亮片或细密花纹区域，默认 `0.26` 起始 sigma 可能略显脆硬，可将 2K 精修起点微调至 `0.22–0.24`。
- 0-NFE 或纯双跳隐空间 4K 在极高对比度密集蕾丝处可能出现轻微 4–8 px 微纹理，推荐使用 `moss_sr_4k_pixel_seeded_frontier.api.json` 或 `moss_sr_4k_fast_frontier.api.json`。
- `MOSSFastExact4KVAEEncode` 要求输入宽高可被 16 整除（节点内部已通过 `vae_encode_crop_pixels` 自动处理）。
- `MOSSSeedVR2TiledUpscale` 依赖带内置 `SeedVR2` 节点（`comfy_extras.nodes_seedvr`）的 ComfyUI `v0.42.1+` 与额外的 `SeedVR2-3B` + EMA VAE 权重（合计约 `3.7 GB`）；若更看重极低延迟而非重度 1:1 写实细节重建，`moss_sr_4k_pixel_seeded_frontier.api.json` 速度仍快得多。
- `MOSSSRDiTAccelerate` 会跟踪 `sample_sigmas` 运行标识并在最后一步、sigma 增大或隐空间尺寸变化时自动清空增量缓存。

## 运行单测

```sh
./check
```

## 许可协议

本仓库代码与 `MOSS-Flux2-LatentSR-32ch-v1.safetensors` 采用 [Apache License 2.0](LICENSE) 协议发布；第三方权重由原作者按各自许可单独分发：`SeedVR2`（`Comfy-Org/SeedVR2`）采用 Apache-2.0，`2xHFA2k_LUDVAE_SPAN` 与 `4xNomos2_realplksr_dysample` 采用 CC-BY-4.0。
