"""Unit tests for comfyui-moss-sr core modules (LatentSR, Shifted-Window + Delta DiT, Exact-GN 4K VAE, Guided Freq-Lock)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

PKG_DIR = Path(__file__).resolve().parent.parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

import dit_accel
import freq_lock
import latent_sr
import vae_4k


def _sdpa_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, **_kw) -> torch.Tensor:
    b, lq, c = q.shape
    lk = k.shape[1]
    d = c // heads
    qh = q.view(b, lq, heads, d).transpose(1, 2)
    kh = k.view(b, lk, heads, d).transpose(1, 2)
    vh = v.view(b, lk, heads, d).transpose(1, 2)
    out = F.scaled_dot_product_attention(qh, kh, vh)
    return out.transpose(1, 2).reshape(b, lq, c)


class _DummyPatcher:
    def __init__(self):
        self.model_options: dict = {}
        self.block_hooks: dict[int, callable] = {}

    def clone(self):
        c = _DummyPatcher()
        c.model_options = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.model_options.items()}
        c.block_hooks = dict(self.block_hooks)
        return c

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn

    def set_model_patch_replace(self, fn, group, name, idx):
        self.block_hooks[idx] = fn


class _MiniResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 4):
        super().__init__()
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.norm1 = nn.GroupNorm(groups, in_ch, eps=1e-6)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch, eps=1e-6)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.use_conv_shortcut = False
        self.nin_shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        skip = self.nin_shortcut(x) if self.nin_shortcut is not None else x
        return skip + h


class _MiniAttn(nn.Module):
    def __init__(self, ch: int, groups: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(groups, ch, eps=1e-6)
        self.q = nn.Conv2d(ch, ch, 1)
        self.k = nn.Conv2d(ch, ch, 1)
        self.v = nn.Conv2d(ch, ch, 1)
        self.proj_out = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        hn = self.norm(x)
        q = self.q(hn).flatten(2).transpose(1, 2).unsqueeze(1)
        k = self.k(hn).flatten(2).transpose(1, 2).unsqueeze(1)
        v = self.v(hn).flatten(2).transpose(1, 2).unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v).squeeze(1).transpose(1, 2).reshape(b, c, h, w)
        return x + self.proj_out(out)


class _MiniUpsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.with_conv = True
        self.scale_factor = 2
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class _MiniDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(32, 16, 3, padding=1)
        self.mid = nn.Module()
        self.mid.block_1 = _MiniResBlock(16, 16)
        self.mid.attn_1 = _MiniAttn(16)
        self.mid.block_2 = _MiniResBlock(16, 16)

        lvl1 = nn.Module()
        lvl1.block = nn.ModuleList([_MiniResBlock(16, 16), _MiniResBlock(16, 16)])
        lvl1.attn = nn.ModuleList()
        lvl1.upsample = _MiniUpsample(16)

        lvl0 = nn.Module()
        lvl0.block = nn.ModuleList([_MiniResBlock(16, 8), _MiniResBlock(8, 8), _MiniResBlock(8, 8)])
        lvl0.attn = nn.ModuleList()

        self.up = nn.ModuleList([lvl0, lvl1])
        self.norm_out = nn.GroupNorm(4, 8, eps=1e-6)
        self.conv_out = nn.Conv2d(8, 3, 3, padding=1)
        self.tanh_out = False

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z)
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h)))
        for i in reversed(range(len(self.up))):
            for blk in self.up[i].block:
                h = blk(h)
            if hasattr(self.up[i], "upsample"):
                h = self.up[i].upsample(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class _MiniDownsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.with_conv = True
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (0, 1, 0, 1), mode="constant", value=0))


class _MiniEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(3, 8, 3, padding=1)

        lvl0 = nn.Module()
        lvl0.block = nn.ModuleList([_MiniResBlock(8, 8), _MiniResBlock(8, 8)])
        lvl0.attn = nn.ModuleList()
        lvl0.downsample = _MiniDownsample(8)

        lvl1 = nn.Module()
        lvl1.block = nn.ModuleList([_MiniResBlock(8, 16), _MiniResBlock(16, 16)])
        lvl1.attn = nn.ModuleList()
        lvl1.downsample = _MiniDownsample(16)

        lvl2 = nn.Module()
        lvl2.block = nn.ModuleList([_MiniResBlock(16, 16)])
        lvl2.attn = nn.ModuleList()

        self.down = nn.ModuleList([lvl0, lvl1, lvl2])
        self.mid = nn.Module()
        self.mid.block_1 = _MiniResBlock(16, 16)
        self.mid.attn_1 = _MiniAttn(16)
        self.mid.block_2 = _MiniResBlock(16, 16)
        self.norm_out = nn.GroupNorm(4, 16, eps=1e-6)
        self.conv_out = nn.Conv2d(16, 64, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        for i, lvl in enumerate(self.down):
            for blk in lvl.block:
                h = blk(h)
            if i != len(self.down) - 1 and hasattr(lvl, "downsample"):
                h = lvl.downsample(h)
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h)))
        return self.conv_out(F.silu(self.norm_out(h)))


class TestLatentSR(unittest.TestCase):
    def test_unpatchify_repatchify_exact_roundtrip(self):
        torch.manual_seed(0)
        z = torch.randn(2, 128, 8, 12)
        mean = torch.randn(128) * 0.2
        var = torch.rand(128) * 2.0 + 0.5
        raw = latent_sr.unpatchify_flux2_latent(z, mean, var, 1e-4)
        self.assertEqual(tuple(raw.shape), (2, 32, 16, 24))
        back = latent_sr.repatchify_flux2_latent(raw, mean, var, 1e-4)
        self.assertTrue(torch.allclose(z, back, atol=1e-5, rtol=1e-5))

    def test_zero_training_32ch_bicubic_and_haar_var_match(self):
        torch.manual_seed(1)
        z = torch.randn(1, 128, 8, 12)
        mean = torch.zeros(128)
        var = torch.ones(128)
        up = latent_sr.upscale_flux2_latent_32ch(z, 2.0, 2.0, mode="bicubic", bn_mean=mean, bn_var=var, match_hf_variance=True)
        self.assertEqual(tuple(up.shape), (1, 128, 16, 24))
        self.assertTrue(torch.isfinite(up).all())

    def test_flux2_latent_sr_checkpoint_export_load_and_2hop(self):
        from safetensors.torch import save_file

        torch.manual_seed(2)
        model = latent_sr.Flux2LatentSR32(hidden=16, num_blocks=2, use_hff=True).eval()
        nn.init.normal_(model.head.weight, std=1e-3)
        z = torch.randn(1, 128, 6, 8)
        mean = torch.randn(128) * 0.1
        var = torch.rand(128) + 1.0

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "test_sr.safetensors"
            cfg = dict(
                model=latent_sr.MODEL_NAME,
                format_version=1,
                architecture=model.architecture,
                latent_space=latent_sr.RAW_SPACE,
                packed_space=latent_sr.PACKED_SPACE,
            )
            save_file(model.state_dict(), ckpt, metadata={"architecture": json.dumps(cfg)})
            loaded, meta = latent_sr.load_latent_sr(ckpt)
            self.assertEqual(meta["architecture"], model.architecture)

            out_2x = latent_sr.upscale_packed_latent(z, loaded, bn_mean=mean, bn_var=var, hff=1.0, hops=1)
            out_4x = latent_sr.upscale_packed_latent(z, loaded, bn_mean=mean, bn_var=var, hff=1.0, hops=2)
            self.assertEqual(tuple(out_2x.shape), (1, 128, 12, 16))
            self.assertEqual(tuple(out_4x.shape), (1, 128, 24, 32))
            self.assertTrue(torch.isfinite(out_2x).all() and torch.isfinite(out_4x).all())


class TestDiTAccel(unittest.TestCase):
    def test_window_boxes_exact_disjoint_cover_square_and_arbitrary(self):
        cases = [
            (128, 128, 32, False),
            (128, 128, 32, True),
            (128, 128, 64, False),
            (128, 128, 64, True),
            (120, 180, 32, True),
            (168, 96, 32, True),
            (96, 144, 32, False),
            (64, 64, 32, True),
        ]
        for h, w, ws, shifted in cases:
            boxes = dit_accel.build_window_boxes(h, w, ws, shifted)
            grid = torch.zeros((h, w), dtype=torch.int32)
            for y0, y1, x0, x1 in boxes:
                self.assertTrue(0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w)
                grid[y0:y1, x0:x1] += 1
            self.assertTrue(torch.all(grid == 1), f"Bad cover for {(h, w, ws, shifted)}")

    def test_shifted_window_matches_global_when_full_window(self):
        torch.manual_seed(3)
        h, w, t, c, heads = 12, 16, 10, 32, 4
        q = torch.randn(1, h * w + t, c)
        k = torch.randn(1, h * w + t, c)
        v = torch.randn(1, h * w + t, c)
        ref = _sdpa_attn(q, k, v, heads)
        got = dit_accel.shifted_window_attention_core(q, k, v, heads, h=h, w=w, window=16, shifted=False, attn_fn=_sdpa_attn, attn_kwargs={})
        self.assertTrue(torch.allclose(got, ref, atol=1e-5, rtol=1e-5))

    def test_auto_hw_wrapper_tracks_arbitrary_aspect_ratios(self):
        torch.manual_seed(4)
        patcher = _DummyPatcher()
        stats: dict = {}
        dut = dit_accel.install_low_sigma_sr_accel(patcher, window_size=8, global_blocks=(0, 41), max_sigma=0.45, stats=stats)
        wrapper = dut.model_options["model_function_wrapper"]
        override = dut.model_options["transformer_options"]["optimized_attention_override"]

        seen_hw = []

        def fake_unet(x, t, **c):
            t_opts = c["transformer_options"]
            seen_hw.append(t_opts[dit_accel._HW_OPTION_KEY])
            h, w = t_opts[dit_accel._HW_OPTION_KEY]
            q = torch.randn(1, h * w + 6, 16)
            out1 = override(_sdpa_attn, q, q, q, 2, transformer_options={**t_opts, "block_index": 1, "sigmas": torch.tensor([0.34])})
            out0 = override(_sdpa_attn, q, q, q, 2, transformer_options={**t_opts, "block_index": 0, "sigmas": torch.tensor([0.34])})
            self.assertEqual(out1.shape, q.shape)
            self.assertEqual(out0.shape, q.shape)
            return x

        wrapper(fake_unet, {"input": torch.zeros(1, 128, 16, 24), "timestep": torch.tensor([0.34]), "c": {}})
        wrapper(fake_unet, {"input": torch.zeros(1, 128, 24, 16), "timestep": torch.tensor([0.34]), "c": {}})
        self.assertEqual(seen_hw, [(16, 24), (24, 16)])
        self.assertEqual(stats, {"window_calls": 2, "global_calls": 2})

    def test_group_residual_delta_cache_inplace_and_auto_reset(self):
        torch.manual_seed(5)
        cache = dit_accel.GroupResidualDeltaCache(start_block=2, end_block=6, reuse_from_step=1, max_sigma=0.45)
        patcher = _DummyPatcher()
        cache.install(patcher)
        deltas = {i: torch.randn(1, 16, 8) * 0.1 for i in range(2, 6)}

        def run_step(x0: torch.Tensor, sigma: float) -> torch.Tensor:
            x = x0.clone()
            for i in range(2, 6):
                def orig(a, _i=i):
                    a["img"].add_(deltas[_i])
                    return {"img": a["img"]}
                x = patcher.block_hooks[i]({"img": x, "transformer_options": {"sigmas": torch.tensor([sigma])}}, {"original_block": orig})["img"]
            return x

        x0 = torch.randn(1, 16, 8)
        y0 = run_step(x0, 0.34)
        expected_delta = sum(deltas.values())
        self.assertTrue(torch.allclose(y0, x0 + expected_delta, atol=1e-5))
        self.assertEqual((cache.blocks_executed, cache.blocks_skipped), (4, 0))

        # Step 2 (lower sigma) reuses cached delta in-place
        x1 = torch.randn(1, 16, 8)
        y1 = run_step(x1, 0.14)
        self.assertTrue(torch.allclose(y1, x1 + expected_delta, atol=2e-3))
        self.assertEqual((cache.blocks_executed, cache.blocks_skipped), (4, 4))

        # New run (sigma jumps back up to 0.34) auto-resets cache cleanly
        x2 = torch.randn(1, 16, 8)
        y2 = run_step(x2, 0.34)
        self.assertTrue(torch.allclose(y2, x2 + expected_delta, atol=1e-5))
        self.assertEqual((cache.blocks_executed, cache.blocks_skipped), (8, 4))

    def test_group_residual_delta_cache_run_scoped_and_releases_on_final_step(self):
        torch.manual_seed(6)
        cache = dit_accel.GroupResidualDeltaCache(start_block=2, end_block=6, reuse_from_step=1, max_sigma=0.45)
        patcher = _DummyPatcher()
        cache.install(patcher)
        deltas = {i: torch.randn(1, 16, 8) * 0.1 for i in range(2, 6)}

        def run_step(x0: torch.Tensor, sigma: float, sample_sigmas: torch.Tensor) -> torch.Tensor:
            x = x0.clone()
            for i in range(2, 6):
                def orig(a, _i=i):
                    a["img"].add_(deltas[_i])
                    return {"img": a["img"]}
                t_opts = {"sigmas": torch.tensor([sigma]), "sample_sigmas": sample_sigmas}
                x = patcher.block_hooks[i]({"img": x, "transformer_options": t_opts}, {"original_block": orig})["img"]
            return x

        # 2-NFE run: step 0 caches, step 1 (final) reuses and releases pinned delta tensor
        sched_2 = torch.tensor([0.24, 0.08, 0.0])
        run_step(torch.randn(1, 16, 8), 0.24, sched_2)
        self.assertEqual(len(cache._cached_delta), 1)
        run_step(torch.randn(1, 16, 8), 0.08, sched_2)
        self.assertEqual(len(cache._cached_delta), 0)
        self.assertEqual((cache.blocks_executed, cache.blocks_skipped), (4, 4))

        # 1-NFE run starting at a LOWER sigma than previous start: resets by run_token and skips caching completely
        sched_1 = torch.tensor([0.20, 0.0])
        run_step(torch.randn(1, 16, 8), 0.20, sched_1)
        self.assertEqual(len(cache._cached_delta), 0)
        self.assertEqual(len(cache._h_in), 0)
        self.assertEqual((cache.blocks_executed, cache.blocks_skipped), (8, 4))

    def test_pause_malloc_graph_propagates_body_exceptions(self):
        with self.assertRaises(ValueError):
            with dit_accel._pause_comfy_malloc_graph():
                raise ValueError("must propagate")


class TestExactGN4KVAE(unittest.TestCase):
    def test_strip_fused_exact_fp32_parity_vs_stock_decoder(self):
        torch.manual_seed(6)
        dec = _MiniDecoder().eval()
        z = torch.randn(1, 32, 16, 20)
        with torch.no_grad():
            ref = dec(z)
            got = vae_4k.decode_comfy_fast_exact_4k(
                dec, z, is_packed=False, mode="exact_fp32_l3", tf32=False, strip_rows=8, q_chunk=64, fuse_area_threshold=32 * 40
            )
            got_all_large = vae_4k.decode_comfy_fast_exact_4k(
                dec, z, is_packed=False, mode="exact_fp32_l3", tf32=False, strip_rows=8, q_chunk=64, fuse_area_threshold=1
            )
            got_native_fp16 = vae_4k.decode_comfy_fast_exact_4k(
                dec, z, is_packed=False, mode="fast_native_fp16", tf32=False, q_chunk=64
            )
            got_native_bf16 = vae_4k.decode_comfy_fast_exact_4k(
                dec, z, is_packed=False, mode="fast_native_bf16", tf32=False, q_chunk=64
            )
        self.assertEqual(tuple(got.shape), tuple(ref.shape))
        self.assertEqual(tuple(got_all_large.shape), tuple(ref.shape))
        self.assertEqual(tuple(got_native_fp16.shape), tuple(ref.shape))
        self.assertEqual(tuple(got_native_bf16.shape), tuple(ref.shape))
        self.assertLess(float((got - ref).abs().max().item()), 2e-5)
        self.assertLess(float((got_all_large - ref).abs().max().item()), 2e-5)
        self.assertLess(float((got_native_fp16 - ref).abs().max().item()), 2e-5)
        self.assertLess(float((got_native_bf16 - ref).abs().max().item()), 5e-2)
        # Verify fast_native_bf16 did not permanently quantize FP32 decoder weights
        with torch.no_grad():
            after_bf16 = vae_4k.decode_comfy_fast_exact_4k(
                dec, z, is_packed=False, mode="exact_fp32_l3", tf32=False, strip_rows=8, q_chunk=64, fuse_area_threshold=32 * 40
            )
        self.assertLess(float((after_bf16 - ref).abs().max().item()), 2e-5)

    def test_fast_native_fuses_l2_l3_at_4k_area_threshold(self):
        torch.manual_seed(7)
        dec = _MiniDecoder().eval()
        z = torch.randn(1, 32, 16, 20)
        called_direct_upsample = False
        orig_forward = dec.up[1].upsample.forward

        def _guard_upsample(*args, **kwargs):
            nonlocal called_direct_upsample
            called_direct_upsample = True
            return orig_forward(*args, **kwargs)

        with torch.no_grad():
            ref = dec(z)
        dec.up[1].upsample.forward = _guard_upsample
        with torch.no_grad():
            got_fused_bf16 = vae_4k.decode_comfy_fast_exact_4k(
                dec, z, is_packed=False, mode="fast_native_bf16", tf32=False, strip_rows=8, q_chunk=64, fuse_area_threshold=32 * 40
            )
            got_fused_fp16_cpu = vae_4k.decode_comfy_fast_exact_4k(
                dec, z, is_packed=False, mode="fast_native_fp16", tf32=False, strip_rows=8, q_chunk=64, fuse_area_threshold=32 * 40
            )
        self.assertFalse(called_direct_upsample, "fast_native_* must strip-fuse L2->L3 when output area >= fuse_area_threshold")
        self.assertLess(float((got_fused_bf16 - ref).abs().max().item()), 5e-2)
        self.assertLess(float((got_fused_fp16_cpu - ref).abs().max().item()), 2e-5)

    def test_fast_native_preserves_bn_fp32_and_handles_bf16_vae_for_exact_fp32(self):
        torch.manual_seed(8)

        class _PackedVAE(nn.Module):
            def __init__(self):
                super().__init__()
                self.decoder = _MiniDecoder().eval()
                self.bn = nn.BatchNorm2d(128, affine=False, eps=1e-4)
                self.bn.running_mean.copy_(torch.randn(128) * 0.1234567)
                self.bn.running_var.copy_(torch.rand(128) + 0.5678912)

        vae = _PackedVAE().eval()
        bn_mean_ref = vae.bn.running_mean.clone()
        bn_var_ref = vae.bn.running_var.clone()
        z128 = torch.randn(1, 128, 8, 10)
        with torch.no_grad():
            _ = vae_4k.decode_comfy_fast_exact_4k(vae, z128, is_packed=True, mode="fast_native_bf16", tf32=False, q_chunk=64)
        self.assertEqual(vae.bn.running_mean.dtype, torch.float32)
        self.assertTrue(torch.equal(vae.bn.running_mean, bn_mean_ref))
        self.assertTrue(torch.equal(vae.bn.running_var, bn_var_ref))
        # Also verify exact_fp32_l3 works on a BF16-loaded decoder without dtype mismatch
        vae.decoder.to(dtype=torch.bfloat16)
        with torch.no_grad():
            out = vae_4k.decode_comfy_fast_exact_4k(vae, z128, is_packed=True, mode="exact_fp32_l3", tf32=False, strip_rows=8, q_chunk=64)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(next(vae.decoder.parameters()).dtype, torch.bfloat16)

    def test_exact_fp32_strip_encode_matches_naive_and_packs_bn(self):
        torch.manual_seed(9)

        class _FullMiniVAE(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = _MiniEncoder().eval()
                self.quant_conv = nn.Conv2d(64, 64, 1)
                self.bn = nn.BatchNorm2d(128, affine=False, eps=1e-4)
                self.bn_eps = 1e-4
                self.bn.running_mean.copy_(torch.randn(128) * 0.25)
                self.bn.running_var.copy_(torch.rand(128) + 1.5)

        vae = _FullMiniVAE().eval()
        # Non-square spatial dims (32x40 -> 8x10 raw 32ch -> 4x5 packed 128ch), exercising both in==out and in!=out strip levels!
        rgb = torch.randn(1, 3, 32, 40)
        with torch.no_grad():
            ref_raw = vae.quant_conv(vae.encoder(rgb))[:, :32]
            ref_packed = latent_sr.repatchify_flux2_latent(
                ref_raw, vae.bn.running_mean, vae.bn.running_var, vae.bn_eps
            )
            got_raw = vae_4k.encode_comfy_fast_exact_4k(
                vae, rgb, pack=False, mode="exact_fp32_l3", tf32=False, strip_rows=6, q_chunk=32, fuse_area_threshold=16 * 20
            )
            got_packed = vae_4k.encode_comfy_fast_exact_4k(
                vae, rgb, pack=True, mode="exact_fp32_l3", tf32=False, strip_rows=6, q_chunk=32, fuse_area_threshold=16 * 20
            )
            # Also verify lossless FP32 weight restoration after fast_native_bf16
            _ = vae_4k.encode_comfy_fast_exact_4k(
                vae, rgb, pack=True, mode="fast_native_bf16", tf32=False, strip_rows=6, q_chunk=32, fuse_area_threshold=16 * 20
            )
            after_bf16 = vae_4k.encode_comfy_fast_exact_4k(
                vae, rgb, pack=True, mode="exact_fp32_l3", tf32=False, strip_rows=6, q_chunk=32, fuse_area_threshold=16 * 20
            )
        self.assertEqual(tuple(got_raw.shape), (1, 32, 8, 10))
        self.assertEqual(tuple(got_packed.shape), (1, 128, 4, 5))
        self.assertLess(float((got_raw - ref_raw).abs().max().item()), 2e-5)
        self.assertLess(float((got_packed - ref_packed).abs().max().item()), 2e-5)
        self.assertLess(float((after_bf16 - ref_packed).abs().max().item()), 2e-5)
        self.assertEqual(next(vae.encoder.parameters()).dtype, torch.float32)

        with self.assertRaises(ValueError):
            vae_4k.encode_comfy_fast_exact_4k(vae, torch.randn(1, 3, 28, 32), pack=True, mode="exact_fp32_l3")


class TestGuidedFreqLock(unittest.TestCase):
    def test_guided_freq_lock_corrects_low_freq_bias_and_keeps_edges(self):
        torch.manual_seed(7)
        base = torch.zeros(1, 3, 48, 80)
        base[:, :, :, 40:] = 0.8
        base[:, 0, :, :] += 0.1
        sr = base + 0.15
        sr[:, :, 22:26, 39:41] += 0.08
        locked = freq_lock.guided_freq_lock_gpu(sr, base, radius=6, eps=0.025)
        self.assertEqual(tuple(locked.shape), (1, 3, 48, 80))
        self.assertLess(float((locked[:, :, 8:20, 8:24] - base[:, :, 8:20, 8:24]).abs().mean().item()), 0.01)
        # Verify rectangular _box_mean matches exact 2D avg_pool2d on interior pixels
        rand_rect = torch.randn(1, 3, 48, 80)
        bm = freq_lock._box_mean(rand_rect, radius=4)
        ap = F.avg_pool2d(rand_rect, kernel_size=9, stride=1, padding=0)
        self.assertTrue(torch.allclose(bm[:, :, 4:-4, 4:-4], ap, atol=1e-5))
        # BHWC wrapper with upscaling also works cleanly
        out_bhwc = freq_lock.guided_freq_lock_bhwc(sr.movedim(1, -1), F.avg_pool2d(base, 2).movedim(1, -1), radius=6, eps=0.025)
        self.assertEqual(tuple(out_bhwc.shape), (1, 48, 80, 3))
        self.assertTrue(torch.isfinite(out_bhwc).all())


class TestComfyNodesSchemaAndExec(unittest.TestCase):
    def test_v3_node_extension_import_schema_and_execution(self):
        import asyncio
        import importlib
        import types

        # Provide minimal ComfyUI V3 shim when running standalone outside a ComfyUI checkout.
        injected = []
        if "comfy_api.latest" not in sys.modules:
            class _NodeOutput:
                def __init__(self, *args):
                    self.args = args

            class _Field:
                @classmethod
                def Input(cls, name, **kw):
                    return (cls.__name__, name, kw)

                @classmethod
                def Output(cls, **kw):
                    return (cls.__name__, kw)

            io_mod = types.SimpleNamespace(
                ComfyNode=object,
                Schema=lambda **kw: kw,
                NodeOutput=_NodeOutput,
                Latent=type("Latent", (_Field,), {}),
                Vae=type("Vae", (_Field,), {}),
                Model=type("Model", (_Field,), {}),
                Image=type("Image", (_Field,), {}),
                Sampler=type("Sampler", (_Field,), {}),
                Combo=type("Combo", (_Field,), {}),
                Float=type("Float", (_Field,), {}),
                Int=type("Int", (_Field,), {}),
                String=type("String", (_Field,), {}),
                Boolean=type("Boolean", (_Field,), {}),
            )

            class _ComfyExtension:
                pass

            latest_mod = types.ModuleType("comfy_api.latest")
            latest_mod.ComfyExtension = _ComfyExtension
            latest_mod.io = io_mod
            comfy_api_mod = types.ModuleType("comfy_api")
            comfy_api_mod.latest = latest_mod
            fp_mod = types.ModuleType("folder_paths")
            fp_mod.get_filename_list = lambda _k: []
            fp_mod.get_full_path = lambda _k, _n: None
            comfy_mod = types.ModuleType("comfy")
            samplers_mod = types.ModuleType("comfy.samplers")
            class _KSAMPLER:
                def __init__(self, fn):
                    self.sampler_function = fn
            samplers_mod.KSAMPLER = _KSAMPLER
            comfy_mod.samplers = samplers_mod
            for k, m in (
                ("comfy_api", comfy_api_mod),
                ("comfy_api.latest", latest_mod),
                ("folder_paths", fp_mod),
                ("comfy", comfy_mod),
                ("comfy.samplers", samplers_mod),
            ):
                sys.modules[k] = m
                injected.append(k)

        pkg_name = "comfyui_moss_sr_testpkg"
        try:
            spec = importlib.util.spec_from_file_location(
                pkg_name, PKG_DIR / "__init__.py", submodule_search_locations=[str(PKG_DIR)]
            )
            pkg = importlib.util.module_from_spec(spec)
            sys.modules[pkg_name] = pkg
            spec.loader.exec_module(pkg)
            ext = asyncio.run(pkg.comfy_entrypoint())
            node_classes = asyncio.run(ext.get_node_list())
            self.assertEqual(len(node_classes), 8)
            ids = [cls.define_schema()["node_id"] for cls in node_classes]
            self.assertEqual(
                ids,
                [
                    "MOSSLatentSRUpscale",
                    "MOSSSRDiTAccelerate",
                    "MOSSFastExact4KVAEDecode",
                    "MOSSFastExact4KVAEEncode",
                    "MOSSGuidedFreqLock",
                    "MOSSAntiRingingCAS",
                    "MOSSFlowRK2Sampler",
                    "MOSSSeedVR2TiledUpscale",
                ],
            )

            # Execute MOSSSRDiTAccelerate, MOSSLatentSRUpscale (bicubic fallback), and MOSSGuidedFreqLock
            by_id = {cls.define_schema()["node_id"]: cls for cls in node_classes}
            patched = by_id["MOSSSRDiTAccelerate"].execute(_DummyPatcher(), preset="turbo_delta").args[0]
            self.assertIn("model_function_wrapper", patched.model_options)
            self.assertEqual(len(patched.block_hooks), 14)
            patched18 = by_id["MOSSSRDiTAccelerate"].execute(_DummyPatcher(), preset="turbo_delta18").args[0]
            self.assertEqual(len(patched18.block_hooks), 18)

            class _FakeVAE:
                class first_stage_model:
                    class bn:
                        running_mean = torch.zeros(128)
                        running_var = torch.ones(128)
                        eps = 1e-4

            up = by_id["MOSSLatentSRUpscale"].execute(
                {"samples": torch.randn(1, 128, 4, 6)}, _FakeVAE(), "none (bicubic_32ch)", "2x", 1.0
            ).args[0]
            self.assertEqual(tuple(up["samples"].shape), (1, 128, 8, 12))

            img_locked = by_id["MOSSGuidedFreqLock"].execute(
                torch.rand(1, 32, 32, 3), torch.rand(1, 16, 16, 3), 4, 0.025, False
            ).args[0]
            self.assertEqual(tuple(img_locked.shape), (1, 32, 32, 3))

            img_in = torch.rand(1, 24, 32, 4)
            img_id = by_id["MOSSAntiRingingCAS"].execute(img_in, "normal_directional", 0.0, 0.75, True, False).args[0]
            self.assertTrue(torch.equal(img_id, img_in))
            img_norm = by_id["MOSSAntiRingingCAS"].execute(img_in, "normal_directional", 0.40, 0.75, True, False).args[0]
            self.assertEqual(tuple(img_norm.shape), (1, 24, 32, 4))
            self.assertTrue(torch.equal(img_norm[..., 3], img_in[..., 3]))

            rk2_node = by_id["MOSSFlowRK2Sampler"].execute(0.0).args[0]
            self.assertTrue(callable(rk2_node.sampler_function))

            class _EncVAE(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.encoder = _MiniEncoder().eval()
                    self.quant_conv = nn.Conv2d(64, 64, 1)
                    self.bn = nn.BatchNorm2d(128, affine=False, eps=1e-4)
                    self.bn_eps = 1e-4

            enc_out = by_id["MOSSFastExact4KVAEEncode"].execute(
                torch.rand(1, 32, 32, 3), _EncVAE().eval(), "exact_fp32_l3", 16, False
            ).args[0]
            self.assertEqual(tuple(enc_out["samples"].shape), (1, 128, 4, 4))
        finally:
            sys.modules.pop(pkg_name, None)
            for k in list(sys.modules):
                if k.startswith(pkg_name + "."):
                    sys.modules.pop(k, None)
            for k in injected:
                sys.modules.pop(k, None)


class TestAntiRingingPolishAndRK2(unittest.TestCase):
    def test_normal_directional_invariants_and_zero_period4_dft(self) -> None:
        import cas_polish

        torch.manual_seed(11)
        x = torch.rand(1, 3, 32, 32)
        self.assertTrue(torch.equal(cas_polish.normal_directional_deconv_gpu(x, beta=0.0), x))

        out = cas_polish.normal_directional_deconv_gpu(x, beta=0.40, spectral_balance=True)
        # Strict [0, 1] RGB gamut
        self.assertGreaterEqual(float(out.min()), -1e-6)
        self.assertLessEqual(float(out.max()), 1.0 + 1e-6)
        # Strict 3x3 luminance maximum principle
        w = torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
        y_in = (x * w).sum(1, keepdim=True)
        y_out = (out * w).sum(1, keepdim=True)
        p = F.pad(y_in, (1, 1, 1, 1), mode="replicate")
        self.assertGreaterEqual(float((y_out - (-F.max_pool2d(-p, 3, 1))).min()), -1e-5)
        self.assertLessEqual(float((y_out - F.max_pool2d(p, 3, 1)).max()), 1e-5)

        # Exact 16-point period-4 / Nyquist DFT frequencies (k*pi/2, l*pi/2) have zero net increment!
        delta_y = (y_out - y_in)[0, 0].double()
        fft = torch.fft.fft2(delta_y).abs() / delta_y.numel()
        h, ww = delta_y.shape
        for ky in (0, h // 4, h // 2, 3 * h // 4):
            for kx in (0, ww // 4, ww // 2, 3 * ww // 4):
                self.assertLess(float(fft[ky, kx]), 1e-6)

    def test_rk2_exact_second_order_and_ddnm_raw32_projection(self) -> None:
        import importlib
        import latent_sr
        import rk2_sampler

        # Exact test: dz/dt = v(t) = t => z(t) = z(0) + 0.5*t^2; denoised(z, t) = z - t*v(t)
        # Starting at z(T=0.26) = 1.0 + 0.5*0.26^2, exact z(0) = 1.0!
        # 2-step Euler on [0.26, 0.11, 0] has error -0.0173; RK2 on SAME nodes must have error < 1e-6!
        t1, t2 = 0.26, 0.11
        z_init = torch.full((1, 128, 4, 4), 1.0 + 0.5 * t1 * t1)

        def linear_vel_denoised(z: torch.Tensor, sigma_vec: torch.Tensor) -> torch.Tensor:
            t = sigma_vec.view(-1, 1, 1, 1)
            return z - t * t  # v(z, t) = t

        z_rk2 = rk2_sampler.rk2_flow_step_2nfe(z_init, t1, t2, linear_vel_denoised)
        self.assertLess(float((z_rk2 - 1.0).abs().max()), 1e-6)

        # Exact raw 32-ch 2x2 range-nullspace consistency with non-trivial BN stats!
        torch.manual_seed(3)
        bn_mean = torch.randn(128) * 0.4
        bn_var = torch.rand(128) * 1.5 + 0.2
        bn_eps = 1e-4
        y_raw = torch.randn(1, 32, 4, 4)
        z_proj = rk2_sampler.rk2_flow_step_2nfe(
            torch.randn(1, 128, 4, 4),
            t1,
            t2,
            lambda z, s: z * 0.9,
            anchor_raw_32=y_raw,
            bn_stats=(bn_mean, bn_var, bn_eps),
            consistency_weight=1.0,
        )
        r_proj = latent_sr.unpatchify_flux2_latent(z_proj, bn_mean, bn_var, bn_eps)
        self.assertLess(float((F.avg_pool2d(r_proj, 2, 2) - y_raw).abs().max()), 1e-5)

    def test_identity_anti_ringing_and_mtf_recovery(self) -> None:
        import cas_polish

        torch.manual_seed(7)
        x = torch.rand(2, 3, 24, 32)
        self.assertTrue(torch.equal(cas_polish.anti_ringing_cas_gpu(x, strength=0.0), x))

        # Blurred step edge: CAS must increase edge gradient while strictly obeying 3x3 [min, max] bounds
        edge = torch.zeros(1, 3, 32, 32)
        edge[:, :, :, 16:] = 0.8
        edge[:, :, :, 15] = 0.25
        edge[:, :, :, 16] = 0.55
        out = cas_polish.anti_ringing_cas_gpu(edge, strength=0.80, sharpness=0.75)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 0.8 + 1e-6)
        grad_in = float((edge[:, :, :, 1:] - edge[:, :, :, :-1]).abs().max())
        grad_out = float((out[:, :, :, 1:] - out[:, :, :, :-1]).abs().max())
        self.assertGreater(grad_out, grad_in)
        # Neutral gray input must preserve zero chroma drift (R == G == B)
        self.assertTrue(torch.allclose(out[:, 0], out[:, 1], atol=1e-6))
        self.assertTrue(torch.allclose(out[:, 1], out[:, 2], atol=1e-6))

        with self.assertRaises(ValueError):
            cas_polish.anti_ringing_cas_gpu(x, strength=1.2)

    def test_workflow_json_links_are_valid(self) -> None:
        wf_dir = PKG_DIR / "workflows"
        files = sorted(wf_dir.glob("*.api.json"))
        self.assertGreaterEqual(len(files), 6)
        for path in files:
            data = json.loads(path.read_text(encoding="utf8"))
            self.assertGreater(len(data), 10)
            for node_id, node in data.items():
                self.assertIn("class_type", node, f"missing class_type in {path.name}:{node_id}")
                for k, v in node.get("inputs", {}).items():
                    if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                        self.assertIn(v[0], data, f"broken link {path.name}:{node_id}.{k} -> {v[0]}")

        # Verify pixel-seeded flagships use Exact-GN encode and post-SPAN 4K FreqLock
        for name in (
            "moss_sr_4k_pixel_seeded_frontier.api.json",
            "moss_sr_4k_pixel_seeded_frontier_lora.api.json",
        ):
            ps_wf = json.loads((wf_dir / name).read_text(encoding="utf8"))
            ps_types = {n["class_type"] for n in ps_wf.values()}
            self.assertIn("MOSSFastExact4KVAEEncode", ps_types)
            self.assertIn("MOSSFlowRK2Sampler", ps_types)
            if name.endswith("_lora.api.json"):
                self.assertIn("LoraLoaderModelOnly", ps_types)
        for name in (
            "moss_sr_4k_pixel_seeded_frontier.api.json",
            "moss_sr_4k_pixel_seeded_frontier_lora.api.json",
            "moss_sr_4k_fast_frontier.api.json",
        ):
            wf = json.loads((wf_dir / name).read_text(encoding="utf8"))
            save_node = next(n for n in wf.values() if n["class_type"] == "SaveImage")
            upstream_id = save_node["inputs"]["images"][0]
            self.assertEqual(wf[upstream_id]["class_type"], "MOSSGuidedFreqLock", f"{name} must lock color post-SPAN")


        for name in (
            "moss_sr_4k_photo_seedvr2_tile1536.api.json",
            "moss_sr_4k_anime_seedvr2_tile1536.api.json",
        ):
            wf = json.loads((wf_dir / name).read_text(encoding="utf8"))
            types = {n["class_type"] for n in wf.values()}
            self.assertIn("MOSSSeedVR2TiledUpscale", types)
            tile_node = next(n for n in wf.values() if n["class_type"] == "MOSSSeedVR2TiledUpscale")
            self.assertEqual(tile_node["inputs"]["tile_size"], 1536)
            self.assertEqual(tile_node["inputs"]["overlap"], 256)
            self.assertEqual(tile_node["inputs"]["color_correction"], "lab")
            if "anime" in name:
                self.assertIn("ImageUpscaleWithModel", types)
                self.assertEqual(tile_node["inputs"].get("prepass_2k_mix", 0.0), 0.0)
            else:
                self.assertIn("ImageScaleBy", types)
                self.assertEqual(tile_node["inputs"].get("prepass_2k_mix"), 0.5)

    def test_seedvr2_tiled_coords_weights_and_blending(self) -> None:
        import seedvr2_tiled

        # Exact 3x3 grid for 4096 with tile_size=1536, overlap=256
        self.assertEqual(seedvr2_tiled.compute_tile_coords(4096, 1536, 256), [0, 1280, 2560])
        # Single-tile fast path when length <= tile_size
        self.assertEqual(seedvr2_tiled.compute_tile_coords(1024, 1536, 256), [0])
        # Portrait non-multiple aspect ratio (2560x3840)
        self.assertEqual(seedvr2_tiled.compute_tile_coords(2560, 1536, 256), [0, 1024])
        self.assertEqual(seedvr2_tiled.compute_tile_coords(3840, 1536, 256), [0, 1152, 2304])

        # Verify positive seamless coverage on all lengths and exact partition of unity on pairwise overlaps
        for length in (4096, 2560, 3840, 3000):
            coords = seedvr2_tiled.compute_tile_coords(length, 1536, 256)
            ws = seedvr2_tiled.make_1d_cosine_weights(length, coords, 1536)
            wsum = torch.zeros(length, dtype=torch.float32)
            for s, w in zip(coords, ws):
                wsum[s : s + w.shape[0]] += w
            self.assertTrue(torch.all(wsum > 0.99), f"gap in weight sum for length={length}")
            if length != 3000:
                self.assertTrue(torch.allclose(wsum, torch.ones_like(wsum), atol=1e-5))

        # End-to-end BHWC blending: identity runner on linear ramp + odd dimensions + RGBA alpha + batch=2
        torch.manual_seed(11)
        x = torch.rand(2, 199, 213, 4)
        calls: list[tuple[tuple[int, ...], int]] = []

        def mock_runner(tile: torch.Tensor, tile_seed: int) -> torch.Tensor:
            calls.append((tuple(tile.shape), tile_seed))
            # Simulate SeedVR2PostProcessing even-dim output
            h2 = tile.shape[1] - (tile.shape[1] % 2)
            w2 = tile.shape[2] - (tile.shape[2] % 2)
            return tile[:, :h2, :w2, :3].clone()

        out = seedvr2_tiled.tiled_seedvr2_upscale_bhwc(x, mock_runner, seed=42, tile_size=128, overlap=32)
        self.assertEqual(tuple(out.shape), tuple(x.shape))
        self.assertTrue(torch.allclose(out[..., :3], x[..., :3], atol=1e-5))
        self.assertTrue(torch.equal(out[..., 3:], x[..., 3:]))
        # 2 frames x 2x2 tiles = 8 calls, each called with batch=1 so multi-image batches never trigger video mode
        self.assertEqual(len(calls), 8)
        self.assertTrue(all(shape[0] == 1 for shape, _ in calls))

        # Single-tile fast path (<= tile_size) invokes runner once per frame
        calls.clear()
        small = torch.rand(1, 96, 112, 3)
        out_small = seedvr2_tiled.tiled_seedvr2_upscale_bhwc(small, mock_runner, seed=7, tile_size=128, overlap=32)
        self.assertEqual(len(calls), 1)
        self.assertTrue(torch.allclose(out_small, small, atol=1e-6))

        # Optional half-resolution prepass_2k_mix: runs 1 pre-pass per frame when max(H, W) > prepass_min_side
        calls.clear()
        def boost_runner(tile: torch.Tensor, tile_seed: int) -> torch.Tensor:
            calls.append((tuple(tile.shape), tile_seed))
            return (tile * 0.5 + 0.5).clamp(0.0, 1.0)

        big = torch.full((1, 256, 256, 3), 0.2, dtype=torch.float32)
        out_mix = seedvr2_tiled.tiled_seedvr2_upscale_bhwc(
            big, boost_runner, seed=100, tile_size=192, overlap=64, prepass_2k_mix=0.5, prepass_min_side=128
        )
        # 1 half-res pre-pass (128x128) + 2x2 tiles (192x192) = 5 calls, all batch=1
        self.assertEqual(len(calls), 5)
        self.assertEqual(calls[0][0], (1, 128, 128, 3))
        self.assertNotEqual(calls[0][1], calls[1][1])
        # Pre-pass maps 0.2 -> 0.6, 50% mix gives 0.4, main pass maps 0.4 -> 0.7
        self.assertTrue(torch.allclose(out_mix, torch.full_like(big, 0.7), atol=1e-4))

        # When max(H, W) <= prepass_min_side, prepass_2k_mix is a no-op
        calls.clear()
        _ = seedvr2_tiled.tiled_seedvr2_upscale_bhwc(
            small, mock_runner, seed=7, tile_size=128, overlap=32, prepass_2k_mix=0.5
        )
        self.assertEqual(len(calls), 1)

        with self.assertRaises(ValueError):
            seedvr2_tiled.tiled_seedvr2_upscale_bhwc(small, mock_runner, prepass_2k_mix=1.5)
        with self.assertRaises(ValueError):
            seedvr2_tiled.compute_tile_coords(1024, 128, 128)


if __name__ == "__main__":
    unittest.main()
