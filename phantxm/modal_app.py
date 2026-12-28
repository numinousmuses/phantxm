"""Modal H100 / H200 / CPU-Builder runner for phantxm Dense & MoE benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
import time

import modal

APP_NAME = "phantxm-h100"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("phantxm-cache", create_if_missing=True)
_REPO_ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12"
    )
    .apt_install("git", "ninja-build", "build-essential", "curl")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y"
    )
    .env({"PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
    .pip_install(
        "torch>=2.5",
        "transformers>=4.57.0",
        "safetensors>=0.4",
        "huggingface-hub>=0.27",
        "accelerate>=1.0",
        "numpy>=1.26",
        "click>=8.1",
        "rich>=13.7",
        "websockets>=13.0",
        "fastapi>=0.115",
        "uvicorn[standard]>=0.32",
        "maturin>=1.7",
        "pytest>=8.0",
        "flash-linear-attention",
    )
    .add_local_dir(
        str(_REPO_ROOT / "rust_crypto"),
        remote_path="/root/phantxm_src/rust_crypto",
        copy=True,
        ignore=["target/**", "**/target/**"],
    )
    .run_commands(
        "cd /root/phantxm_src/rust_crypto && maturin build --release -o /tmp/wheels && pip install --force-reinstall /tmp/wheels/*.whl",
    )
    .add_local_file(
        str(_REPO_ROOT / "pyproject.toml"),
        remote_path="/root/phantxm_src/pyproject.toml",
        copy=True,
    )
    .add_local_file(
        str(_REPO_ROOT / "README.md"),
        remote_path="/root/phantxm_src/README.md",
        copy=True,
    )
    .add_local_file(
        str(_REPO_ROOT / "LICENSE"),
        remote_path="/root/phantxm_src/LICENSE",
        copy=True,
    )
    .add_local_dir(
        str(_REPO_ROOT / "phantxm"),
        remote_path="/root/phantxm_src/phantxm",
        copy=True,
        ignore=["**/__pycache__", "**/*.pyc", "**/*.so"],
    )
    .run_commands(
        "pip install --no-deps -e /root/phantxm_src",
    )
    .add_local_dir(
        str(_REPO_ROOT / "tests"),
        remote_path="/root/phantxm_src/tests",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)


def _setup_cuda_env() -> None:
    import os
    import torch

    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["TORCH_EXTENSIONS_DIR"] = "/vol/torch_ext"
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print(f"[ENV] torch={torch.__version__}, cuda={torch.version.cuda}, gpus={torch.cuda.device_count()}")


@app.function(
    image=image,
    cpu=8.0,
    memory=65536,
    timeout=2400,
    volumes={"/vol": vol},
)
def build_bundle_cpu(model_id: str, force: bool = False) -> dict:
    """Cheap CPU-only builder (~$0.20/hr!) to download & compile 8B–37B models onto /vol/bundles."""
    import os
    import shutil

    os.environ["HF_HOME"] = "/vol/hf_cache"
    from phantxm.compiler.builder import build_bundle

    safe_name = model_id.rstrip("/").split("/")[-1]
    bundle_dir = Path("/vol/bundles") / safe_name
    t0 = time.perf_counter()
    if force and bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    if not (bundle_dir / "manifest.json").exists():
        print(f"[CPU-BUILD] Compiling {model_id} -> {bundle_dir} ...")
        build_bundle(model_id, bundle_dir, include_lm_head=True)
        vol.commit()
    wall_s = time.perf_counter() - t0
    srv_mb = (bundle_dir / "server_weights.safetensors").stat().st_size / (1024 * 1024)
    cli_mb = (bundle_dir / "client_weights.safetensors").stat().st_size / (1024 * 1024)
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    res = {
        "model_id": model_id,
        "bundle_dir": str(bundle_dir),
        "server_mb": round(srv_mb, 1),
        "client_mb": round(cli_mb, 1),
        "num_linear_ops": len(manifest["plan"]["server_ops"]),
        "num_moe_ops": len(manifest["plan"].get("moe_ops", [])),
        "wall_s": round(wall_s, 1),
    }
    print(f"[CPU-BUILD DONE] {json.dumps(res)}")
    return res


@app.function(
    image=image,
    gpu="H100",
    timeout=900,
    volumes={"/vol": vol},
)
def verify_and_bench_2limb_1xh100(probe_drafters: bool = False) -> dict:
    """Verify bit-exact 2-limb 60-bit Packed60 + Half-Ring Zero-Swap CUDA kernels on 1x H100."""
    import numpy as np
    import torch

    _setup_cuda_env()
    from phantxm.compiler.splitter import LinearOpSpec
    from phantxm.crypto.bgv import BGVContext
    from phantxm.crypto.bsgs import get_half_mode, quantize_activation_int, quantize_weights_int8
    from phantxm.crypto.params import PARAMS_2LIMB
    from phantxm.cuda.engine import CUDABSGSEngine

    t_wall0 = time.perf_counter()
    ctx = BGVContext(PARAMS_2LIMB)
    p = ctx.params
    rng = np.random.default_rng(2026)
    sk = ctx.keygen(rng)
    t0 = time.perf_counter()
    gks = ctx.keygen_galois(sk, rng=rng)
    kg_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[2-LIMB 1x H100] Keygen: {kg_ms:.1f} ms | GK wire: {gks.wire_bytes()/(1024*1024):.2f} MB")

    shapes = [
        ("4B_in_proj", 12352, 2560),
        ("4B_out_proj", 2560, 4096),
        ("4B_gate_up", 18432, 2560),
        ("4B_down", 2560, 9216),
        ("9B_in_proj", 12352, 4096),
        ("9B_out_proj", 4096, 4096),
        ("9B_gate_up", 24576, 4096),
        ("9B_down", 4096, 12288),
        ("LFM2_conv_in", 6144, 2048),
        ("LFM2_conv_out", 2048, 2048),
        ("LFM2_moe32_gu", 32 * 3584, 2048),
        ("LFM2_moe32_dn", 2048, 32 * 1792),
    ]
    ops, weights = {}, {}
    for i, (name, M, K) in enumerate(shapes):
        W_fp = rng.normal(0.0, 0.02, size=(M, K)).astype(np.float32)
        W_q, _ = quantize_weights_int8(W_fp, bits=5)
        ops[i] = LinearOpSpec(i, name, [name], [name], [M], M, K, 0)
        weights[i] = W_q

    engine = CUDABSGSEngine(ops, weights, ctx, pre_ntt_budget_gb=60.0, use_half_ring=True)
    engine.register_session(1, gks)
    print(f"Engine pre_ntt={engine.pre_ntt_ops_count} ({engine.pre_ntt_gb:.2f} GB) | otf={engine.on_the_fly_ops_count}")

    res = {"keygen_ms": round(kg_ms, 1), "galois_keys_mb": round(gks.wire_bytes() / (1024 * 1024), 2), "shapes": {}}
    gk_b, gk_a = engine.session_gks[1]
    for i, (name, M, K) in enumerate(shapes):
        hm = get_half_mode(M, K, p.half_N)
        n_in = (K + p.N - 1) // p.N
        n_out = (M + p.N - 1) // p.N
        # Verify bit-exactness at B=1!
        X_fp = rng.normal(0.0, 1.0, size=(1, K)).astype(np.float32)
        xq, _ = quantize_activation_int(X_fp[0], bits=8)
        slots = np.zeros((n_in, p.N), dtype=np.int64)
        for ik in range(n_in):
            s0 = ik * p.N
            s1 = min(s0 + p.N, K)
            slots[ik, : s1 - s0] = xq[s0:s1]
            if hm == 1:
                slots[ik, p.half_N : p.half_N + (s1 - s0)] = xq[s0:s1]
        seeds, c0_np = ctx.encrypt_batch_arrays(sk, slots)
        y0_np, y1_np = engine.matmul_batch_seeded(1, i, 1, seeds, c0_np)
        dec = ctx.decrypt_batch_arrays(sk, y0_np, y1_np).reshape(n_out * p.N)
        if hm == 2:
            y_dec = dec[:M] + dec[p.half_N : p.half_N + M]
        else:
            y_dec = dec[:M]
        y_ref = weights[i].astype(np.int64) @ xq.astype(np.int64)
        np.testing.assert_array_equal(y_dec, y_ref)

        # Pure GPU timing for B=1 and B=8
        t_b = {}
        for B in (1, 8):
            c0_g = torch.randint(0, 1000, (B * n_in, p.num_q, p.N), dtype=torch.int32, device="cuda")
            c1_g = torch.randint(0, 1000, (B * n_in, p.num_q, p.N), dtype=torch.int32, device="cuda")
            for _ in range(2):
                engine._matmul_tensors(gk_b, gk_a, i, B, n_out, n_in, c0_g, c1_g)
            torch.cuda.synchronize()
            iters = 5
            tg0 = time.perf_counter()
            for _ in range(iters):
                engine._matmul_tensors(gk_b, gk_a, i, B, n_out, n_in, c0_g, c1_g)
            torch.cuda.synchronize()
            t_b[f"B{B}_ms"] = round((time.perf_counter() - tg0) * 1000.0 / iters, 3)
        res["shapes"][name] = {"hm": hm, **t_b}
        print(f"  {name:16s} (hm={hm}): B=1 {t_b['B1_ms']:6.2f} ms | B=8 {t_b['B8_ms']:6.2f} ms ({t_b['B8_ms']/8:.2f} ms/tok) [BIT-EXACT]")

    for tag in ("4B", "9B"):
        b1 = sum(res["shapes"][f"{tag}_{k}"]["B1_ms"] for k in ("in_proj", "out_proj", "gate_up", "down")) * 32
        b8 = sum(res["shapes"][f"{tag}_{k}"]["B8_ms"] for k in ("in_proj", "out_proj", "gate_up", "down")) * 32
        print(f"==> {tag} 2-Limb 1x H100 32L: B=1 {b1:.1f} ms ({1000/b1:.1f} tok/s) | B=8 {b8:.1f} ms ({8000/b8:.1f} tok/s)")

    if probe_drafters:
        del engine
        torch.cuda.empty_cache()
        from phantxm.bench_e2e import _load_text_causallm
        from phantxm.runtime.fast_draft import CUDAGraphDrafter
        res["drafters"] = {}
        for d_id in ("Qwen/Qwen3.5-0.8B", "LiquidAI/LFM2-1.2B"):
            dm = _load_text_causallm(d_id, device="cuda:0", dtype=torch.bfloat16)
            inp = torch.randint(10, 1000, (1, 24), device="cuda:0")
            # 1. Eager reference tokens (32 steps)
            out = dm(input_ids=inp, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            first_tok = int(torch.argmax(out.logits[0, -1]).item())
            ref_toks = []
            cur = torch.tensor([[first_tok]], device="cuda:0")
            for _ in range(32):
                out = dm(input_ids=cur, cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                nxt = int(torch.argmax(out.logits[0, -1]).item())
                ref_toks.append(nxt)
                cur = torch.tensor([[nxt]], device="cuda:0")
            # 2. CUDAGraphDrafter parity + speed!
            cg = CUDAGraphDrafter(dm, max_seq_len=1024, max_draft_k=32)
            cg.prefill(inp)
            cg_toks = cg.draft(first_tok, 32)
            exact_match = (cg_toks == ref_toks)
            first_diff = next((i for i, (a, b) in enumerate(zip(cg_toks, ref_toks)) if a != b), -1)
            # Timed 32 tokens (4 bursts of 8)
            cg.prefill(inp)
            torch.cuda.synchronize()
            td0 = time.perf_counter()
            tok = first_tok
            for _ in range(4):
                burst = cg.draft(tok, 8)
                tok = burst[-1]
            torch.cuda.synchronize()
            ms_per_tok = (time.perf_counter() - td0) * 1000.0 / 32.0
            res["drafters"][d_id] = {
                "ms_per_tok": round(ms_per_tok, 2),
                "tok_s": round(1000.0 / ms_per_tok, 1),
                "exact_match_32": exact_match,
                "first_diff": first_diff,
            }
            print(
                f"[CUDAGRAPH DRAFTER] {d_id}: {ms_per_tok:.2f} ms/tok ({1000.0/ms_per_tok:.1f} tok/s) | "
                f"exact_match_32={exact_match} (first_diff={first_diff})"
            )
            del cg, dm, cache
            torch.cuda.empty_cache()

    vol.commit()
    wall_s = time.perf_counter() - t_wall0
    res["wall_s"] = round(wall_s, 1)
    return res


@app.function(
    image=image,
    gpu="H100",
    timeout=900,
    volumes={"/vol": vol},
)
def verify_and_bench_cheetah_1xh100() -> dict:
    """Verify bit-exact Cheetah Coeff-Packed RLWE + FP64 Tensor Core CRT-MAC and benchmark vs BSGS!"""
    import numpy as np
    import torch

    _setup_cuda_env()
    from phantxm.compiler.splitter import LinearOpSpec
    from phantxm.crypto.bgv import BGVContext
    from phantxm.crypto.bsgs import quantize_weights_int8
    from phantxm.crypto.params import PARAMS_2LIMB
    from phantxm.cuda.cheetah_engine import CheetahClientCrypto, MultiGPUCheetahEngine, select_cheetah_tile

    t_wall0 = time.perf_counter()
    ctx = BGVContext(PARAMS_2LIMB)
    p = ctx.params
    rng = np.random.default_rng(2026)
    sk = ctx.keygen(rng)
    cli = CheetahClientCrypto(ctx, sk, device="cuda:0")

    shapes = [
        ("4B_in_proj", 12352, 2560, 0, 0),
        ("4B_out_proj", 2560, 4096, 0, 0),
        ("4B_gate_up", 18432, 2560, 0, 0),
        ("4B_down", 2560, 9216, 0, 0),
        ("9B_in_proj", 12352, 4096, 0, 0),
        ("9B_out_proj", 4096, 4096, 0, 0),
        ("9B_gate_up", 24576, 4096, 0, 0),
        ("9B_down", 4096, 12288, 0, 0),
        ("LFM2_conv_in", 6144, 2048, 0, 0),
        ("LFM2_conv_out", 2048, 2048, 0, 0),
        ("LFM2_moe32_gu", 32 * 3584, 2048, 3584, 0),
        ("LFM2_moe32_dn", 2048, 32 * 1792, 0, 1792),
        ("Q36_moe_gu_8E", 8 * 1024, 2048, 1024, 0),
        ("Q36_moe_dn_8E", 2048, 8 * 512, 0, 512),
        ("Q36_moe_gu_32E", 32 * 1024, 2048, 1024, 0),
        ("Q36_moe_dn_32E", 2048, 32 * 512, 0, 512),
        ("Q36_moe_gu_256E", 256 * 1024, 2048, 1024, 0),
        ("Q36_moe_dn_256E", 2048, 256 * 512, 0, 512),
        ("Muse_gate_up", 39936, 6656, 0, 0),
        ("Muse_down", 6656, 19968, 0, 0),
    ]

    res = {"shapes": {}, "tensorcore_fp64": {}}
    ext = cli.ext
    psi_br = cli.psi_br_q
    psi_br_s = cli.psi_br_shoup_q

    for name, M, K, am, ak in shapes:
        h_w, w_w = select_cheetah_tile(M, K, p.N, align_m=am, align_k=ak)
        n_r = (M + h_w - 1) // h_w
        n_c = (K + w_w - 1) // w_w
        W_fp = rng.normal(0.0, 0.02, size=(M, K)).astype(np.float32)
        bits = 6 if K <= 4096 else (5 if K <= 12288 else 4)
        W_q, _ = quantize_weights_int8(W_fp, bits=bits)
        W_gpu = torch.from_numpy(np.ascontiguousarray(W_q)).to("cuda:0")
        w_p60 = ext.lift_weights_packed60(W_gpu, h_w, w_w, psi_br, psi_br_s)
        del W_gpu

        # 1. Verify BIT-EXACT integer parity at B=1 (using integer inputs in [-127, 127] and unit scales!)
        x_int = rng.integers(-127, 128, size=(1, K)).astype(np.int32)
        x_int[0, 0] = 127  # ensures max_abs == 127 -> x_scale == 1.0 exactly!
        x_gpu = torch.from_numpy(x_int.astype(np.float32)).to("cuda:0")
        w_ones = torch.ones((M,), dtype=torch.float32, device="cuda:0")

        seeds, c0, c1, x_sc = cli.encrypt_gpu(x_gpu, act_bits=8, w_w=w_w, return_c1=True)
        y0, y1 = ext.server_forward_packed60(w_p60, c0, c1, None, 1, n_r, n_c, None, None, n_c)
        y_dec = cli.decrypt_rescale_gpu(y0, y1, x_sc, w_ones, 1, M, h_w, w_w).cpu().numpy()[0]
        y_ref = (W_q.astype(np.int64) @ x_int[0].astype(np.int64)).astype(np.float32)
        np.testing.assert_array_equal(y_dec, y_ref)

        # 2. Time server-only AND full E2E (enc + srv + dec) at B=1 and B=8!
        t_rec = {"h_w": h_w, "w_w": w_w, "n_r": n_r, "n_c": n_c, "w_mb": round(w_p60.nbytes / (1024 * 1024), 1)}
        for B in (1, 8):
            xb = torch.randn((B, K), dtype=torch.float32, device="cuda:0")
            # Warmup
            for _ in range(2):
                _, c0b, c1b, xsb = cli.encrypt_gpu(xb, act_bits=8, w_w=w_w, return_c1=True)
                y0b, y1b = ext.server_forward_packed60(w_p60, c0b, c1b, None, B, n_r, n_c, None, None, n_c)
                _ = cli.decrypt_rescale_gpu(y0b, y1b, xsb, w_ones, B, M, h_w, w_w)
            torch.cuda.synchronize()
            iters = 5
            t0 = time.perf_counter()
            for _ in range(iters):
                y0b, y1b = ext.server_forward_packed60(w_p60, c0b, c1b, None, B, n_r, n_c, None, None, n_c)
            torch.cuda.synchronize()
            srv_ms = (time.perf_counter() - t0) * 1000.0 / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                _, c0b, c1b, xsb = cli.encrypt_gpu(xb, act_bits=8, w_w=w_w, return_c1=True)
                y0b, y1b = ext.server_forward_packed60(w_p60, c0b, c1b, None, B, n_r, n_c, None, None, n_c)
                _ = cli.decrypt_rescale_gpu(y0b, y1b, xsb, w_ones, B, M, h_w, w_w)
            torch.cuda.synchronize()
            e2e_ms = (time.perf_counter() - t0) * 1000.0 / iters
            t_rec[f"B{B}_srv_ms"] = round(srv_ms, 3)
            t_rec[f"B{B}_e2e_ms"] = round(e2e_ms, 3)

        # 3. On a representative shape (9B_gate_up or LFM2_conv_in), ALSO verify & time FP64 Tensor Core CRT-MAC!
        if name in ("4B_in_proj", "9B_out_proj", "Q36_moe_gu_8E"):
            w_lo, w_hi, w_sum = ext.unpack_w_fp64(w_p60)
            y0_tc, y1_tc = ext.server_forward_tc_fp64(w_lo, w_hi, w_sum, c0, c1, 1, n_r, n_c)
            y_dec_tc = cli.decrypt_rescale_gpu(y0_tc, y1_tc, x_sc, w_ones, 1, M, h_w, w_w).cpu().numpy()[0]
            np.testing.assert_array_equal(y_dec_tc, y_ref)
            tc_times = {}
            for B in (1, 8, 16, 32):
                xb = torch.randn((B, K), dtype=torch.float32, device="cuda:0")
                _, c0b, c1b, _ = cli.encrypt_gpu(xb, act_bits=8, w_w=w_w, return_c1=True)
                for _ in range(2):
                    ext.server_forward_packed60(w_p60, c0b, c1b, None, B, n_r, n_c, None, None, n_c)
                    ext.server_forward_tc_fp64(w_lo, w_hi, w_sum, c0b, c1b, B, n_r, n_c)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(5):
                    ext.server_forward_packed60(w_p60, c0b, c1b, None, B, n_r, n_c, None, None, n_c)
                torch.cuda.synchronize()
                p60_ms = (time.perf_counter() - t0) * 1000.0 / 5
                t0 = time.perf_counter()
                for _ in range(5):
                    ext.server_forward_tc_fp64(w_lo, w_hi, w_sum, c0b, c1b, B, n_r, n_c)
                torch.cuda.synchronize()
                tc_ms = (time.perf_counter() - t0) * 1000.0 / 5
                tc_times[f"B{B}"] = {"packed60_ms": round(p60_ms, 3), "tc_fp64_ms": round(tc_ms, 3)}
            res["tensorcore_fp64"][name] = tc_times
            print(f"  [TC-FP64 BIT-EXACT] {name}: {tc_times}")
            del w_lo, w_hi, w_sum

        del w_p60
        torch.cuda.empty_cache()
        res["shapes"][name] = t_rec
        print(
            f"  {name:16s} ({h_w:3d}x{w_w:3d}, {n_r:3d}x{n_c:3d}, {t_rec['w_mb']:6.1f}MB): "
            f"B=1 srv={t_rec['B1_srv_ms']:5.2f}ms e2e={t_rec['B1_e2e_ms']:5.2f}ms | "
            f"B=8 srv={t_rec['B8_srv_ms']:5.2f}ms e2e={t_rec['B8_e2e_ms']:5.2f}ms [BIT-EXACT]"
        )

    for tag in ("4B", "9B"):
        s1 = sum(res["shapes"][f"{tag}_{k}"]["B1_srv_ms"] for k in ("in_proj", "out_proj", "gate_up", "down")) * 32
        e1 = sum(res["shapes"][f"{tag}_{k}"]["B1_e2e_ms"] for k in ("in_proj", "out_proj", "gate_up", "down")) * 32
        s8 = sum(res["shapes"][f"{tag}_{k}"]["B8_srv_ms"] for k in ("in_proj", "out_proj", "gate_up", "down")) * 32
        e8 = sum(res["shapes"][f"{tag}_{k}"]["B8_e2e_ms"] for k in ("in_proj", "out_proj", "gate_up", "down")) * 32
        print(
            f"==> CHEETAH {tag} 1x H100 32L: "
            f"B=1 srv={s1:.1f}ms ({1000/s1:.1f} tok/s) e2e={e1:.1f}ms ({1000/e1:.1f} tok/s) | "
            f"B=8 srv={s8:.1f}ms ({8000/s8:.1f} tok/s) e2e={e8:.1f}ms ({8000/e8:.1f} tok/s)"
        )

    vol.commit()
    wall_s = time.perf_counter() - t_wall0
    res["wall_s"] = round(wall_s, 1)
    return res


@app.function(
    image=image,
    gpu="H100",
    timeout=1200,
    volumes={"/vol": vol},
)
def bench_e2e_1xh100(
    model_id: str = "Qwen/Qwen3.5-4B",
    draft_model_id: str = "",
    prompt: str = "Explain how fully homomorphic encryption protects user privacy in two concise sentences.",
    max_new_tokens: int = 48,
    draft_k: int = 6,
    local_lm_head: bool = False,
    preset: str = "2limb",
    weight_bits: int = 0,
    direct_gpu: bool = True,
    moe_mode: str = "all",
    decoy_pool: int = 32,
    run_plaintext_ref: bool = False,
) -> dict:
    _setup_cuda_env()
    from phantxm.bench_e2e import run_model_e2e_benchmark

    t0 = time.perf_counter()
    res = run_model_e2e_benchmark(
        model_id=model_id,
        bundle_root="/vol/bundles",
        draft_model_id=draft_model_id if draft_model_id else None,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        draft_k=draft_k,
        local_lm_head=local_lm_head,
        preset=preset,
        weight_bits=weight_bits if weight_bits > 0 else None,
        direct_gpu=direct_gpu,
        num_gpus=1,
        moe_mode=moe_mode,
        decoy_pool=decoy_pool,
        run_plaintext_ref=run_plaintext_ref,
        on_build_complete=vol.commit,
    )
    vol.commit()
    wall_s = time.perf_counter() - t0
    res["wall_s"] = round(wall_s, 2)
    return res


@app.function(
    image=image,
    gpu="H100:2",
    timeout=1200,
    volumes={"/vol": vol},
)
def bench_e2e_2xh100(
    model_id: str = "Qwen/Qwen3.5-4B",
    draft_model_id: str = "",
    prompt: str = "Explain how fully homomorphic encryption protects user privacy in two concise sentences.",
    max_new_tokens: int = 48,
    draft_k: int = 6,
    local_lm_head: bool = False,
    preset: str = "2limb",
    weight_bits: int = 0,
    direct_gpu: bool = True,
    moe_mode: str = "all",
    decoy_pool: int = 32,
    run_plaintext_ref: bool = False,
    parallel_mode: str = "tp",
    act_bits: int = 0,
) -> dict:
    """2x NVIDIA H100 (160 GB HBM3, 6.7 TB/s) multi-GPU encrypted E2E benchmark."""
    _setup_cuda_env()
    from phantxm.bench_e2e import run_model_e2e_benchmark

    t0 = time.perf_counter()
    res = run_model_e2e_benchmark(
        model_id=model_id,
        bundle_root="/vol/bundles",
        draft_model_id=draft_model_id if draft_model_id else None,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        draft_k=draft_k,
        local_lm_head=local_lm_head,
        preset=preset,
        weight_bits=weight_bits if weight_bits > 0 else None,
        act_bits=act_bits if act_bits > 0 else None,
        direct_gpu=direct_gpu,
        num_gpus=2,
        cache_lm_head=(parallel_mode != "dp"),
        moe_mode=moe_mode,
        decoy_pool=decoy_pool,
        run_plaintext_ref=run_plaintext_ref,
        parallel_mode=parallel_mode,
        on_build_complete=vol.commit,
    )
    vol.commit()
    wall_s = time.perf_counter() - t0
    res["wall_s"] = round(wall_s, 2)
    return res


@app.function(
    image=image,
    gpu="H200",
    timeout=1200,
    volumes={"/vol": vol},
)
def bench_e2e_1xh200(
    model_id: str = "LiquidAI/LFM2-8B-A1B",
    draft_model_id: str = "",
    prompt: str = "Explain how fully homomorphic encryption protects user privacy in two concise sentences.",
    max_new_tokens: int = 48,
    draft_k: int = 6,
    local_lm_head: bool = False,
    preset: str = "2limb",
    weight_bits: int = 0,
    direct_gpu: bool = True,
    moe_mode: str = "all",
    decoy_pool: int = 32,
    run_plaintext_ref: bool = False,
) -> dict:
    """1x NVIDIA H200 (141 GB HBM3e, 4.8 TB/s) encrypted E2E benchmark for Dense & MoE models."""
    _setup_cuda_env()
    from phantxm.bench_e2e import run_model_e2e_benchmark

    t0 = time.perf_counter()
    res = run_model_e2e_benchmark(
        model_id=model_id,
        bundle_root="/vol/bundles",
        draft_model_id=draft_model_id if draft_model_id else None,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        draft_k=draft_k,
        local_lm_head=local_lm_head,
        preset=preset,
        weight_bits=weight_bits if weight_bits > 0 else None,
        direct_gpu=direct_gpu,
        num_gpus=1,
        cache_lm_head=True,
        moe_mode=moe_mode,
        decoy_pool=decoy_pool,
        run_plaintext_ref=run_plaintext_ref,
        on_build_complete=vol.commit,
    )
    vol.commit()
    wall_s = time.perf_counter() - t0
    res["wall_s"] = round(wall_s, 2)
    return res


@app.function(
    image=image,
    gpu="H200:2",
    timeout=1500,
    volumes={"/vol": vol},
)
def bench_e2e_2xh200(
    model_id: str = "Qwen/Qwen3.6-35B-A3B",
    draft_model_id: str = "",
    prompt: str = "Explain how fully homomorphic encryption protects user privacy in two concise sentences.",
    max_new_tokens: int = 48,
    draft_k: int = 6,
    local_lm_head: bool = False,
    preset: str = "2limb",
    weight_bits: int = 0,
    direct_gpu: bool = True,
    moe_mode: str = "all",
    decoy_pool: int = 32,
    run_plaintext_ref: bool = False,
) -> dict:
    """2x NVIDIA H200 (282 GB HBM3e, 9.6 TB/s) tensor-parallel encrypted E2E benchmark."""
    _setup_cuda_env()
    from phantxm.bench_e2e import run_model_e2e_benchmark

    t0 = time.perf_counter()
    res = run_model_e2e_benchmark(
        model_id=model_id,
        bundle_root="/vol/bundles",
        draft_model_id=draft_model_id if draft_model_id else None,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        draft_k=draft_k,
        local_lm_head=local_lm_head,
        preset=preset,
        weight_bits=weight_bits if weight_bits > 0 else None,
        direct_gpu=direct_gpu,
        num_gpus=2,
        cache_lm_head=True,
        moe_mode=moe_mode,
        decoy_pool=decoy_pool,
        run_plaintext_ref=run_plaintext_ref,
        on_build_complete=vol.commit,
    )
    vol.commit()
    wall_s = time.perf_counter() - t0
    res["wall_s"] = round(wall_s, 2)
    return res


@app.function(
    image=image,
    gpu="H100:4",
    timeout=1200,
    volumes={"/vol": vol},
)
def bench_e2e_4xh100(
    model_id: str = "Qwen/Qwen3.5-9B",
    draft_model_id: str = "",
    prompt: str = "Explain how fully homomorphic encryption protects user privacy in two concise sentences.",
    max_new_tokens: int = 48,
    draft_k: int = 6,
    local_lm_head: bool = False,
    preset: str = "2limb",
    weight_bits: int = 0,
    direct_gpu: bool = True,
    moe_mode: str = "all",
    decoy_pool: int = 32,
    run_plaintext_ref: bool = False,
    parallel_mode: str = "tp",
    act_bits: int = 0,
) -> dict:
    """4x NVIDIA H100 (320 GB HBM3, 13.4 TB/s) multi-GPU encrypted E2E benchmark."""
    _setup_cuda_env()
    from phantxm.bench_e2e import run_model_e2e_benchmark

    t0 = time.perf_counter()
    res = run_model_e2e_benchmark(
        model_id=model_id,
        bundle_root="/vol/bundles",
        draft_model_id=draft_model_id if draft_model_id else None,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        draft_k=draft_k,
        local_lm_head=local_lm_head,
        preset=preset,
        weight_bits=weight_bits if weight_bits > 0 else None,
        act_bits=act_bits if act_bits > 0 else None,
        direct_gpu=direct_gpu,
        num_gpus=4,
        cache_lm_head=(parallel_mode != "dp"),
        moe_mode=moe_mode,
        decoy_pool=decoy_pool,
        run_plaintext_ref=run_plaintext_ref,
        parallel_mode=parallel_mode,
        on_build_complete=vol.commit,
    )
    vol.commit()
    wall_s = time.perf_counter() - t0
    res["wall_s"] = round(wall_s, 2)
    return res


def _run_suite_impl(configs_json: str, label: str, default_gpus: int) -> dict:
    import gc
    import torch

    _setup_cuda_env()
    from phantxm.bench_e2e import run_model_e2e_benchmark

    configs = json.loads(configs_json)
    t_wall0 = time.perf_counter()
    results = {}
    for cfg in configs:
        tag = cfg["tag"]
        print(f"\n{'='*72}\n[SUITE {label}] Starting {tag}: {json.dumps(cfg)}\n{'='*72}")
        t0 = time.perf_counter()
        try:
            res = run_model_e2e_benchmark(
                model_id=cfg["model_id"],
                bundle_root="/vol/bundles",
                draft_model_id=cfg.get("draft_model_id") or None,
                prompt=cfg.get("prompt", "Explain how fully homomorphic encryption protects user privacy in two concise sentences."),
                max_new_tokens=cfg.get("max_new_tokens", 64),
                draft_k=cfg.get("draft_k", 5),
                local_lm_head=cfg.get("local_lm_head", False),
                preset=cfg.get("preset", "2limb"),
                weight_bits=cfg.get("weight_bits") or None,
                act_bits=cfg.get("act_bits") or None,
                direct_gpu=cfg.get("direct_gpu", True),
                num_gpus=cfg.get("num_gpus", default_gpus),
                cache_lm_head=cfg.get("cache_lm_head", cfg.get("parallel_mode", "tp") != "dp"),
                moe_mode=cfg.get("moe_mode", "all"),
                decoy_pool=cfg.get("decoy_pool", 32),
                run_plaintext_ref=cfg.get("run_plaintext_ref", False),
                parallel_mode=cfg.get("parallel_mode", "tp"),
                bench_prefix_cache=cfg.get("bench_prefix_cache", False),
                bench_batch_sizes=cfg.get("bench_batch_sizes", False),
                scheme=cfg.get("scheme", "bsgs"),
                on_build_complete=vol.commit,
            )
            res["elapsed_s"] = round(time.perf_counter() - t0, 1)
            results[tag] = res
        except Exception as e:
            import traceback
            traceback.print_exc()
            results[tag] = {"error": str(e), "elapsed_s": round(time.perf_counter() - t0, 1)}
        gc.collect()
        for r in range(torch.cuda.device_count()):
            with torch.cuda.device(r):
                torch.cuda.empty_cache()

    vol.commit()
    wall_s = time.perf_counter() - t_wall0
    return {"wall_s": round(wall_s, 1), "results": results}


@app.function(
    image=image,
    gpu="H100!",
    timeout=1800,
    volumes={"/vol": vol},
)
def bench_suite_1xh100(configs_json: str) -> dict:
    """Run multiple benchmark configs sequentially on ONE 1x H100 (80 GB HBM3, 3.35 TB/s) allocation."""
    return _run_suite_impl(configs_json, "1x H100", 1)


@app.function(
    image=image,
    gpu="H100:2",
    timeout=2400,
    volumes={"/vol": vol},
)
def bench_suite_2xh100(configs_json: str) -> dict:
    """Run multiple benchmark configs sequentially on ONE 2x H100 (160 GB HBM3, 6.7 TB/s) allocation."""
    return _run_suite_impl(configs_json, "2x H100", 2)


@app.function(
    image=image,
    gpu="H100:4",
    timeout=2400,
    volumes={"/vol": vol},
)
def bench_suite_4xh100(configs_json: str) -> dict:
    """Run multiple benchmark configs sequentially on ONE 4x H100 allocation."""
    return _run_suite_impl(configs_json, "4x H100", 4)


@app.function(
    image=image,
    gpu="H200",
    timeout=1800,
    volumes={"/vol": vol},
)
def bench_suite_1xh200(configs_json: str) -> dict:
    """Run multiple benchmark configs sequentially on ONE 1x H200 (141 GB HBM3e, 4.8 TB/s) allocation."""
    return _run_suite_impl(configs_json, "1x H200", 1)


@app.function(
    image=image,
    gpu="H200:2",
    timeout=2400,
    volumes={"/vol": vol},
)
def bench_suite_2xh200(configs_json: str) -> dict:
    """Run multiple benchmark configs sequentially on ONE 2x H200 (282 GB HBM3e, 9.6 TB/s) allocation."""
    return _run_suite_impl(configs_json, "2x H200", 2)


@app.function(
    image=image,
    gpu="H200:4",
    timeout=2400,
    volumes={"/vol": vol},
)
def bench_suite_4xh200(configs_json: str) -> dict:
    """Run multiple benchmark configs sequentially on ONE 4x H200 (564 GB HBM3e, 19.2 TB/s) allocation."""
    return _run_suite_impl(configs_json, "4x H200", 4)


@app.function(
    image=image,
    gpu="H100",
    timeout=2400,
    volumes={"/vol": vol},
)
def bench_paper_1xh100() -> dict:
    """Run paper-grade PPL/logit parity, BGV 1-limb downlink modswitch, and WAN speculative benchmarks."""
    import gc
    import torch

    _setup_cuda_env()
    from phantxm.bench_paper import (
        bench_live_two_process_websocket,
        bench_non_colocated_wan_speculative,
        eval_perplexity_and_logit_parity,
        verify_bgv_modswitch_1limb,
    )

    t0 = time.perf_counter()
    ckpt_p = Path("/vol/paper_bench_latest.json")
    if ckpt_p.exists():
        res = json.loads(ckpt_p.read_text())
    else:
        res = {
            "modswitch_1limb": verify_bgv_modswitch_1limb(),
            "perplexity": {},
            "wan_speculative": {},
            "isolated_two_process_websocket": {},
        }
    print(f"[MODSWITCH 2->1 LIMB] {res['modswitch_1limb']}", flush=True)

    for mid, mode in [
        ("LiquidAI/LFM2-8B-A1B", "oblivious"),
        ("Qwen/Qwen3.5-4B", "oblivious"),
        ("Qwen/Qwen3.5-9B", "oblivious"),
        ("Qwen/Qwen3.6-35B-A3B", "routed"),
    ]:
        tag = mid.split("/")[-1]
        if tag in res.get("perplexity", {}):
            print(f"[SKIP CACHED PPL] {tag}: {res['perplexity'][tag]}", flush=True)
            continue
        res["perplexity"][tag] = eval_perplexity_and_logit_parity(
            mid, "/vol/bundles", scheme="cheetah", moe_mode=mode
        )
        ckpt_p.write_text(json.dumps(res, indent=2))
        vol.commit()
        gc.collect()
        torch.cuda.empty_cache()

    for mid, did, mode in [
        ("LiquidAI/LFM2-8B-A1B", "LiquidAI/LFM2-1.2B", "oblivious"),
        ("LiquidAI/LFM2-8B-A1B", "LiquidAI/LFM2-1.2B", "routed"),
        ("Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-0.8B", "oblivious"),
        ("Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.5-2B", "routed"),
    ]:
        tag = f"{mid.split('/')[-1]}_{mode}"
        if tag in res.get("wan_speculative", {}):
            print(f"[SKIP CACHED WAN] {tag}", flush=True)
            continue
        res["wan_speculative"][tag] = bench_non_colocated_wan_speculative(
            mid, did, "/vol/bundles", moe_mode=mode, draft_k_list=(6, 10, 14), max_new_tokens=72
        )
        ckpt_p.write_text(json.dumps(res, indent=2))
        vol.commit()
        gc.collect()
        torch.cuda.empty_cache()

    if not res.get("isolated_two_process_websocket"):
        res["isolated_two_process_websocket"] = bench_live_two_process_websocket(
            "LiquidAI/LFM2-8B-A1B", "LiquidAI/LFM2-1.2B", "/vol/bundles"
        )
        ckpt_p.write_text(json.dumps(res, indent=2))
        vol.commit()

    wall_s = time.perf_counter() - t0
    res["wall_s"] = round(wall_s, 1)
    return res


@app.function(
    image=image,
    gpu="H100",
    cpu=16.0,
    memory=65536,
    timeout=2400,
    volumes={"/vol": vol},
)
def bench_isolated_ws_1xh100() -> dict:
    """Run strictly isolated 16-core CPU client (`CUDA_VISIBLE_DEVICES=''`) <-> H100 uvicorn WebSocket suite."""
    import os
    import subprocess
    import sys

    _setup_cuda_env()
    print(f"[HOST] cpu_count={os.cpu_count()}", flush=True)
    from phantxm.bench_paper import bench_live_two_process_websocket, verify_bgv_modswitch_1limb

    t0 = time.perf_counter()
    res = {
        "modswitch_1limb": verify_bgv_modswitch_1limb(),
        "models": {},
    }
    for idx, (mid, did) in enumerate([
        ("LiquidAI/LFM2-8B-A1B", "LiquidAI/LFM2-1.2B"),
        ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-0.8B"),
    ]):
        tag = mid.split("/")[-1]
        res["models"][tag] = bench_live_two_process_websocket(
            mid, did, "/vol/bundles", port=18940 + idx
        )
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    vol.commit()
    return res


@app.function(
    image=image,
    gpu="H100",
    cpu=16.0,
    memory=65536,
    timeout=2400,
    volumes={"/vol": vol},
)
def bench_dense8b_1xh100() -> dict:
    """Complete 1x H100 benchmark for Dense 8B (Qwen/Qwen3-8B + Qwen/Qwen3-0.6B drafter):
    1) Cheetah v4 B=1 & B=8 E2E throughput + prefill + entropy
    2) Teacher-forced Perplexity & Logit Parity vs. BF16
    3) Non-colocated WAN Speculative (0.1, 1, 5, 10, 16, 20, 150 ms)
    4) Isolated 16-core CPU Client (`CUDA_VISIBLE_DEVICES=''`) <-> H100 live WebSocket (0.1..20 ms)
    """
    import gc
    import torch

    _setup_cuda_env()
    from phantxm.bench_e2e import run_model_e2e_benchmark
    from phantxm.bench_paper import (
        bench_live_two_process_websocket,
        bench_non_colocated_wan_speculative,
        eval_perplexity_and_logit_parity,
    )

    t0 = time.perf_counter()
    mid = "Qwen/Qwen3-8B"
    did = "Qwen/Qwen3-0.6B"

    print("[DENSE-8B 1/4] Running Cheetah v4 B=1 & B=8 E2E benchmark...", flush=True)
    e2e = run_model_e2e_benchmark(
        model_id=mid,
        bundle_root="/vol/bundles",
        max_new_tokens=64,
        preset="2limb",
        direct_gpu=True,
        num_gpus=1,
        cache_lm_head=True,
        bench_batch_sizes=True,
        scheme="cheetah",
        on_build_complete=vol.commit,
    )
    vol.commit()
    gc.collect()
    torch.cuda.empty_cache()

    print("[DENSE-8B 2/4] Running teacher-forced Perplexity & Logit Parity vs. BF16...", flush=True)
    ppl = eval_perplexity_and_logit_parity(mid, "/vol/bundles", scheme="cheetah", moe_mode="oblivious")
    gc.collect()
    torch.cuda.empty_cache()

    print("[DENSE-8B 3/4] Running non-colocated WAN speculative benchmark...", flush=True)
    wan = bench_non_colocated_wan_speculative(
        mid, did, "/vol/bundles", moe_mode="oblivious", draft_k_list=(6, 10), max_new_tokens=72
    )
    gc.collect()
    torch.cuda.empty_cache()

    print("[DENSE-8B 4/4] Running strictly isolated 16-core CPU client live WebSocket benchmark...", flush=True)
    iso_ws = bench_live_two_process_websocket(mid, did, "/vol/bundles", port=18955)
    vol.commit()

    return {
        "model_id": mid,
        "draft_model_id": did,
        "cheetah_1xh100": e2e,
        "perplexity": ppl,
        "wan_speculative": wan,
        "isolated_ws": iso_ws,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


@app.function(
    image=image,
    gpu="H100!:2",
    cpu=16.0,
    memory=131072,
    timeout=2400,
    volumes={"/vol": vol},
)
def bench_path_a_2xh100(run_ppl: bool = True) -> dict:
    """Path A: 2-Server Non-Colluding GPU FSS + INT8 Tensor-Core Ring64 on 2 physical H100s (1-RTT Client)."""
    import gc
    import torch

    _setup_cuda_env()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print(f"[PATH-A GPUs] {gpu_names}", flush=True)

    from phantxm.bench_paper import EVAL_PASSAGES
    from phantxm.fss_2pc.primitives import get_fss_cuda_ext
    from phantxm.fss_2pc.runtime import bench_path_a_isolated_2proc, eval_path_a_perplexity_and_parity

    t0 = time.perf_counter()
    get_fss_cuda_ext()

    # 1-second multi-GPU (cuda:0 + cuda:1) vs CPU bit-exact FSS kernel self-test!
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from phantxm.fss_2pc.runtime import FSSSinglePartyEngine, run_2party_lockstep_forward
    toy_cfg = Qwen3Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    )
    torch.manual_seed(123)
    toy_m = Qwen3ForCausalLM(toy_cfg).eval().to("cuda:0", dtype=torch.bfloat16)
    toy_ids = torch.tensor([[5, 19, 44, 71]], dtype=torch.long)
    with torch.no_grad():
        toy_ref = toy_m(input_ids=toy_ids.to("cuda:0"), use_cache=False).logits[0].float().cpu()
    te0 = FSSSinglePartyEngine(0, toy_m, torch.device("cuda:0"))
    te1 = FSSSinglePartyEngine(1, toy_m.to("cuda:1"), torch.device("cuda:1"))
    toy_fss, _ = run_2party_lockstep_forward(te0, te1, toy_ids, use_cache=False, seed=77)
    toy_cos = float(torch.nn.functional.cosine_similarity(toy_ref, toy_fss.cpu(), dim=-1).min().item())
    print(f"[PATH-A MULTI-GPU SELF-TEST] cuda:0 <-> cuda:1 min_cos_sim={toy_cos:.6f}", flush=True)
    assert toy_cos > 0.995, f"Multi-GPU FSS self-test failed: {toy_cos}"
    del toy_m, te0, te1, toy_fss
    gc.collect()
    torch.cuda.empty_cache()

    mid = "Qwen/Qwen3-8B"
    ppl = None
    if run_ppl:
        print("[PATH-A 1/2] Evaluating 255-token Perplexity & Logit Parity on unmodified Qwen/Qwen3-8B...", flush=True)
        ppl = eval_path_a_perplexity_and_parity(mid, EVAL_PASSAGES[0], dev0_str="cuda:0", dev1_str="cuda:1")
        print(f"[PATH-A PPL DONE] {json.dumps(ppl)}", flush=True)
        Path("/vol/path_a_ppl_qwen3_8b.json").write_text(json.dumps(ppl, indent=2))
        vol.commit()
        gc.collect()
        torch.cuda.empty_cache()
    elif Path("/vol/path_a_ppl_qwen3_8b.json").exists():
        ppl = json.loads(Path("/vol/path_a_ppl_qwen3_8b.json").read_text())

    print("[PATH-A 2/2] Running isolated 2-process TCP socket benchmark across cross-cloud fiber RTTs...", flush=True)
    iso = bench_path_a_isolated_2proc(mid, decode_steps=6, batch_b8_steps=1, port=19455)
    vol.commit()

    return {
        "path": "Path A: 2-Server Non-Colluding GPU FSS (1-RTT Client, Unmodified Qwen3-8B)",
        "gpus": gpu_names,
        "perplexity": ppl,
        "isolated_2proc_benchmark": iso,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


@app.function(
    image=image,
    gpu="H100!",
    cpu=12.0,
    memory=98304,
    timeout=2400,
    volumes={"/vol": vol},
)
def bench_path_b_1xh100() -> dict:
    """Path B: 1-Server Non-Interactive RNS-CKKS (N=65536, 2-Gen Keys, K=8 Slot EAGLE, Pure-Poly Distill) on 1x H100."""
    import torch

    _setup_cuda_env()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print(f"[PATH-B GPUs] {gpu_names}", flush=True)

    from phantxm.bench_paper import EVAL_PASSAGES
    from phantxm.ckks_1srv.ckks_engine import get_ckks_cuda_ext
    from phantxm.ckks_1srv.poly_distill import run_poly_self_distillation_and_bench_path_b

    t0 = time.perf_counter()
    get_ckks_cuda_ext()
    res = run_poly_self_distillation_and_bench_path_b(
        model_id="Qwen/Qwen3-8B",
        eval_passage=EVAL_PASSAGES[0],
        distill_steps=160,
        mtp_steps=120,
        device="cuda:0",
    )
    vol.commit()
    res["path"] = "Path B: 1-Server Non-Interactive RNS-CKKS + K=8 Empty-Slot EAGLE + Pure-Poly Distillation"
    res["gpus"] = gpu_names
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    return res


@app.function(
    image=image,
    gpu="H100",
    cpu=8.0,
    memory=49152,
    timeout=900,
    max_containers=1,
    volumes={"/vol": vol},
)
@modal.asgi_app()
def ws_qwen4b():
    """Ephemeral H100 encrypted linear WebSocket/HTTP server for live physical laptop benchmarks."""
    _setup_cuda_env()
    from phantxm.runtime.server import create_fastapi_app

    return create_fastapi_app(
        "/vol/bundles/Qwen3.5-4B",
        backend="cuda",
        preset="2limb",
        scheme="bsgs",
        downlink_modswitch=True,
        cache_lm_head=True,
        pre_ntt_budget_gb=68.0,
    )


@app.function(
    image=image,
    gpu="H100",
    cpu=8.0,
    timeout=1800,
    volumes={"/vol": vol},
)
def run_tests_1xh100(target: str = "tests/test_secure_sampling.py") -> dict:
    """Run pytest on an H100 so the CUDA tests, which skip on a machine without a GPU, execute."""
    import subprocess
    import sys

    _setup_cuda_env()
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", *target.split()],
        cwd="/root/phantxm_src",
        capture_output=True,
        text=True,
    )
    print(proc.stdout[-30000:])
    if proc.stderr.strip():
        print(proc.stderr[-5000:])
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return {
        "exit_code": proc.returncode,
        "summary": lines[-1] if lines else "",
        "wall_s": round(time.perf_counter() - t0, 1),
    }


@app.local_entrypoint()
def main(
    action: str = "bench_2limb",
    model_id: str = "Qwen/Qwen3.5-9B",
    draft_model_id: str = "",
    prompt: str = "Explain how fully homomorphic encryption protects user privacy in two concise sentences.",
    max_new_tokens: int = 48,
    draft_k: int = 6,
    local_lm_head: bool = False,
    preset: str = "2limb",
    weight_bits: int = 0,
    act_bits: int = 0,
    direct_gpu: bool = True,
    moe_mode: str = "all",
    decoy_pool: int = 32,
    run_plaintext_ref: bool = False,
    parallel_mode: str = "tp",
    force: bool = False,
    configs_json: str = "",
    test_target: str = "tests/test_secure_sampling.py",
):
    if action == "build_cpu":
        res = build_bundle_cpu.remote(model_id=model_id, force=force)
    elif action == "bench_2limb":
        res = verify_and_bench_2limb_1xh100.remote(probe_drafters=force)
    elif action == "bench_cheetah":
        res = verify_and_bench_cheetah_1xh100.remote()
    elif action == "bench_paper":
        res = bench_paper_1xh100.remote()
    elif action == "bench_isolated_ws":
        res = bench_isolated_ws_1xh100.remote()
    elif action == "bench_dense8b":
        res = bench_dense8b_1xh100.remote()
    elif action == "bench_path_a":
        res = bench_path_a_2xh100.remote(run_ppl=not force)
    elif action == "bench_path_b":
        res = bench_path_b_1xh100.remote()
    elif action == "test_gpu":
        res = run_tests_1xh100.remote(target=test_target)
    elif action == "suite_1x":
        res = bench_suite_1xh100.remote(configs_json=configs_json)
    elif action == "suite_2x":
        res = bench_suite_2xh100.remote(configs_json=configs_json)
    elif action == "suite_4x":
        res = bench_suite_4xh100.remote(configs_json=configs_json)
    elif action == "suite_1xh200":
        res = bench_suite_1xh200.remote(configs_json=configs_json)
    elif action == "suite_2xh200":
        res = bench_suite_2xh200.remote(configs_json=configs_json)
    elif action == "suite_4xh200":
        res = bench_suite_4xh200.remote(configs_json=configs_json)
    elif action == "bench_1x":
        res = bench_e2e_1xh100.remote(
            model_id=model_id, draft_model_id=draft_model_id, prompt=prompt,
            max_new_tokens=max_new_tokens, draft_k=draft_k, local_lm_head=local_lm_head,
            preset=preset, weight_bits=weight_bits, direct_gpu=direct_gpu,
            moe_mode=moe_mode, decoy_pool=decoy_pool, run_plaintext_ref=run_plaintext_ref,
        )
    elif action == "bench_2x":
        res = bench_e2e_2xh100.remote(
            model_id=model_id, draft_model_id=draft_model_id, prompt=prompt,
            max_new_tokens=max_new_tokens, draft_k=draft_k, local_lm_head=local_lm_head,
            preset=preset, weight_bits=weight_bits, direct_gpu=direct_gpu,
            moe_mode=moe_mode, decoy_pool=decoy_pool, run_plaintext_ref=run_plaintext_ref,
            parallel_mode=parallel_mode, act_bits=act_bits,
        )
    elif action == "bench_h200":
        res = bench_e2e_1xh200.remote(
            model_id=model_id, draft_model_id=draft_model_id, prompt=prompt,
            max_new_tokens=max_new_tokens, draft_k=draft_k, local_lm_head=local_lm_head,
            preset=preset, weight_bits=weight_bits, direct_gpu=direct_gpu,
            moe_mode=moe_mode, decoy_pool=decoy_pool, run_plaintext_ref=run_plaintext_ref,
        )
    elif action == "bench_2xh200":
        res = bench_e2e_2xh200.remote(
            model_id=model_id, draft_model_id=draft_model_id, prompt=prompt,
            max_new_tokens=max_new_tokens, draft_k=draft_k, local_lm_head=local_lm_head,
            preset=preset, weight_bits=weight_bits, direct_gpu=direct_gpu,
            moe_mode=moe_mode, decoy_pool=decoy_pool, run_plaintext_ref=run_plaintext_ref,
        )
    elif action == "bench_4x":
        res = bench_e2e_4xh100.remote(
            model_id=model_id, draft_model_id=draft_model_id, prompt=prompt,
            max_new_tokens=max_new_tokens, draft_k=draft_k, local_lm_head=local_lm_head,
            preset=preset, weight_bits=weight_bits, direct_gpu=direct_gpu,
            moe_mode=moe_mode, decoy_pool=decoy_pool, run_plaintext_ref=run_plaintext_ref,
            parallel_mode=parallel_mode, act_bits=act_bits,
        )
    else:
        raise ValueError(f"Unknown action: {action}")
    print(json.dumps(res, indent=2))
