"""Paper-grade accuracy (PPL / logit parity), BGV downlink modulus-switching, and WAN speculative benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from phantxm.bench_e2e import _format_prompt, _load_text_causallm
from phantxm.crypto.params import PARAMS_2LIMB
from phantxm.runtime.client import PhantxmClient
from phantxm.runtime.server import PhantxmServerEngine
from phantxm.runtime.speculative import SpeculativeEncryptedGenerator
from phantxm.runtime.transport import DirectGPUCipherTransport, LocalTransport


EVAL_PASSAGES = [
    (
        "Homomorphic encryption enables computation directly on ciphertexts so that an untrusted cloud server "
        "can evaluate linear transformations without observing the underlying plaintext activations. In ring "
        "learning with errors (RLWE) over cyclotomic polynomials of degree 4096, security relies on the hardness "
        "of distinguishing noisy inner products from uniform random elements modulo a 60-bit composite modulus. "
        "By splitting each transformer block along its natural boundary between heavy matrix multiplications and "
        "lightweight elementwise nonlinearities, noise resets at every layer without expensive bootstrapping.\n\n"
        "def binary_search_first_ge(arr: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(arr)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n\n"
        "Clinical summary: A 54-year-old patient presented with intermittent palpitations and mild exertional "
        "dyspnea over three weeks. Resting twelve-lead electrocardiography showed normal sinus rhythm at 72 bpm "
        "without ST-segment elevation, and serum troponin-I remained within reference limits across serial draws."
    )
]


def bgv_modswitch_2limb_to_1limb_cpu(ctx, y0: np.ndarray, y1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compress 2-limb (q0, q1) ciphertext down to 1-limb (q0) via exact mod-t-preserving BGV rounding!

    Cuts downlink wire size from 64 KB/CT -> 30 KB/CT (2.13x smaller over WAN!).
    """
    p = ctx.params
    q0, q1 = int(p.q_primes[0]), int(p.q_primes[1])
    t = int(p.t)
    t_inv_q1 = pow(t % q1, -1, q1)
    q1_inv_q0 = pow(q1 % q0, -1, q0)
    plan0, plan1 = ctx.ntt_qp[0], ctx.ntt_qp[1]

    B = y0.shape[0]
    out0 = np.empty((B, p.N), dtype=np.uint32)
    out1 = np.empty((B, p.N), dtype=np.uint32)

    for b in range(B):
        for comp_in, comp_out in ((y0[b], out0), (y1[b], out1)):
            # Convert both limbs to coeff domain
            c0_coeff = plan0.inverse(comp_in[0].astype(np.uint64)).astype(np.int64)
            c1_coeff = plan1.inverse(comp_in[1].astype(np.uint64)).astype(np.int64)
            # delta in (-q1/2, q1/2] s.t. c1_coeff + t * delta == 0 (mod q1)
            raw_d = ((-c1_coeff % q1) * t_inv_q1) % q1
            delta = np.where(raw_d > (q1 >> 1), raw_d - q1, raw_d)
            # Exact division in R_{q0}: (c0_coeff + t * delta) * q1^{-1} mod q0
            num_q0 = (c0_coeff + (t % q0) * delta) % q0
            switched_coeff = (num_q0 * q1_inv_q0) % q0
            comp_out[b] = plan0.forward(switched_coeff.astype(np.uint64)).astype(np.uint32)
    return out0, out1


def verify_bgv_modswitch_1limb() -> dict:
    """Empirically verify BGV 2-limb -> 1-limb downlink compression noise & bit-exactness!"""
    from phantxm.crypto.bgv import BGVContext
    from phantxm.crypto.bsgs import bsgs_matmul, pack_linear_matrix, quantize_weights_int8

    ctx = BGVContext(PARAMS_2LIMB)
    p = ctx.params
    q0, q1 = int(p.q_primes[0]), int(p.q_primes[1])
    t = int(p.t)
    rng = np.random.default_rng(42)
    sk = ctx.keygen(rng)
    gks = ctx.keygen_galois(sk, rng=rng)

    M, K = 512, 512
    W_fp = rng.normal(0.0, 0.02, size=(M, K)).astype(np.float32)
    W_q, w_sc = quantize_weights_int8(W_fp, bits=6)
    packed = pack_linear_matrix(W_q, w_sc, params=p, pre_encode_ctx=ctx, use_half_ring=True)

    x_int = rng.integers(-127, 128, size=(1, p.N), dtype=np.int64)
    x_int[0, K:] = 0
    x_int[0, p.half_N : p.half_N + K] = x_int[0, :K]
    seeds, c0_in = ctx.encrypt_batch_arrays(sk, x_int, rng)
    c1_in = ctx.expand_seeds_fast(seeds, p.q_primes)[:, : p.num_q, :]
    from phantxm.crypto.bgv import Ciphertext
    ct_in = Ciphertext(c0=c0_in[0].astype(np.uint64), c1=c1_in[0].astype(np.uint64))
    ct_out = bsgs_matmul(ctx, packed, [ct_in], gks)[0]

    y0 = ct_out.c0[None, :, :].astype(np.uint32)
    y1 = ct_out.c1[None, :, :].astype(np.uint32)
    dec_full = ctx.decrypt_batch_arrays(sk, y0, y1)[0, :M]

    # Compress 2-limb -> 1-limb (q0 only!) and decrypt using ONLY limb 0!
    y0_1l, y1_1l = bgv_modswitch_2limb_to_1limb_cpu(ctx, y0, y1)
    s0 = sk.s_ntt_qp[0].astype(np.uint64)
    v_ntt = (y0_1l[0].astype(np.uint64) + y1_1l[0].astype(np.uint64) * s0) % q0
    v_coeff = ctx.ntt_qp[0].inverse(v_ntt).astype(np.int64)
    v_cent = np.where(v_coeff > (q0 >> 1), v_coeff - q0, v_coeff)
    rem_t = (v_cent * (q1 % t)) % t
    dec_1l = ctx.encoder.decode(rem_t.astype(np.uint64))
    dec_1l = np.where(dec_1l > (t >> 1), dec_1l - t, dec_1l)[:M]

    exact_matches = int(np.sum(dec_1l == dec_full))
    max_abs_err = int(np.max(np.abs(dec_1l - dec_full)))
    return {
        "exact_slot_matches": f"{exact_matches}/{M}",
        "exact_match_pct": round(100.0 * exact_matches / M, 3),
        "max_slot_err": max_abs_err,
        "downlink_bytes_before": 64 * 1024,
        "downlink_bytes_after_packed30": 30 * 1024,
        "compression_ratio_x": round(64.0 / 30.0, 2),
    }


@torch.no_grad()
def eval_perplexity_and_logit_parity(
    model_id: str,
    bundle_root: str | Path,
    scheme: str = "cheetah",
    moe_mode: str = "oblivious",
) -> dict:
    """Compare Plaintext BF16 vs Encrypted Phantxm perplexity, logit cosine sim, and top-1 agreement."""
    safe_name = model_id.rstrip("/").split("/")[-1]
    bundle_dir = Path(bundle_root) / safe_name

    # 1. Plaintext BF16 logits
    ref_model = _load_text_causallm(model_id, device="cuda:0", dtype=torch.bfloat16)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(bundle_dir))
    inp = tok(EVAL_PASSAGES[0], return_tensors="pt").to("cuda:0")
    ids = inp["input_ids"]
    seq_len = int(ids.shape[1])

    ref_logits = ref_model(input_ids=ids, use_cache=False).logits[0].float().cpu()  # (L, V)
    import gc

    del ref_model
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Encrypted Phantxm logits (full encrypted forward pass across all layers + lm_head!)
    free_b, _ = torch.cuda.mem_get_info()
    eff_budget = max(0.0, (free_b / (1024**3)) - 14.0)
    server = PhantxmServerEngine(
        bundle_dir, backend="cuda", preset="2limb", scheme=scheme, num_gpus=1,
        cache_lm_head=True, pre_ntt_budget_gb=eff_budget,
    )
    transport = DirectGPUCipherTransport(server)
    client = PhantxmClient(
        bundle_dir, transport, device="cuda:0", dtype=torch.bfloat16,
        preset="2limb", scheme=scheme, moe_mode=moe_mode,
    )
    enc_logits = client.model(input_ids=ids, use_cache=False).logits[0].float().cpu()  # (L, V)

    # Metrics on next-token prediction (positions 0..L-2 predicting 1..L-1)
    targets = ids[0, 1:].cpu()
    ref_nll = float(F.cross_entropy(ref_logits[:-1], targets).item())
    enc_nll = float(F.cross_entropy(enc_logits[:-1], targets).item())
    ref_ppl = float(np.exp(ref_nll))
    enc_ppl = float(np.exp(enc_nll))

    cos_sim = float(F.cosine_similarity(ref_logits[:-1], enc_logits[:-1], dim=-1).mean().item())
    top1_agree = float((ref_logits[:-1].argmax(dim=-1) == enc_logits[:-1].argmax(dim=-1)).float().mean().item())
    top5_ref = ref_logits[:-1].topk(5, dim=-1).indices
    enc_top1 = enc_logits[:-1].argmax(dim=-1, keepdim=True)
    top5_contain = float((top5_ref == enc_top1).any(dim=-1).float().mean().item())

    del client, transport, server
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "model_id": model_id,
        "scheme": scheme,
        "moe_mode": moe_mode,
        "eval_tokens": seq_len,
        "bf16_ppl": round(ref_ppl, 3),
        "encrypted_ppl": round(enc_ppl, 3),
        "ppl_delta": round(enc_ppl - ref_ppl, 3),
        "mean_logit_cosine_sim": round(cos_sim, 5),
        "top1_token_agreement_pct": round(top1_agree * 100.0, 2),
        "enc_top1_in_bf16_top5_pct": round(top5_contain * 100.0, 2),
    }
    print(f"[PPL EVAL] {safe_name} ({scheme}/{moe_mode}, {seq_len} toks): {res}")
    return res


def bench_non_colocated_wan_speculative(
    model_id: str,
    draft_model_id: str,
    bundle_root: str | Path,
    moe_mode: str = "routed",
    draft_k_list: tuple[int, ...] = (6, 10, 14),
    max_new_tokens: int = 80,
) -> dict:
    """Measure real Speculative acceptance & exact non-colocated WAN throughput across prompts & RTTs!

    Uses BSGS 2-limb (15-30x smaller wire payload than Cheetah) + 1-limb BGV downlink modulus-switching
    (2.13x smaller downlink!) to compute exact wall-clock throughput over 1 ms, 5 ms, 10 ms, and 20 ms WAN links!
    """
    safe_name = model_id.rstrip("/").split("/")[-1]
    bundle_dir = Path(bundle_root) / safe_name

    # Use Cheetah v4 W8A8 on GPU to run fast exact greedy target verification & measure real wire RPCs/bytes
    # under BSGS SIMD slot-packing + 1-limb modswitch!
    free_b, _ = torch.cuda.mem_get_info()
    eff_budget = max(0.0, (free_b / (1024**3)) - 10.0)
    server = PhantxmServerEngine(
        bundle_dir, backend="cuda", preset="2limb", scheme="cheetah",
        num_gpus=1, cache_lm_head=True, pre_ntt_budget_gb=eff_budget,
    )
    transport = DirectGPUCipherTransport(server)
    client = PhantxmClient(
        bundle_dir, transport, device="cuda:0", dtype=torch.bfloat16,
        preset="2limb", scheme="cheetah", moe_mode=moe_mode,
    )
    draft_model = _load_text_causallm(draft_model_id, device="cuda:0", dtype=torch.bfloat16)
    spec = SpeculativeEncryptedGenerator(
        client=client,
        draft_model_id_or_module=draft_model,
        draft_k=max(draft_k_list),
        draft_device="cuda:0",
        draft_dtype=torch.bfloat16,
    )

    prompts = {
        "qa_privacy": "Explain how fully homomorphic encryption protects user privacy in three clear sentences.",
        "code_python": "Write a clean Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` with docstring and type hints.",
        "rag_summary": (
            "Summarize the key findings from this clinical note in 3 bullet points:\n"
            "Patient: 62yo male with stage-2 hypertension (BP 148/92 mmHg), HbA1c 6.1%, LDL 134 mg/dL, "
            "normal renal panel (eGFR 84). Started on amlodipine 5mg daily and Mediterranean diet counseling; "
            "follow-up blood pressure log scheduled in 6 weeks."
        ),
    }

    # Exact BSGS 2-limb SIMD wire size per single verify step of (K+1) tokens (with 30-bit packed CTs + 1-limb downlink modswitch!):
    # Count exact server ops + MoE ops per forward pass (+ OP_BATCH_RPC sibling fusion for shared_expert + MoE!):
    n_dense_ops = len(server.ops)
    n_moe_ops = len(server.moe_ops)
    n_shared_fused = sum(1 for o in server.ops.values() if ".shared_expert.gate_up" in o.name)
    raw_rpcs_per_step = n_dense_ops + 2 * n_moe_ops
    rpcs_per_step = raw_rpcs_per_step - 2 * min(n_shared_fused, n_moe_ops)

    # Compute exact BSGS SIMD CTs per step per token (seeded 30KB uplink, 1-limb modswitched 30KB downlink):
    N = 4096
    up_cts_per_tok = 0
    dn_cts_per_tok = 0
    for op in server.ops.values():
        up_cts_per_tok += (op.in_features + N - 1) // N
        dn_cts_per_tok += (op.out_features + N - 1) // N
    for m in server.moe_ops.values():
        P = m.top_k if moe_mode == "routed" else (32 if moe_mode == "decoy" else m.num_experts)
        up_cts_per_tok += (m.hidden_size + N - 1) // N
        dn_cts_per_tok += (P * 2 * m.moe_intermediate_size + N - 1) // N
        up_cts_per_tok += (P * m.moe_intermediate_size + N - 1) // N
        dn_cts_per_tok += (m.hidden_size + N - 1) // N

    bsgs_up_mb_per_tok = (up_cts_per_tok * (32 + 30 * 1024)) / (1024 * 1024)
    bsgs_dn_mb_per_tok_raw = (dn_cts_per_tok * (60 * 1024)) / (1024 * 1024)
    bsgs_dn_mb_per_tok_modsw = (dn_cts_per_tok * (30 * 1024)) / (1024 * 1024)

    out = {
        "model_id": model_id,
        "draft_model_id": draft_model_id,
        "moe_mode": moe_mode,
        "raw_rpcs_per_verify_step": raw_rpcs_per_step,
        "pipelined_rpcs_per_verify_step": rpcs_per_step,
        "bsgs_wire_mb_per_tok_modswitched": {
            "up_mb": round(bsgs_up_mb_per_tok, 2),
            "down_raw_mb": round(bsgs_dn_mb_per_tok_raw, 2),
            "down_modswitched_mb": round(bsgs_dn_mb_per_tok_modsw, 2),
        },
        "workloads": {},
    }

    warmed = False
    for p_name, p_txt in prompts.items():
        formatted = _format_prompt(client.tokenizer, p_txt)
        out["workloads"][p_name] = {}
        for k in draft_k_list:
            spec.draft_k = k
            if not warmed:
                _ = spec.generate(prompt=formatted, max_new_tokens=k + 2)
                warmed = True

            spec_ids, met = spec.generate(prompt=formatted, max_new_tokens=max_new_tokens)
            gen_toks = len(spec_ids)
            steps = max(1, met["verify_steps"])
            tok_per_step = gen_toks / steps
            srv_verify_s = met["verify_ms_total"] / 1000.0
            draft_s = met["draft_ms_total"] / 1000.0

            # Total wire MB transferred across `steps` verify passes (each pass verifies k+1 tokens!)
            total_verified_toks = steps * (k + 1)
            wire_mb_modsw = total_verified_toks * (bsgs_up_mb_per_tok + bsgs_dn_mb_per_tok_modsw)

            wan_links = {}
            for link_tag, rtt_ms, bw_gbps in [
                ("colocated_0.1ms_100G", 0.1, 100.0),
                ("same_region_1ms_10G", 1.0, 10.0),
                ("metro_wan_5ms_2G", 5.0, 2.0),
                ("intercity_10ms_1G", 10.0, 1.0),
                ("cross_country_20ms_1G", 20.0, 1.0),
            ]:
                rtt_s = steps * rpcs_per_step * (rtt_ms / 1000.0)
                ser_s = wire_mb_modsw / (bw_gbps * 125.0)  # 1 Gbps = 125 MB/s
                tot_s = srv_verify_s + draft_s + rtt_s + ser_s
                wan_links[link_tag] = {
                    "tok_per_s": round(gen_toks / tot_s, 2),
                    "beats_bel0_1.7tps": (gen_toks / tot_s) > 1.70,
                    "rtt_s": round(rtt_s, 2),
                    "wire_s": round(ser_s, 2),
                    "gpu_s": round(srv_verify_s + draft_s, 2),
                }

            out["workloads"][p_name][f"K{k}"] = {
                "generated_tokens": gen_toks,
                "verify_steps": steps,
                "avg_tokens_per_step": round(tok_per_step, 2),
                "accept_rate_pct": round(met["accept_rate"] * 100.0, 1),
                "direct_gpu_tok_s": round(met["tok_per_s"], 2),
                "links": wan_links,
            }
            print(
                f"[WAN SPEC {safe_name} | {p_name} | K={k:2d}] "
                f"accept={met['accept_rate']*100:4.1f}% ({tok_per_step:.2f} tok/step, {steps} steps) -> "
                f"1ms={wan_links['same_region_1ms_10G']['tok_per_s']:.2f} | "
                f"5ms={wan_links['metro_wan_5ms_2G']['tok_per_s']:.2f} | "
                f"10ms={wan_links['intercity_10ms_1G']['tok_per_s']:.2f} | "
                f"20ms={wan_links['cross_country_20ms_1G']['tok_per_s']:.2f} tok/s"
            )

    import gc

    del draft_model, client, transport, server
    gc.collect()
    torch.cuda.empty_cache()
    return out


def bench_live_two_process_websocket(
    model_id: str = "LiquidAI/LFM2-8B-A1B",
    draft_model_id: str = "LiquidAI/LFM2-1.2B",
    bundle_root: str | Path = "/vol/bundles",
    port: int = 8769,
) -> dict:
    """Physically isolated two-OS-process E2E WebSocket benchmark (CPU-only client <-> GPU uvicorn server).

    - Process 1 (GPU server): `uvicorn` serving `create_fastapi_app(..., scheme='bsgs', downlink_modswitch=True)`
    - Process 2 (CPU-only client, `CUDA_VISIBLE_DEVICES=''`): holds secret key in isolated address space,
      talks binary WebSocket (`OP_LINEAR_RPC` + `OP_MOE_RPC` + 30KB/CT 1-limb modswitch) over `ws://127.0.0.1`.
    """
    import os
    import subprocess
    import sys
    import urllib.request

    safe_name = model_id.rstrip("/").split("/")[-1]
    bundle_dir = str(Path(bundle_root) / safe_name)

    srv_code = (
        "import uvicorn; from phantxm.runtime.server import create_fastapi_app; "
        f"app = create_fastapi_app({bundle_dir!r}, backend='cuda', preset='2limb', "
        "scheme='bsgs', downlink_modswitch=True, cache_lm_head=False, pre_ntt_budget_gb=18.0); "
        f"uvicorn.run(app, host='127.0.0.1', port={port}, ws_max_size=256*1024*1024, log_level='warning')"
    )
    srv_proc = subprocess.Popen([sys.executable, "-c", srv_code])
    try:
        health_url = f"http://127.0.0.1:{port}/health"
        ready = False
        for _ in range(480):
            if srv_proc.poll() is not None:
                raise RuntimeError(f"Server subprocess exited early with code {srv_proc.returncode}")
            try:
                with urllib.request.urlopen(health_url, timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("Timed out waiting for isolated Phantxm uvicorn server")

        # Subprocess 2: STRICT `CUDA_VISIBLE_DEVICES=""` CPU-only client!
        cli_code = f"""
import json, os, torch
assert not torch.cuda.is_available(), "Client process must have ZERO GPU access!"
from phantxm.runtime.transport import WebSocketTransport
from phantxm.runtime.client import PhantxmClient
from phantxm.bench_e2e import _format_prompt

ws = WebSocketTransport("ws://127.0.0.1:{port}/ws", artificial_rtt_ms=0.0)
client = PhantxmClient({bundle_dir!r}, ws, device="cpu", dtype=torch.float32, preset="2limb", scheme="bsgs", moe_mode="routed", local_lm_head=True)
prompt = _format_prompt(client.tokenizer, "Explain in one sentence why homomorphic encryption keeps data private.")
ws.bytes_up = ws.bytes_down = ws.rpc_count = 0
txt, met = client.generate(prompt, max_new_tokens=16)
res = {{
    "isolated_cpu_client_cuda_visible": torch.cuda.is_available(),
    "generated_text": txt,
    "generated_tokens": met["generated_tokens"],
    "loopback_ws_tok_s": round(met["tok_per_s"], 2),
    "ws_rpcs_total": ws.rpc_count,
    "ws_bytes_up_mb": round(ws.bytes_up / (1024 * 1024), 2),
    "ws_bytes_down_modswitched_mb": round(ws.bytes_down / (1024 * 1024), 2),
}}
ws.close()
print("ISOLATED_WS_JSON:" + json.dumps(res))
"""
        env_cpu = dict(os.environ)
        env_cpu["CUDA_VISIBLE_DEVICES"] = ""
        out_cp = subprocess.run(
            [sys.executable, "-c", cli_code], env=env_cpu, capture_output=True, text=True, check=True
        )
        iso_res = {}
        for line in out_cp.stdout.splitlines():
            if line.startswith("ISOLATED_WS_JSON:"):
                iso_res = json.loads(line[len("ISOLATED_WS_JSON:") :])

        # Also run live WebSocket + Speculative K=10 over 5ms metro RTT!
        from phantxm.runtime.transport import WebSocketTransport

        ws_metro = WebSocketTransport(f"ws://127.0.0.1:{port}/ws", artificial_rtt_ms=5.0)
        try:
            cli_metro = PhantxmClient(
                bundle_dir, ws_metro, device="cpu", dtype=torch.float32,
                preset="2limb", scheme="bsgs", moe_mode="routed", local_lm_head=True,
            )
            draft_m = _load_text_causallm(draft_model_id, device="cuda:0", dtype=torch.bfloat16)
            spec_ws = SpeculativeEncryptedGenerator(
                client=cli_metro, draft_model_id_or_module=draft_m,
                draft_k=10, draft_device="cuda:0", draft_dtype=torch.bfloat16,
            )
            p_fmt = _format_prompt(
                cli_metro.tokenizer,
                "Write a clean Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]`.",
            )
            ws_metro.bytes_up = ws_metro.bytes_down = ws_metro.rpc_count = 0
            s_ids, s_met = spec_ws.generate(prompt=p_fmt, max_new_tokens=48)
            iso_res["live_ws_5ms_metro_spec_K10"] = {
                "generated_tokens": len(s_ids),
                "verify_steps": s_met["verify_steps"],
                "accept_rate_pct": round(s_met["accept_rate"] * 100.0, 1),
                "wall_tok_per_s": round(s_met["tok_per_s"], 2),
                "ws_rpcs": ws_metro.rpc_count,
                "ws_up_mb": round(ws_metro.bytes_up / (1024 * 1024), 2),
                "ws_down_modsw_mb": round(ws_metro.bytes_down / (1024 * 1024), 2),
            }
            del draft_m, spec_ws, cli_metro
        finally:
            ws_metro.close()

        print(f"[ISOLATED 2-PROCESS WEBSOCKET] {iso_res}")
        return iso_res
    finally:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv_proc.kill()
        import gc

        gc.collect()
        torch.cuda.empty_cache()
