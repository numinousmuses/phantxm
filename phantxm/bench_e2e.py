"""End-to-end encrypted Dense & MoE verification and benchmark suite (1x & 4x H100, 2-limb & 3-limb)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from phantxm.compiler.builder import build_bundle
from phantxm.runtime.client import PhantxmClient
from phantxm.runtime.server import PhantxmServerEngine
from phantxm.runtime.speculative import SpeculativeEncryptedGenerator
from phantxm.runtime.transport import DirectGPUCipherTransport, LocalTransport


def _cipher_entropy_bits_per_byte(buf: bytes) -> float:
    if not buf:
        return 0.0
    arr = np.frombuffer(buf[: min(len(buf), 262144)], dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    probs = counts[counts > 0] / arr.size
    return float(-np.sum(probs * np.log2(probs)))


class AuditingLocalTransport(LocalTransport):
    """LocalTransport recording wire ciphertext entropy."""

    def __init__(self, server_engine) -> None:
        super().__init__(server_engine)
        self.sample_entropies = []

    def encrypted_linear(self, session_id: int, op_id: int, n_tokens: int, seeded_cts_buf: bytes):
        if len(self.sample_entropies) < 16:
            self.sample_entropies.append(_cipher_entropy_bits_per_byte(seeded_cts_buf[4:]))
        return super().encrypted_linear(session_id, op_id, n_tokens, seeded_cts_buf)

    def encrypted_moe(self, session_id, moe_id, is_down, n_tokens, expert_pool, seeded_cts_buf):
        if len(self.sample_entropies) < 16:
            self.sample_entropies.append(_cipher_entropy_bits_per_byte(seeded_cts_buf[4:]))
        return super().encrypted_moe(session_id, moe_id, is_down, n_tokens, expert_pool, seeded_cts_buf)


def _format_prompt(tok, prompt: str) -> str:
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
    return prompt


def _load_text_causallm(model_id: str, device: str, dtype: torch.dtype):
    """Load text-only CausalLM weights (handles Qwen 3.5 multimodal checkpoints cleanly)."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    local_dir = Path(
        snapshot_download(
            repo_id=model_id,
            allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json"],
        )
    )
    raw_cfg = json.loads((local_dir / "config.json").read_text())
    mtype = raw_cfg.get("model_type")
    if mtype in ("qwen3_5", "qwen3_5_moe") and "text_config" in raw_cfg:
        if mtype == "qwen3_5_moe":
            from transformers.models.qwen3_5_moe import Qwen3_5MoeForCausalLM as Cls, Qwen3_5MoeTextConfig as CfgCls
        else:
            Cls, CfgCls = Qwen3_5ForCausalLM, Qwen3_5TextConfig
        tcfg = CfgCls(**raw_cfg["text_config"])
        tcfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            model = Cls(tcfg)
        index_p = local_dir / "model.safetensors.index.json"
        if index_p.exists():
            wm = json.loads(index_p.read_text())["weight_map"]
            shards = sorted(set(local_dir / v for v in wm.values()))
        else:
            shards = [local_dir / "model.safetensors"]
        sd = {}
        for sh in shards:
            with safe_open(str(sh), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith("model.visual.") or k.startswith("mtp."):
                        continue
                    mk = "model." + k[len("model.language_model.") :] if k.startswith("model.language_model.") else k
                    sd[mk] = f.get_tensor(k).to(device=device, dtype=dtype)
        if tcfg.tie_word_embeddings and "lm_head.weight" not in sd and "model.embed_tokens.weight" in sd:
            sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
        model.load_state_dict(sd, strict=False, assign=True)
        del sd
        rot_cls = type(model.model.rotary_emb)
        model.model.rotary_emb = rot_cls(config=model.config).to(device)
        return model.eval()

    return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()


def run_model_e2e_benchmark(
    model_id: str,
    bundle_root: str | Path,
    draft_model_id: Optional[str] = None,
    prompt: str = "Explain how fully homomorphic encryption protects user privacy in two concise sentences.",
    max_new_tokens: int = 48,
    draft_k: int = 6,
    local_lm_head: bool = False,
    pre_ntt_budget_gb: Optional[float] = None,
    preset: str = "2limb",
    weight_bits: Optional[int] = None,
    act_bits: Optional[int] = None,
    use_half_ring: bool = True,
    direct_gpu: bool = True,
    num_gpus: Optional[int] = None,
    cache_lm_head: Optional[bool] = None,
    moe_mode: str = "oblivious",
    decoy_pool: int = 32,
    run_plaintext_ref: bool = False,
    parallel_mode: str = "tp",
    skip_ar: bool = False,
    bench_prefix_cache: bool = False,
    bench_batch_sizes: bool = False,
    scheme: str = "bsgs",
    on_build_complete=None,
) -> dict:
    """Build bundle (if uncached) and run encrypted E2E AR (+ optional Speculative) benchmark."""
    safe_name = model_id.rstrip("/").split("/")[-1]
    bundle_dir = Path(bundle_root) / safe_name

    t_build = 0.0
    if not (bundle_dir / "manifest.json").exists():
        print(f"[BUILD] Compiling {model_id} -> {bundle_dir} ...")
        tb0 = time.perf_counter()
        build_bundle(model_id, bundle_dir, include_lm_head=True)
        t_build = time.perf_counter() - tb0
        print(f"[BUILD] Done in {t_build:.1f}s")
        if on_build_complete is not None:
            on_build_complete()
    else:
        print(f"[BUILD] Using cached bundle at {bundle_dir}")

    srv_mb = (bundle_dir / "server_weights.safetensors").stat().st_size / (1024 * 1024)
    cli_mb = (bundle_dir / "client_weights.safetensors").stat().st_size / (1024 * 1024)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    eff_gpus = min(n_gpus, num_gpus) if num_gpus is not None else n_gpus
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"[BUNDLE] {safe_name} | server={srv_mb:.1f} MB | client={cli_mb:.1f} MB | "
        f"GPUs={eff_gpus} ({gpu_name}) | scheme={scheme} | preset={preset} | wbits={weight_bits} | "
        f"half_ring={use_half_ring} | direct_gpu={direct_gpu} | moe_mode={moe_mode}"
    )

    ref_text = ""
    if run_plaintext_ref:
        try:
            ref_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            ref_model = _load_text_causallm(model_id, device=ref_dev, dtype=torch.bfloat16)
            tok = AutoTokenizer.from_pretrained(str(bundle_dir))
            ref_prompt = _format_prompt(tok, prompt)
            ref_in = tok(ref_prompt, return_tensors="pt").to(ref_dev)
            with torch.no_grad():
                ref_out_ids = ref_model.generate(**ref_in, max_new_tokens=max_new_tokens, do_sample=False)
            ref_text = tok.decode(ref_out_ids[0, ref_in["input_ids"].shape[1] :], skip_special_tokens=True)
            print(f"\n=== [{safe_name}] Plaintext Reference (BF16) ===\nOutput: {ref_text!r}")
            del ref_model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"[WARN] Plaintext ref skipped: {e}")

    t_srv0 = time.perf_counter()
    eff_budget = pre_ntt_budget_gb
    if eff_budget is None and draft_model_id and eff_gpus == 1 and torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info()
        eff_budget = max(0.0, (free_b / (1024**3)) - 9.0)

    server = PhantxmServerEngine(
        bundle_dir,
        backend="cuda",
        pre_ntt_budget_gb=eff_budget,
        preset=preset,
        weight_bits=weight_bits,
        use_half_ring=use_half_ring,
        num_gpus=eff_gpus,
        cache_lm_head=cache_lm_head,
        parallel_mode=parallel_mode,
        scheme=scheme,
    )
    t_srv_load = time.perf_counter() - t_srv0
    eng = server._cuda_engine
    print(
        f"[SERVER] Loaded in {t_srv_load:.1f}s ({eff_gpus}x GPU, {scheme}/{parallel_mode}) | "
        f"pre_ntt_ops={eng.pre_ntt_ops_count} ({eng.pre_ntt_gb:.2f} GB) | "
        f"on_the_fly_ops={eng.on_the_fly_ops_count}"
    )

    transport = DirectGPUCipherTransport(server) if direct_gpu else AuditingLocalTransport(server)
    client_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    client_dtype = torch.bfloat16 if client_dev.startswith("cuda") else torch.float32
    client = PhantxmClient(
        bundle_dir,
        transport,
        act_bits=act_bits,
        device=client_dev,
        dtype=client_dtype,
        local_lm_head=local_lm_head,
        preset=preset,
        weight_bits=weight_bits,
        use_half_ring=use_half_ring,
        moe_mode="oblivious" if moe_mode == "all" else ("routed" if moe_mode == "fast" else moe_mode),
        decoy_pool=decoy_pool,
        scheme=scheme,
    )
    linear_count = sum(1 for _, m in client.model.named_modules() if isinstance(m, torch.nn.Linear))
    gk_mb = 0.0 if client.gks is None else client.gks.wire_bytes() / (1024 * 1024)
    print(
        f"[CLIENT] Keygen: {client.stats['keygen_ms']:.1f} ms | "
        f"Galois keys: {gk_mb:.2f} MB | "
        f"Client nn.Linear count: {linear_count} | MoE ops: {len(server.moe_ops)}"
    )

    formatted = _format_prompt(client.tokenizer, prompt)

    # Warmup 1 short call to eliminate first-launch JIT jitter
    _ = client.generate(formatted, max_new_tokens=2, temperature=0.0)

    def _run_one_ar(mode_label: str) -> tuple[str, dict]:
        client.moe_mode = mode_label
        transport.bytes_up = 0
        transport.bytes_down = 0
        transport.rpc_count = 0
        transport.server_ms_total = 0.0
        client.stats["client_enc_ms"] = 0.0
        client.stats["client_dec_ms"] = 0.0
        client.stats["server_ms"] = 0.0

        txt, met = client.generate(formatted, max_new_tokens=max_new_tokens, temperature=0.0)
        met["bytes_up_mb"] = round(transport.bytes_up / (1024 * 1024), 2)
        met["bytes_down_mb"] = round(transport.bytes_down / (1024 * 1024), 2)
        met["rpcs"] = transport.rpc_count
        if hasattr(transport, "sample_entropies") and transport.sample_entropies:
            met["avg_cipher_entropy"] = round(float(np.mean(transport.sample_entropies)), 4)
        print(f"\n=== [{safe_name}] Encrypted AR ({scheme}/{preset}, {eff_gpus}x GPU, {mode_label}) ===")
        print(f"Output: {txt!r}")
        print(
            f"TTFT: {met['ttft_s']:.3f}s | Decode: {met['tok_per_s']:.2f} tok/s | "
            f"Server GPU: {met['server_ms']:.0f} ms | "
            f"Client Enc/Dec: {met['client_enc_ms']:.0f}/{met['client_dec_ms']:.0f} ms | "
            f"RPCs: {met['rpcs']}"
        )
        return txt, met

    if moe_mode == "all" and server.moe_ops:
        modes_to_run = ["oblivious", "decoy", "routed"]
    elif moe_mode == "fast" and server.moe_ops:
        modes_to_run = ["routed", "decoy"]
    else:
        modes_to_run = ["oblivious" if moe_mode in ("all", "fast") else moe_mode]
    ar_text, ar_metrics = _run_one_ar(modes_to_run[0])
    extra_moe_runs = {}
    for m_label in modes_to_run[1:]:
        t_m, m_m = _run_one_ar(m_label)
        extra_moe_runs[m_label] = {
            "text": t_m,
            "matches_primary": (t_m == ar_text),
            **m_m,
        }
    client.moe_mode = modes_to_run[0]

    result = {
        "model_id": model_id,
        "scheme": scheme,
        "gpu_name": gpu_name,
        "preset": preset,
        "weight_bits": client.weight_bits,
        "act_bits": client.act_bits,
        "num_gpus": eff_gpus,
        "direct_gpu": direct_gpu,
        "use_half_ring": use_half_ring,
        "moe_mode": moe_mode,
        "decoy_pool": decoy_pool,
        "build_s": round(t_build, 2),
        "plaintext_ref_text": ref_text,
        "server_weights_mb": round(srv_mb, 1),
        "client_weights_mb": round(cli_mb, 1),
        "pre_ntt_ops": eng.pre_ntt_ops_count,
        "pre_ntt_gb": round(eng.pre_ntt_gb, 2),
        "on_the_fly_ops": eng.on_the_fly_ops_count,
        "local_lm_head": local_lm_head,
        "client_linear_count": linear_count,
        "keygen_ms": round(client.stats["keygen_ms"], 1),
        "galois_keys_mb": round(gk_mb, 2),
        "autoregressive": {"text": ar_text, **ar_metrics},
        "moe_modes": extra_moe_runs,
    }

    if draft_model_id:
        print(f"\n=== [{safe_name}] Loading local drafter {draft_model_id} (draft_k={draft_k}) ===")
        draft_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        draft_model = _load_text_causallm(draft_model_id, device=draft_dev, dtype=torch.bfloat16)
        spec = SpeculativeEncryptedGenerator(
            client=client,
            draft_model_id_or_module=draft_model,
            draft_k=draft_k,
            draft_device=draft_dev,
            draft_dtype=torch.bfloat16,
        )
        # Warm up compiled drafter & batched encrypted verify kernels before timing!
        _ = spec.generate(prompt=formatted, max_new_tokens=draft_k + 2)

        transport.bytes_up = 0
        transport.bytes_down = 0
        transport.rpc_count = 0
        transport.server_ms_total = 0.0
        client.stats["client_enc_ms"] = 0.0
        client.stats["client_dec_ms"] = 0.0
        client.stats["server_ms"] = 0.0

        spec_ids, spec_metrics = spec.generate(prompt=formatted, max_new_tokens=max_new_tokens)
        spec_text = client.tokenizer.decode(spec_ids, skip_special_tokens=True)
        spec_metrics["bytes_up_mb"] = round(transport.bytes_up / (1024 * 1024), 2)
        spec_metrics["bytes_down_mb"] = round(transport.bytes_down / (1024 * 1024), 2)
        spec_metrics["rpcs"] = transport.rpc_count
        spec_metrics["exact_match_with_ar"] = (spec_text == ar_text)

        print(f"Speculative Output: {spec_text!r}")
        print(
            f"Exact AR match: {spec_metrics['exact_match_with_ar']} | "
            f"TTFT: {spec_metrics['ttft_s']:.3f}s | "
            f"Decode: {spec_metrics['tok_per_s']:.2f} tok/s | "
            f"Accept: {spec_metrics['accept_rate']*100:.1f}% "
            f"({spec_metrics['avg_tokens_per_step']:.2f} tok/step) | "
            f"RPCs: {spec_metrics['rpcs']}"
        )
        result["speculative"] = {"text": spec_text, **spec_metrics}

    if bench_prefix_cache:
        sys_prefix = (
            "You are a concise cryptography research assistant. " * 28
            + "Always answer in plain, accurate English.\n\nQuestion: "
        )
        full_p = sys_prefix + prompt
        t_cold_txt, m_cold = client.generate(full_p, max_new_tokens=16, temperature=0.0)
        pcache = client.build_prefix_cache(sys_prefix)
        t_warm_txt, m_warm = client.generate(full_p, max_new_tokens=16, temperature=0.0, prefix_cache=pcache)
        result["prefix_cache"] = {
            "prefix_tokens": pcache[1],
            "total_prompt_tokens": m_cold["prompt_tokens"],
            "cold_ttft_s": round(m_cold["ttft_s"], 3),
            "warm_ttft_s": round(m_warm["ttft_s"], 3),
            "ttft_speedup_x": round(m_cold["ttft_s"] / max(1e-6, m_warm["ttft_s"]), 2),
            "exact_match": (t_cold_txt == t_warm_txt),
        }
        print(
            f"[PREFIX CACHE] prefix={pcache[1]} / {m_cold['prompt_tokens']} toks | "
            f"cold TTFT={m_cold['ttft_s']:.3f}s -> warm TTFT={m_warm['ttft_s']:.3f}s "
            f"({result['prefix_cache']['ttft_speedup_x']}x faster) | exact_match={t_cold_txt == t_warm_txt}"
        )

    if bench_batch_sizes:
        # Measure real end-to-end encrypted batched decode step throughput at B = 1, 2, 4, 8, 16!
        # (Simulates B concurrent requests/tokens sharing ONE weight pass across all layers.)
        bs_res = {}
        for B in (1, 2, 4, 8, 16):
            inp_b = torch.randint(100, 1000, (B, 1), dtype=torch.long, device=client.device)
            # Warmup 1 step (no KV growth)
            with torch.no_grad():
                _ = client.model(input_ids=inp_b, use_cache=False, logits_to_keep=1)
            torch.cuda.synchronize()
            iters = 3
            tb0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(iters):
                    _ = client.model(input_ids=inp_b, use_cache=False, logits_to_keep=1)
            torch.cuda.synchronize()
            step_ms = (time.perf_counter() - tb0) * 1000.0 / iters
            agg_tps = (B * 1000.0) / step_ms
            per_stream_tps = 1000.0 / step_ms
            bs_res[f"B{B}"] = {
                "step_ms": round(step_ms, 1),
                "agg_tok_s": round(agg_tps, 2),
                "per_stream_tok_s": round(per_stream_tps, 2),
            }
            print(
                f"[BATCH SCALING {safe_name} ({client.moe_mode})] B={B:2d}: "
                f"{step_ms:6.1f} ms/step | agg={agg_tps:6.2f} tok/s | per-stream={per_stream_tps:5.2f} tok/s"
            )
        result["batch_scaling"] = bs_res

    return result
