"""`phantxm build`: Streaming HF checkpoint splitter & INT8 packer (Dense + MoE + NVFP4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

from huggingface_hub import snapshot_download
import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from phantxm.crypto.bsgs import quantize_weights_int8
from phantxm.crypto.params import DEFAULT_PARAMS

from .splitter import MoEOpSpec, ModelSplitPlan, plan_model_split


def _resolve_model_dir(model_id_or_path: str) -> Path:
    p = Path(model_id_or_path)
    if p.exists() and p.is_dir():
        return p
    local_dir = snapshot_download(
        repo_id=model_id_or_path,
        allow_patterns=[
            "config.json",
            "tokenizer*",
            "vocab*",
            "merges*",
            "generation_config.json",
            "*.safetensors",
            "*.safetensors.index.json",
        ],
    )
    return Path(local_dir)


def _index_safetensors(model_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Tuple[int, ...]]]:
    """Map every tensor key -> shard path and shape without loading weights into RAM."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        key_to_file = {k: model_dir / v for k, v in index["weight_map"].items()}
        shards = sorted(set(key_to_file.values()))
    else:
        single = model_dir / "model.safetensors"
        assert single.exists(), f"No safetensors found in {model_dir}"
        shards = [single]
        key_to_file = {}

    shapes: Dict[str, Tuple[int, ...]] = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                key_to_file[k] = shard
                shapes[k] = tuple(f.get_slice(k).get_shape())
    return key_to_file, shapes


def _quantize_3d_experts(W_3d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization of [E, M_e, K_e] -> (int8 [E, M_e, K_e], fp32 [E, M_e])."""
    Wf = W_3d.float()
    max_abs = Wf.abs().amax(dim=-1, keepdim=True)
    scales = torch.where(max_abs > 0, max_abs / 127.0, torch.ones_like(max_abs))
    Wq = torch.clamp(torch.round(Wf / scales), -127.0, 127.0).to(torch.int8).contiguous()
    return Wq, scales.squeeze(-1).contiguous()


def _dequantize_inkling_nvfp4(load_fn, has_key_fn, prefix: str, name: str, interleave: bool) -> torch.Tensor:
    """Use transformers' exact Inkling2LoopDequantizeExperts to unpack NVFP4 or MXFP8 -> FP32."""
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave

    src_pats = [name, f"{name}_scale", f"{name}_amax", f"{name}_outer_scale_denominator"]
    inp = {p: load_fn(f"{prefix}.{p}") for p in src_pats if has_key_fn(f"{prefix}.{p}")}
    out = Inkling2LoopDequantizeExperts().convert(inp, src_pats, ["out"])
    res = out["out"]
    if interleave:
        res = Interleave(dim=1).convert({"out": res}, ["out"], ["out"])["out"]
    return res.float()


def _quantize_3d_down_experts(W_3d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Factorized INT8 quantization for MoE down_proj [E, H, d]:
      W[e, r, c] ≈ exp_scale[e] * row_scale[r] * W_q[e, r, c]
    so homomorphic sum_e W_q[e] @ (exp_scale[e] * h_e) rescales EXACTLY by row_scale[r]!
    """
    Wf = W_3d.float()
    exp_max = Wf.abs().amax(dim=(1, 2))  # (E,)
    exp_scales = torch.where(exp_max > 0, exp_max, torch.ones_like(exp_max))
    Wn = Wf / exp_scales[:, None, None]  # normalized to [-1, 1] per expert
    row_max = Wn.abs().amax(dim=(0, 2))  # (H,)
    row_scales = torch.where(row_max > 0, row_max / 127.0, torch.ones_like(row_max))
    Wq = torch.clamp(torch.round(Wn / row_scales[None, :, None]), -127.0, 127.0).to(torch.int8).contiguous()
    return Wq, exp_scales.contiguous(), row_scales.contiguous()


def _pack_moe_op(moe: MoEOpSpec, load_tensor, has_key) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load & INT8-quantize MoE experts -> (gu_i8, gu_scales, dn_i8, dn_exp_scales, dn_row_scales)."""
    E, d, H = moe.num_experts, moe.moe_intermediate_size, moe.hidden_size
    pref = moe.source_prefix

    if moe.storage_format == "fused_3d":
        gu_fp = load_tensor(f"{pref}.gate_up_proj")
        dn_fp = load_tensor(f"{pref}.down_proj")
        gu_q, gu_s = _quantize_3d_experts(gu_fp)
        dn_q, dn_es, dn_rs = _quantize_3d_down_experts(dn_fp)
        return gu_q, gu_s, dn_q, dn_es, dn_rs

    if moe.storage_format == "inkling_nvfp4":
        gu_fp = _dequantize_inkling_nvfp4(load_tensor, has_key, pref, "w13_weight", interleave=True)
        dn_fp = _dequantize_inkling_nvfp4(load_tensor, has_key, pref, "w2_weight", interleave=False)
        gu_q, gu_s = _quantize_3d_experts(gu_fp)
        dn_q, dn_es, dn_rs = _quantize_3d_down_experts(dn_fp)
        return gu_q, gu_s, dn_q, dn_es, dn_rs

    # Streaming per-expert packing
    gu_q = torch.empty((E, 2 * d, H), dtype=torch.int8)
    gu_s = torch.empty((E, 2 * d), dtype=torch.float32)
    dn_fp_list = []

    g_key, u_key, d_key = (
        ("w1", "w3", "w2") if moe.storage_format == "per_expert_w132" else ("gate_proj", "up_proj", "down_proj")
    )
    for e in range(E):
        w_g = load_tensor(f"{pref}.{e}.{g_key}.weight").float()
        w_u = load_tensor(f"{pref}.{e}.{u_key}.weight").float()
        w_gu = torch.cat([w_g, w_u], dim=0)
        ma = w_gu.abs().amax(dim=-1, keepdim=True)
        sc = torch.where(ma > 0, ma / 127.0, torch.ones_like(ma))
        gu_q[e] = torch.clamp(torch.round(w_gu / sc), -127.0, 127.0).to(torch.int8)
        gu_s[e] = sc.squeeze(-1)
        dn_fp_list.append(load_tensor(f"{pref}.{e}.{d_key}.weight").float())

    dn_q, dn_es, dn_rs = _quantize_3d_down_experts(torch.stack(dn_fp_list, dim=0))
    return gu_q, gu_s, dn_q, dn_es, dn_rs


def build_bundle(
    model_id_or_path: str,
    out_dir: str | Path,
    include_lm_head: bool = True,
    max_layers: int | None = None,
) -> Path:
    """Compile any open-weight HF dense or MoE model into Phantxm server & client bundles."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model_dir = _resolve_model_dir(model_id_or_path)
    config = json.loads((model_dir / "config.json").read_text())
    key_to_file, shapes = _index_safetensors(model_dir)

    plan = plan_model_split(
        model_id=model_id_or_path,
        config=config,
        weight_shapes=shapes,
        include_lm_head=include_lm_head,
    )
    if max_layers is not None:
        plan.server_ops = [op for op in plan.server_ops if op.layer_idx < max_layers]
        plan.moe_ops = [m for m in plan.moe_ops if m.layer_idx < max_layers]

    open_shards: Dict[Path, safe_open] = {}

    def load_tensor(key: str) -> torch.Tensor:
        shard = key_to_file[key]
        if shard not in open_shards:
            open_shards[shard] = safe_open(str(shard), framework="pt", device="cpu")
        return open_shards[shard].get_tensor(key)

    server_tensors: Dict[str, torch.Tensor] = {}
    client_tensors: Dict[str, torch.Tensor] = {}

    try:
        # 1. Fuse & INT8-quantize every server linear op
        for op in plan.server_ops:
            parts = [load_tensor(k).float() for k in op.source_weights]
            W = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            W_q, w_scales = quantize_weights_int8(W.numpy())
            server_tensors[f"op_{op.op_id}.weight_int8"] = torch.from_numpy(W_q)
            client_tensors[f"op_{op.op_id}.w_scales"] = torch.from_numpy(w_scales)

        # 2. Pack & INT8-quantize every server MoE expert block
        for moe in plan.moe_ops:
            gu_q, gu_s, dn_q, dn_es, dn_rs = _pack_moe_op(moe, load_tensor, lambda k: k in key_to_file)
            server_tensors[f"moe_{moe.moe_id}.gate_up_int8"] = gu_q
            server_tensors[f"moe_{moe.moe_id}.down_int8"] = dn_q
            client_tensors[f"moe_{moe.moe_id}.gate_up_scales"] = gu_s
            client_tensors[f"moe_{moe.moe_id}.down_exp_scales"] = dn_es
            client_tensors[f"moe_{moe.moe_id}.down_row_scales"] = dn_rs

        # 3. Copy tiny client non-linear weights (and embed_tokens)
        for k in plan.client_weights:
            if max_layers is not None and ".layers." in k:
                idx_str = k.split(".layers.")[1].split(".")[0]
                if int(idx_str) >= max_layers:
                    continue
            client_tensors[k] = load_tensor(k).contiguous()
    finally:
        open_shards.clear()

    # Save server weights (shard automatically if >30 GB for fast parallel safetensors I/O!)
    save_file(server_tensors, str(out / "server_weights.safetensors"))
    save_file(client_tensors, str(out / "client_weights.safetensors"))

    manifest = {
        "version": "0.2.0",
        "crypto": {
            "scheme": "RNS-BGV-SIMD-BSGS",
            "N": DEFAULT_PARAMS.N,
            "t": DEFAULT_PARAMS.t,
            "q_primes": list(DEFAULT_PARAMS.q_primes),
            "p_prime": DEFAULT_PARAMS.p_prime,
            "baby_steps": DEFAULT_PARAMS.baby_steps,
            "giant_steps": DEFAULT_PARAMS.giant_steps,
            "security_bits": ">=128-bit post-quantum",
        },
        "plan": plan.to_dict(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    for pattern in ("config.json", "generation_config.json", "tokenizer*", "vocab*", "merges*"):
        for src in model_dir.glob(pattern):
            if src.is_file():
                (out / src.name).write_bytes(src.read_bytes())

    return out
