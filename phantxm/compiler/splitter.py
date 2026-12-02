"""Universal Hugging Face dense + MoE model splitter with automatic sibling-projection fusion."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class LinearOpSpec:
    """One encrypted server-side linear RPC (possibly fusing multiple sibling nn.Linear ops)."""

    op_id: int
    name: str                        # e.g. "layers.0.linear_attn.in_proj_fused"
    source_weights: List[str]        # HF safetensors keys concatenated along dim 0
    sub_names: List[str]             # Logical output names matching source_weights
    split_sizes: List[int]           # Row count of each sub-projection
    out_features: int                # Total M = sum(split_sizes)
    in_features: int                 # K
    layer_idx: int                   # -1 for lm_head

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LinearOpSpec":
        return cls(**d)


@dataclass
class MoEOpSpec:
    """One encrypted server-side MoE Experts block (gate_up_proj [E, 2*d, H] + down_proj [E, H, d])."""

    moe_id: int
    name: str                        # e.g. "layers.2.feed_forward.experts" or "layers.0.mlp.experts"
    module_path: str                 # Module path on CausalLM, e.g. "model.layers.2.feed_forward.experts"
    layer_idx: int
    num_experts: int
    top_k: int
    hidden_size: int
    moe_intermediate_size: int
    storage_format: str              # "per_expert_w132" | "per_expert_gud" | "fused_3d" | "inkling_nvfp4"
    source_prefix: str               # Key prefix in HF safetensors, e.g. "model.layers.2.feed_forward.experts"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MoEOpSpec":
        return cls(**d)


@dataclass
class ModelSplitPlan:
    """Complete split plan emitted into manifest.json (supports Dense AND MoE models)."""

    model_id: str
    arch: str
    prefix: str                      # e.g. "model.language_model", "model.llm", or "model"
    num_layers: int
    hidden_size: int
    vocab_size: int
    tie_word_embeddings: bool
    layer_types: List[str]
    server_ops: List[LinearOpSpec]
    client_weights: List[str]        # All non-linear weights kept on client
    moe_ops: List[MoEOpSpec] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["server_ops"] = [op.to_dict() for op in self.server_ops]
        d["moe_ops"] = [m.to_dict() for m in self.moe_ops]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ModelSplitPlan":
        ops = [LinearOpSpec.from_dict(x) for x in d["server_ops"]]
        moes = [MoEOpSpec.from_dict(x) for x in d.get("moe_ops", [])]
        return cls(
            model_id=d["model_id"],
            arch=d["arch"],
            prefix=d["prefix"],
            num_layers=d["num_layers"],
            hidden_size=d["hidden_size"],
            vocab_size=d["vocab_size"],
            tie_word_embeddings=d["tie_word_embeddings"],
            layer_types=d["layer_types"],
            server_ops=ops,
            client_weights=d["client_weights"],
            moe_ops=moes,
        )


def _detect_text_config_and_prefix(
    config: dict, weight_shapes: Dict[str, Tuple[int, ...]]
) -> Tuple[dict, str]:
    """Extract text config & weight prefix for multimodal (Qwen3.5/3.6, MuseGlimmer, Inkling) or CausalLM."""
    tcfg = config["text_config"] if "text_config" in config else config
    for cand in ("model.language_model", "model.llm", "model"):
        if any(k.startswith(cand + ".layers.") for k in weight_shapes):
            return tcfg, cand
    return tcfg, "model"


def plan_model_split(
    model_id: str,
    config: dict,
    weight_shapes: Dict[str, Tuple[int, ...]],
    include_lm_head: bool = True,
) -> ModelSplitPlan:
    """Build a fused Server/Client split plan for Dense & MoE open-weight HF models.

    Supported architectures (universal pattern matching):
      - Qwen 3.5 (4B/9B dense) & Qwen 3.6 (35B-A3B MoE)
      - LiquidAI LFM2-8B-A1B (ShortConv + GQA + dense + 32-expert MoE)
      - Meta Muse-Glimmer-30B (Dense 30B with gated attention)
      - RecursiveSI Flint (49L full/sliding attention + shared + 256-expert MoE)
      - ThinkingMachines Inkling-2-Mini (24L looped 128-expert NVFP4 MoE)
      - Standard Llama / Gemma / Mistral / Qwen / Mixtral / DeepSeek checkpoints
    """
    tcfg, prefix = _detect_text_config_and_prefix(config, weight_shapes)

    num_layers = int(tcfg["num_hidden_layers"])
    hidden_size = int(tcfg["hidden_size"])
    vocab_size = int(tcfg["vocab_size"])
    tie_emb = bool(tcfg.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))
    layer_types = list(tcfg.get("layer_types", ["full_attention"] * num_layers))
    arch = (config.get("architectures") or ["AutoModelForCausalLM"])[0]
    num_experts = int(tcfg.get("num_experts", tcfg.get("n_routed_experts", tcfg.get("num_local_experts", 0))))
    top_k = int(tcfg.get("num_experts_per_tok", 0))
    moe_inter = int(tcfg.get("moe_intermediate_size", tcfg.get("intermediate_size", 0)))

    server_ops: List[LinearOpSpec] = []
    moe_ops: List[MoEOpSpec] = []
    consumed_weights = set()
    op_id = 0
    moe_id = 0

    def add_fused(name: str, keys_and_subs: List[Tuple[str, str]], layer_idx: int) -> None:
        nonlocal op_id
        present = [(k, sub) for k, sub in keys_and_subs if k in weight_shapes and len(weight_shapes[k]) == 2]
        if not present:
            return
        in_dims = {weight_shapes[k][1] for k, _ in present}
        assert len(in_dims) == 1, f"Mismatched in_features for fused group {name}: {in_dims}"
        in_feat = next(iter(in_dims))
        split_sizes = [int(weight_shapes[k][0]) for k, _ in present]
        server_ops.append(
            LinearOpSpec(
                op_id=op_id,
                name=name,
                source_weights=[k for k, _ in present],
                sub_names=[sub for _, sub in present],
                split_sizes=split_sizes,
                out_features=sum(split_sizes),
                in_features=in_feat,
                layer_idx=layer_idx,
            )
        )
        for k, _ in present:
            consumed_weights.add(k)
        op_id += 1

    for i in range(num_layers):
        lp = f"{prefix}.layers.{i}"

        # ---- 1. Sequence Mixer (Linear Attn / ShortConv / Self-Attn / Inkling Attn) ----
        # Qwen3.5 / Qwen3.6 Gated DeltaNet
        add_fused(
            f"layers.{i}.linear_attn.in_proj_fused",
            [
                (f"{lp}.linear_attn.in_proj_qkv.weight", "in_proj_qkv"),
                (f"{lp}.linear_attn.in_proj_z.weight", "in_proj_z"),
                (f"{lp}.linear_attn.in_proj_b.weight", "in_proj_b"),
                (f"{lp}.linear_attn.in_proj_a.weight", "in_proj_a"),
            ],
            i,
        )
        add_fused(
            f"layers.{i}.linear_attn.out_proj",
            [(f"{lp}.linear_attn.out_proj.weight", "out_proj")],
            i,
        )

        # LFM2 ShortConv
        add_fused(
            f"layers.{i}.conv.in_proj",
            [(f"{lp}.conv.in_proj.weight", "in_proj")],
            i,
        )
        add_fused(
            f"layers.{i}.conv.out_proj",
            [(f"{lp}.conv.out_proj.weight", "out_proj")],
            i,
        )

        # Standard Self-Attention (including Muse-Glimmer gated self_attn.gate_proj & LFM2 out_proj)
        add_fused(
            f"layers.{i}.self_attn.qkv_fused",
            [
                (f"{lp}.self_attn.q_proj.weight", "q_proj"),
                (f"{lp}.self_attn.k_proj.weight", "k_proj"),
                (f"{lp}.self_attn.v_proj.weight", "v_proj"),
                (f"{lp}.self_attn.gate_proj.weight", "gate_proj"),
            ],
            i,
        )
        add_fused(
            f"layers.{i}.self_attn.o_proj",
            [
                (f"{lp}.self_attn.o_proj.weight", "o_proj"),
                (f"{lp}.self_attn.out_proj.weight", "out_proj"),
            ],
            i,
        )

        # Inkling-2-Mini Attention (note: wq_du, wr_du, gate_attn, attn_sink_proj share hidden_states;
        # wk_dv & wv_dv may take key_hidden_states / value_hidden_states in looped mode -> keep separate!)
        add_fused(
            f"layers.{i}.attn.q_group_fused",
            [
                (f"{lp}.attn.wq_du.weight", "wq_du"),
                (f"{lp}.attn.wr_du.weight", "wr_du"),
                (f"{lp}.attn.gate_attn.weight", "gate_attn"),
                (f"{lp}.attn.attn_sink_proj.weight", "attn_sink_proj"),
            ],
            i,
        )
        add_fused(f"layers.{i}.attn.wk_dv", [(f"{lp}.attn.wk_dv.weight", "wk_dv")], i)
        add_fused(f"layers.{i}.attn.wv_dv", [(f"{lp}.attn.wv_dv.weight", "wv_dv")], i)
        add_fused(f"layers.{i}.attn.wo_ud", [(f"{lp}.attn.wo_ud.weight", "wo_ud")], i)

        # ---- 2. Dense / Shared MLP ----
        # Standard mlp.{gate_proj, up_proj} + down_proj
        add_fused(
            f"layers.{i}.mlp.gate_up_fused",
            [
                (f"{lp}.mlp.gate_proj.weight", "gate_proj"),
                (f"{lp}.mlp.up_proj.weight", "up_proj"),
            ],
            i,
        )
        add_fused(
            f"layers.{i}.mlp.down_proj",
            [(f"{lp}.mlp.down_proj.weight", "down_proj")],
            i,
        )

        # LFM2 dense feed_forward.{w1, w3} + w2
        add_fused(
            f"layers.{i}.feed_forward.gate_up_fused",
            [
                (f"{lp}.feed_forward.w1.weight", "w1"),
                (f"{lp}.feed_forward.w3.weight", "w3"),
            ],
            i,
        )
        add_fused(
            f"layers.{i}.feed_forward.w2",
            [(f"{lp}.feed_forward.w2.weight", "w2")],
            i,
        )

        # Shared expert (Qwen3.6-35B-A3B, Flint)
        add_fused(
            f"layers.{i}.mlp.shared_expert.gate_up_fused",
            [
                (f"{lp}.mlp.shared_expert.gate_proj.weight", "gate_proj"),
                (f"{lp}.mlp.shared_expert.up_proj.weight", "up_proj"),
            ],
            i,
        )
        add_fused(
            f"layers.{i}.mlp.shared_expert.down_proj",
            [(f"{lp}.mlp.shared_expert.down_proj.weight", "down_proj")],
            i,
        )

        # ---- 3. MoE Experts Blocks ----
        # Pattern A: LFM2 per-expert feed_forward.experts.{e}.{w1,w3,w2}.weight
        if f"{lp}.feed_forward.experts.0.w1.weight" in weight_shapes:
            E = num_experts
            d_e = int(weight_shapes[f"{lp}.feed_forward.experts.0.w1.weight"][0])
            H = int(weight_shapes[f"{lp}.feed_forward.experts.0.w1.weight"][1])
            moe_ops.append(
                MoEOpSpec(
                    moe_id=moe_id,
                    name=f"layers.{i}.feed_forward.experts",
                    module_path=f"model.layers.{i}.feed_forward.experts",
                    layer_idx=i,
                    num_experts=E,
                    top_k=top_k,
                    hidden_size=H,
                    moe_intermediate_size=d_e,
                    storage_format="per_expert_w132",
                    source_prefix=f"{lp}.feed_forward.experts",
                )
            )
            for e in range(E):
                for wn in ("w1", "w2", "w3"):
                    consumed_weights.add(f"{lp}.feed_forward.experts.{e}.{wn}.weight")
            moe_id += 1

        # Pattern B: Flint per-expert mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight
        elif f"{lp}.mlp.experts.0.gate_proj.weight" in weight_shapes:
            E = num_experts
            d_e = int(weight_shapes[f"{lp}.mlp.experts.0.gate_proj.weight"][0])
            H = int(weight_shapes[f"{lp}.mlp.experts.0.gate_proj.weight"][1])
            moe_ops.append(
                MoEOpSpec(
                    moe_id=moe_id,
                    name=f"layers.{i}.mlp.experts",
                    module_path=f"model.layers.{i}.mlp.experts",
                    layer_idx=i,
                    num_experts=E,
                    top_k=top_k,
                    hidden_size=H,
                    moe_intermediate_size=d_e,
                    storage_format="per_expert_gud",
                    source_prefix=f"{lp}.mlp.experts",
                )
            )
            for e in range(E):
                for wn in ("gate_proj", "up_proj", "down_proj"):
                    consumed_weights.add(f"{lp}.mlp.experts.{e}.{wn}.weight")
            moe_id += 1

        # Pattern C: Qwen3.6-35B-A3B 3D fused mlp.experts.{gate_up_proj, down_proj}
        elif f"{lp}.mlp.experts.gate_up_proj" in weight_shapes:
            s_gu = weight_shapes[f"{lp}.mlp.experts.gate_up_proj"]
            s_dn = weight_shapes[f"{lp}.mlp.experts.down_proj"]
            E = int(s_gu[0])
            d_e = int(s_gu[1]) // 2
            H = int(s_gu[2])
            moe_ops.append(
                MoEOpSpec(
                    moe_id=moe_id,
                    name=f"layers.{i}.mlp.experts",
                    module_path=f"model.layers.{i}.mlp.experts",
                    layer_idx=i,
                    num_experts=E,
                    top_k=top_k,
                    hidden_size=H,
                    moe_intermediate_size=d_e,
                    storage_format="fused_3d",
                    source_prefix=f"{lp}.mlp.experts",
                )
            )
            consumed_weights.add(f"{lp}.mlp.experts.gate_up_proj")
            consumed_weights.add(f"{lp}.mlp.experts.down_proj")
            moe_id += 1

        # Pattern D: Inkling-2-Mini NVFP4 mlp.experts.{w13_weight, w2_weight} + scales
        elif f"{lp}.mlp.experts.w13_weight" in weight_shapes:
            E = num_experts
            moe_ops.append(
                MoEOpSpec(
                    moe_id=moe_id,
                    name=f"layers.{i}.mlp.experts",
                    module_path=f"model.layers.{i}.mlp.experts",
                    layer_idx=i,
                    num_experts=E,
                    top_k=top_k,
                    hidden_size=hidden_size,
                    moe_intermediate_size=moe_inter,
                    storage_format="inkling_nvfp4",
                    source_prefix=f"{lp}.mlp.experts",
                )
            )
            for suf in (
                "w13_weight", "w13_weight_scale", "w13_weight_amax", "w13_weight_outer_scale_denominator",
                "w2_weight", "w2_weight_scale", "w2_weight_amax", "w2_weight_outer_scale_denominator",
            ):
                consumed_weights.add(f"{lp}.mlp.experts.{suf}")
            moe_id += 1

    # ---- 4. Optional encrypted lm_head on server ----
    if include_lm_head:
        lm_key: Optional[str] = None
        for cand in ("lm_head.weight", f"{prefix}.lm_head.weight"):
            if cand in weight_shapes:
                lm_key = cand
                break
        if lm_key is None:
            for cand in (f"{prefix}.embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight"):
                if cand in weight_shapes:
                    lm_key = cand
                    tie_emb = True
                    break
        if lm_key is not None:
            shape = weight_shapes[lm_key]
            server_ops.append(
                LinearOpSpec(
                    op_id=op_id,
                    name="lm_head",
                    source_weights=[lm_key],
                    sub_names=["lm_head"],
                    split_sizes=[int(shape[0])],
                    out_features=int(shape[0]),
                    in_features=int(shape[1]),
                    layer_idx=-1,
                )
            )
            if not lm_key.endswith("embed_tokens.weight"):
                consumed_weights.add(lm_key)
            op_id += 1

    # Client retains all non-linear text weights (norms, conv1d, routers, embed_tokens, etc.)
    skip_prefixes = ("model.visual.", "model.vision_tower.", "model.multi_modal_projector.", "vision_tower.", "mtp.")
    client_weights: List[str] = []
    for k in sorted(weight_shapes.keys()):
        if k.startswith(skip_prefixes):
            continue
        if k not in consumed_weights:
            client_weights.append(k)

    return ModelSplitPlan(
        model_id=model_id,
        arch=arch,
        prefix=prefix,
        num_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        tie_word_embeddings=tie_emb,
        layer_types=layer_types,
        server_ops=server_ops,
        client_weights=client_weights,
        moe_ops=moe_ops,
    )
