"""End-to-end encrypted MoE test (LFM2-MoE ShortConv + GQA + oblivious/decoy/routed + 2-limb Half-Ring)."""

import json
from pathlib import Path

from safetensors.torch import save_file
import torch
from transformers.models.lfm2_moe import Lfm2MoeConfig, Lfm2MoeForCausalLM

from phantxm.compiler.builder import build_bundle
from phantxm.runtime.client import PhantxmClient
from phantxm.runtime.server import PhantxmServerEngine
from phantxm.runtime.transport import LocalTransport


def _make_mini_lfm2_moe_checkpoint(tmp_dir: Path) -> tuple[Lfm2MoeForCausalLM, Path]:
    """Create a real 2-layer LFM2-MoE (layer 0 dense ShortConv, layer 1 8-expert MoE GQA)."""
    torch.manual_seed(123)
    cfg = Lfm2MoeConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_dense_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        layer_types=["conv", "full_attention"],
        conv_L_cache=3,
        conv_bias=False,
        use_expert_bias=True,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    model = Lfm2MoeForCausalLM(cfg).eval()

    ckpt_dir = tmp_dir / "mini_lfm2_moe_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save weights in the EXACT HF LiquidAI/LFM2-8B-A1B format (per-expert w1/w2/w3)!
    sd = {}
    for k, v in model.state_dict().items():
        if k == "lm_head.weight":
            continue
        if k.endswith(".experts.gate_up_proj"):
            pref = k.removesuffix(".gate_up_proj")
            for e in range(cfg.num_experts):
                w1, w3 = v[e].chunk(2, dim=0)
                sd[f"{pref}.{e}.w1.weight"] = w1.contiguous()
                sd[f"{pref}.{e}.w3.weight"] = w3.contiguous()
        elif k.endswith(".experts.down_proj"):
            pref = k.removesuffix(".down_proj")
            for e in range(cfg.num_experts):
                sd[f"{pref}.{e}.w2.weight"] = v[e].contiguous()
        else:
            sd[k] = v.contiguous()

    save_file(sd, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    return model, ckpt_dir


def test_e2e_encrypted_lfm2_moe_all_modes_and_2limb(tmp_path: Path):
    """Verify LFM2-MoE compiles & runs encrypted in oblivious, decoy, and routed modes (2-limb Half-Ring!)."""
    ref_model, ckpt_dir = _make_mini_lfm2_moe_checkpoint(tmp_path)

    bundle_dir = build_bundle(str(ckpt_dir), tmp_path / "bundle", include_lm_head=True)
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    plan = manifest["plan"]
    assert len(plan["moe_ops"]) == 1, f"Expected 1 MoE op, got {len(plan['moe_ops'])}"
    assert plan["moe_ops"][0]["num_experts"] == 8
    assert plan["moe_ops"][0]["storage_format"] == "per_expert_w132"

    # Run in 2-limb W6A8 + Half-Ring Zero-Swap mode!
    server = PhantxmServerEngine(bundle_dir, backend="cpu", preset="2limb", weight_bits=6, use_half_ring=True)
    prompt_ids = torch.tensor([[7, 19, 42]], dtype=torch.long)

    with torch.no_grad():
        ref_out = ref_model(input_ids=prompt_ids, use_cache=True)
        next_tok = torch.argmax(ref_out.logits[:, -1:, :], dim=-1)
        ref_dec = ref_model(input_ids=next_tok, cache=ref_out.past_key_values, use_cache=True)

    import phantxm.runtime.client as client_mod

    orig_tok = client_mod.AutoTokenizer.from_pretrained
    client_mod.AutoTokenizer.from_pretrained = lambda *a, **kw: None
    try:
        prev_prefill = None
        prev_decode = None
        for moe_mode in ("oblivious", "decoy", "routed"):
            transport = LocalTransport(server)
            client = PhantxmClient(
                bundle_dir,
                transport,
                device="cpu",
                dtype=torch.float32,
                preset="2limb",
                weight_bits=6,
                act_bits=8,
                use_half_ring=True,
                moe_mode=moe_mode,
                decoy_pool=4,
            )
            # Zero nn.Linear layers on client!
            linear_mods = [n for n, m in client.model.named_modules() if isinstance(m, torch.nn.Linear)]
            assert len(linear_mods) == 0, f"Client still has Linear modules: {linear_mods}"

            with torch.no_grad():
                enc_out = client.model(input_ids=prompt_ids, use_cache=True)
                rel_p = (torch.norm(enc_out.logits - ref_out.logits) / torch.norm(ref_out.logits)).item()
                assert rel_p < 0.15, f"[{moe_mode}] prefill rel_err too high: {rel_p}"
                assert int(torch.argmax(enc_out.logits[0, -1])) == int(torch.argmax(ref_out.logits[0, -1]))

                enc_dec = client.model(input_ids=next_tok, cache=enc_out.past_key_values, use_cache=True)
                rel_d = (torch.norm(enc_dec.logits - ref_dec.logits) / torch.norm(ref_dec.logits)).item()
                assert rel_d < 0.25, f"[{moe_mode}] decode rel_err too high: {rel_d}"
                assert int(torch.argmax(enc_dec.logits[0, -1])) == int(torch.argmax(ref_dec.logits[0, -1]))

                if prev_prefill is not None:
                    torch.testing.assert_close(enc_out.logits, prev_prefill, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(enc_dec.logits, prev_decode, atol=1e-5, rtol=1e-5)
                prev_prefill = enc_out.logits.clone()
                prev_decode = enc_dec.logits.clone()
                print(
                    f"[LFM2-MoE 2-Limb {moe_mode:9s}] prefill_err={rel_p:.4f} | decode_err={rel_d:.4f} | RPCs={transport.rpc_count}"
                )
    finally:
        client_mod.AutoTokenizer.from_pretrained = orig_tok
