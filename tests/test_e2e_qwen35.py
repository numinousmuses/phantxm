"""End-to-end encrypted Qwen 3.5 test (DeltaNet + Full Attention + Cache + Fused RPCs)."""

import json
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from phantxm.compiler.builder import build_bundle
from phantxm.runtime.client import PhantxmClient
from phantxm.runtime.server import PhantxmServerEngine
from phantxm.runtime.transport import LocalTransport


def _make_mini_qwen35_checkpoint(tmp_dir: Path) -> tuple[Qwen3_5ForCausalLM, Path]:
    """Create a real 2-layer Qwen 3.5 model (1 Gated DeltaNet + 1 Full Attention) on disk."""
    torch.manual_seed(42)
    cfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["linear_attention", "full_attention"],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_value_head_dim=32,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3_5ForCausalLM(cfg).eval()

    ckpt_dir = tmp_dir / "mini_qwen35_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save weights with the exact multimodal prefix ("model.language_model.*") used by Qwen3.5-4B/9B
    sd = {}
    for k, v in model.state_dict().items():
        if k == "lm_head.weight":
            continue  # tied to embed_tokens
        if k.startswith("model."):
            sd["model.language_model." + k[len("model.") :]] = v.contiguous()
        else:
            sd[k] = v.contiguous()
    save_file(sd, str(ckpt_dir / "model.safetensors"))

    full_cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": True,
        "text_config": cfg.to_dict(),
    }
    (ckpt_dir / "config.json").write_text(json.dumps(full_cfg, indent=2))
    return model, ckpt_dir


def test_e2e_encrypted_qwen35_prefill_and_decode(tmp_path: Path):
    """Verify 100% encrypted Qwen 3.5 forward pass (DeltaNet + FullAttn + Cache) matches plaintext."""
    ref_model, ckpt_dir = _make_mini_qwen35_checkpoint(tmp_path)

    # 1. Run `phantxm build`
    bundle_dir = build_bundle(str(ckpt_dir), tmp_path / "bundle", include_lm_head=True)
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    ops = manifest["plan"]["server_ops"]
    # 2 layers * 4 fused ops + 1 lm_head = 9 ops
    assert len(ops) == 9, f"Expected 9 fused ops, got {len(ops)}"
    assert ops[0]["name"] == "layers.0.linear_attn.in_proj_fused"
    assert ops[0]["sub_names"] == ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"]
    assert ops[4]["name"] == "layers.1.self_attn.qkv_fused"
    assert ops[4]["sub_names"] == ["q_proj", "k_proj", "v_proj"]

    # 2. Spin up blind server & thin client (bypassing tokenizer for synthetic vocab)
    server = PhantxmServerEngine(bundle_dir, backend="cpu")
    transport = LocalTransport(server)

    # Build client without tokenizer file (monkeypatch AutoTokenizer)
    import phantxm.runtime.client as client_mod

    orig_tok = client_mod.AutoTokenizer.from_pretrained
    client_mod.AutoTokenizer.from_pretrained = lambda *a, **kw: None
    try:
        client = PhantxmClient(bundle_dir, transport, act_bits=10, device="cpu", dtype=torch.float32)
    finally:
        client_mod.AutoTokenizer.from_pretrained = orig_tok

    # Verify client holds ZERO nn.Linear modules!
    linear_mods = [n for n, m in client.model.named_modules() if isinstance(m, torch.nn.Linear)]
    assert len(linear_mods) == 0, f"Client still has plaintext Linear modules: {linear_mods}"

    # 3. Compare encrypted vs plaintext PREFILL (3 tokens) + 2 DECODE steps!
    prompt_ids = torch.tensor([[12, 45, 78]], dtype=torch.long)
    with torch.no_grad():
        ref_out = ref_model(input_ids=prompt_ids, use_cache=True)
        enc_out = client.model(input_ids=prompt_ids, use_cache=True)

        ref_logits = ref_out.logits
        enc_logits = enc_out.logits
        rel_err_prefill = (
            torch.norm(enc_logits - ref_logits) / torch.norm(ref_logits)
        ).item()
        print(f"\n[E2E Qwen3.5 Prefill] Logit rel L2 error: {rel_err_prefill:.5f} | RPCs: {transport.rpc_count}")
        assert rel_err_prefill < 0.03
        assert int(torch.argmax(enc_logits[0, -1])) == int(torch.argmax(ref_logits[0, -1]))
        # Exact RPC count for 2 layers + lm_head = 9 RPCs (sibling fusion worked!)
        assert transport.rpc_count == 9

        # Decode step 1 (tests BOTH DeltaNet recurrent state AND Full-Attn KV cache!)
        next_tok = torch.argmax(ref_logits[:, -1:, :], dim=-1)
        ref_dec1 = ref_model(input_ids=next_tok, past_key_values=ref_out.past_key_values, use_cache=True)
        enc_dec1 = client.model(input_ids=next_tok, past_key_values=enc_out.past_key_values, use_cache=True)
        rel_err_dec1 = (
            torch.norm(enc_dec1.logits - ref_dec1.logits) / torch.norm(ref_dec1.logits)
        ).item()
        print(f"[E2E Qwen3.5 Decode-1] Logit rel L2 error: {rel_err_dec1:.5f} | Total RPCs: {transport.rpc_count}")
        assert rel_err_dec1 < 0.03
        assert int(torch.argmax(enc_dec1.logits[0, -1])) == int(torch.argmax(ref_dec1.logits[0, -1]))
        assert transport.rpc_count == 18
