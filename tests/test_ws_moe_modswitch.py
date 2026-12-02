"""Test binary WebSocket MoE RPC (`OP_MOE_RPC`), 1-Limb Downlink ModSwitch, and Batched Sibling RPC (`OP_BATCH_RPC`)."""

import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

from safetensors.torch import save_file
import torch
from transformers.models.qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

from phantxm.compiler.builder import build_bundle
import phantxm.runtime.client as client_mod
from phantxm.runtime.client import PhantxmClient
from phantxm.runtime.server import PhantxmServerEngine
from phantxm.runtime.transport import LocalTransport, WebSocketTransport
from tests.test_moe import _make_mini_lfm2_moe_checkpoint


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _spawn_uvicorn_server(bundle_dir: Path, port: int, downlink_modswitch: bool = True) -> subprocess.Popen:
    code = (
        "import uvicorn; from phantxm.runtime.server import create_fastapi_app; "
        f"app = create_fastapi_app({str(bundle_dir)!r}, backend='cpu', preset='2limb', "
        f"weight_bits=6, downlink_modswitch={downlink_modswitch!r}); "
        f"uvicorn.run(app, host='127.0.0.1', port={port}, log_level='error', ws_max_size=64*1024*1024)"
    )
    proc = subprocess.Popen([sys.executable, "-c", code])
    for _ in range(100):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError("uvicorn test server failed to start")


def test_live_websocket_moe_and_1limb_downlink_modswitch(tmp_path: Path):
    """Verify two-process FastAPI `/ws` + MoE (`OP_MOE_RPC`) + 2.13x 1-limb BGV downlink modulus switching!"""
    ref_model, ckpt_dir = _make_mini_lfm2_moe_checkpoint(tmp_path)
    bundle_dir = build_bundle(str(ckpt_dir), tmp_path / "bundle_lfm", include_lm_head=False)

    srv_full = PhantxmServerEngine(bundle_dir, backend="cpu", preset="2limb", weight_bits=6, downlink_modswitch=False)
    tr_full = LocalTransport(srv_full)

    port = _free_port()
    proc = _spawn_uvicorn_server(bundle_dir, port, downlink_modswitch=True)
    orig_tok = client_mod.AutoTokenizer.from_pretrained
    client_mod.AutoTokenizer.from_pretrained = lambda *a, **kw: None
    ws = WebSocketTransport(f"ws://127.0.0.1:{port}/ws")
    try:
        cli_full = PhantxmClient(
            bundle_dir, tr_full, device="cpu", preset="2limb", weight_bits=6, act_bits=8,
            moe_mode="routed", local_lm_head=True,
        )
        cli_ws = PhantxmClient(
            bundle_dir, ws, device="cpu", preset="2limb", weight_bits=6, act_bits=8,
            moe_mode="routed", local_lm_head=True,
        )
        tr_full.bytes_down = ws.bytes_down = 0
        prompt_ids = torch.tensor([[7, 19]], dtype=torch.long)
        with torch.no_grad():
            ref_logits = ref_model(input_ids=prompt_ids, use_cache=False).logits
            full_logits = cli_full.model(input_ids=prompt_ids, use_cache=False).logits
            ws_logits = cli_ws.model(input_ids=prompt_ids, use_cache=False).logits

        ratio = tr_full.bytes_down / max(1, ws.bytes_down)
        assert ratio > 2.05, f"Expected >2.05x downlink compression, got {ratio:.3f}x"
        torch.testing.assert_close(ws_logits, full_logits, atol=1e-4, rtol=1e-4)
        rel_ref = (torch.norm(ws_logits - ref_logits) / torch.norm(ref_logits)).item()
        assert rel_ref < 0.08, f"Encrypted WS+ModSwitch rel_err vs FP32 ref too high: {rel_ref}"
        assert torch.equal(ws_logits.argmax(dim=-1), ref_logits.argmax(dim=-1))
    finally:
        ws.close()
        proc.terminate()
        proc.wait(timeout=5)
        client_mod.AutoTokenizer.from_pretrained = orig_tok


def test_qwen35_moe_shared_expert_batched_rpc(tmp_path: Path):
    """Verify `OP_BATCH_RPC` fuses `shared_expert` + `experts` from 4 RTTs -> 2 RTTs/layer over WebSocket!"""
    torch.manual_seed(77)
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=256,
        hidden_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["full_attention"],
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3_5MoeForCausalLM(cfg).eval()

    ckpt_dir = tmp_path / "mini_q35_moe"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(sd, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe", "text_config": cfg.to_dict()}))

    bundle_dir = build_bundle(str(ckpt_dir), tmp_path / "bundle_q35", include_lm_head=False)

    port = _free_port()
    proc = _spawn_uvicorn_server(bundle_dir, port, downlink_modswitch=True)
    orig_tok = client_mod.AutoTokenizer.from_pretrained
    client_mod.AutoTokenizer.from_pretrained = lambda *a, **kw: None
    ws = WebSocketTransport(f"ws://127.0.0.1:{port}/ws")
    try:
        cli = PhantxmClient(
            bundle_dir, ws, device="cpu", preset="2limb", weight_bits=6, act_bits=8,
            moe_mode="routed", local_lm_head=True,
        )
        ws.rpc_count = 0
        ids = torch.tensor([[5, 12]], dtype=torch.long)
        with torch.no_grad():
            ref_out = model(input_ids=ids, use_cache=False).logits
            enc_out = cli.model(input_ids=ids, use_cache=False).logits

        assert ws.rpc_count == 4, f"Expected 4 pipelined RTTs for 1 Qwen3.5-MoE layer, got {ws.rpc_count}"
        rel_err = (torch.norm(enc_out - ref_out) / torch.norm(ref_out)).item()
        assert rel_err < 0.08, f"Batched Qwen3.5-MoE rel_err too high: {rel_err}"
    finally:
        ws.close()
        proc.terminate()
        proc.wait(timeout=5)
        client_mod.AutoTokenizer.from_pretrained = orig_tok
