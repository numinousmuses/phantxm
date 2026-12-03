"""Phantxm thin client: runs exact nonlinearities & KV/DeltaNet/Conv cache locally, offloads Dense & MoE encrypted."""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from phantxm.compiler.splitter import LinearOpSpec, MoEOpSpec, ModelSplitPlan
from phantxm.crypto.bgv import BGVContext
from phantxm.crypto.bsgs import get_half_mode
from phantxm.crypto.params import (
    DEFAULT_PARAMS,
    PRESET_PARAMS,
    select_op_weight_bits,
    weight_scale_multiplier,
)
from phantxm.crypto.wire import (
    deserialize_and_decrypt_modswitched_1limb,
    deserialize_full_arrays,
    is_modswitched_1limb_buf,
    serialize_seeded_arrays,
)
from .transport import PhantxmTransport


class _MuseGlimmerTextCausalLM(nn.Module):
    """Lightweight text-only CausalLM wrapper for MuseGlimmerTextModel + lm_head (no vision tower)."""

    def __init__(self, text_cfg) -> None:
        super().__init__()
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel

        self.config = text_cfg
        self.model = MuseGlimmerTextModel(text_cfg)
        self.lm_head = nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        cache=None,
        past_key_values=None,
        use_cache: bool | None = True,
        logits_to_keep: int = 0,
        **kwargs,
    ):
        from transformers.modeling_outputs import CausalLMOutputWithPast

        kv = cache if cache is not None else past_key_values
        outputs = self.model(input_ids=input_ids, cache=kv, use_cache=use_cache, **kwargs)
        hidden = outputs.last_hidden_state
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            hidden = hidden[:, -logits_to_keep:, :]
        logits = self.lm_head(hidden)
        return CausalLMOutputWithPast(
            logits=logits,
            past_key_values=outputs.past_key_values,
        )


class _FusedGroupCoordinator:
    """Coordinates a fused sibling nn.Linear group so input encryption & server RPC happen ONCE."""

    def encode_wire(self, x_2d: torch.Tensor) -> Tuple[bytes, tuple]:
        p = self.client.ctx.params
        n_tokens, K = int(x_2d.shape[0]), int(x_2d.shape[1])
        n_in_ct = (K + p.N - 1) // p.N
        hm = self.half_mode
        t_enc = time.perf_counter()
        if self.client._cheetah_crypto is not None:
            seeds_g, c0_g, x_scales_g = self.client._cheetah_crypto.encrypt_gpu(
                x_2d, act_bits=self.client.act_bits, w_w=self.cheetah_w, return_c1=False
            )
            up_buf = serialize_seeded_arrays(seeds_g.cpu().numpy(), c0_g.cpu().numpy().view(np.uint32))
            self.client.stats["client_enc_ms"] += (time.perf_counter() - t_enc) * 1000.0
            return up_buf, ("cheetah", n_tokens, x_scales_g)
        if self.client._gpu_crypto is not None:
            seeds, c0_in, x_scales_gpu = self.client._gpu_crypto.quantize_and_encrypt(
                x_2d, act_bits=self.client.act_bits, half_mode=hm
            )
            up_buf = serialize_seeded_arrays(seeds, c0_in)
            self.client.stats["client_enc_ms"] += (time.perf_counter() - t_enc) * 1000.0
            return up_buf, ("gpu", n_tokens, x_scales_gpu)

        x_np = x_2d.detach().float().cpu().numpy()
        up_buf, x_scales = self.client.ctx.quantize_encrypt_wire_seeded(
            self.client.sk, x_np, self.client.act_bits, hm
        )
        self.client.stats["client_enc_ms"] += (time.perf_counter() - t_enc) * 1000.0
        return up_buf, ("cpu", n_tokens, x_scales)

    def decode_wire(self, down_buf: bytes, dctx: tuple, orig_device, orig_dtype) -> torch.Tensor:
        p = self.client.ctx.params
        mode, n_tokens, x_scales = dctx
        n_out_ct = (self.op.out_features + p.N - 1) // p.N
        hm = self.half_mode
        t_dec = time.perf_counter()

        if is_modswitched_1limb_buf(down_buf):
            xs_np = x_scales.cpu().numpy() if isinstance(x_scales, torch.Tensor) else x_scales
            y_fp = self.client.ctx.decrypt_rescale_modswitched_1limb(
                self.client.sk, down_buf, xs_np, self.w_scales, n_tokens, self.op.out_features, hm
            )
            self.client.stats["client_dec_ms"] += (time.perf_counter() - t_dec) * 1000.0
            return torch.from_numpy(y_fp).to(device=orig_device, dtype=orig_dtype)

        if mode == "cheetah":
            c0_out, c1_out = deserialize_full_arrays(down_buf, p)
            y0_g = torch.from_numpy(np.ascontiguousarray(c0_out).view(np.int32)).to(self.client.device)
            y1_g = torch.from_numpy(np.ascontiguousarray(c1_out).view(np.int32)).to(self.client.device)
            y_gpu = self.client._cheetah_crypto.decrypt_rescale_gpu(
                y0_g, y1_g, x_scales, self.w_scales_gpu, n_tokens,
                self.op.out_features, self.cheetah_h, self.cheetah_w,
            )
            self.client.stats["client_dec_ms"] += (time.perf_counter() - t_dec) * 1000.0
            return y_gpu.to(device=orig_device, dtype=orig_dtype)

        if mode == "gpu":
            c0_out, c1_out = deserialize_full_arrays(down_buf, p)
            assert c0_out.shape[0] == n_tokens * n_out_ct
            y_gpu = self.client._gpu_crypto.decrypt_and_rescale(
                c0_out, c1_out, n_tokens, self.op.out_features, x_scales, self.w_scales_gpu, half_mode=hm
            )
            self.client.stats["client_dec_ms"] += (time.perf_counter() - t_dec) * 1000.0
            return y_gpu.to(device=orig_device, dtype=orig_dtype)

        c0_out, c1_out = deserialize_full_arrays(down_buf, p)
        assert c0_out.shape[0] == n_tokens * n_out_ct
        dec_slots = self.client.ctx.decrypt_batch_arrays(self.client.sk, c0_out, c1_out)
        dec_2d = dec_slots.reshape(n_tokens, n_out_ct * p.N)
        if hm == 2:
            dec_out = dec_2d[:, : self.op.out_features] + dec_2d[:, p.half_N : p.half_N + self.op.out_features]
        else:
            dec_out = dec_2d[:, : self.op.out_features]
        y_fp = dec_out.astype(np.float32) * (x_scales[:, None] * self.w_scales[None, :])
        self.client.stats["client_dec_ms"] += (time.perf_counter() - t_dec) * 1000.0
        return torch.from_numpy(y_fp).to(device=orig_device, dtype=orig_dtype)

    def __init__(
        self,
        op: LinearOpSpec,
        w_scales: torch.Tensor,
        client: "PhantxmClient",
    ) -> None:
        self.op = op
        wb = select_op_weight_bits(op.in_features, client.preset, client.weight_bits_arg)
        w_sc = w_scales.float() * weight_scale_multiplier(wb)
        self.w_scales = w_sc.cpu().numpy()  # (M,)
        self.w_scales_gpu = w_sc.to(client.device) if (client._gpu_crypto is not None or client._cheetah_crypto is not None) else None
        self.client = client
        self.half_mode = (
            get_half_mode(op.out_features, op.in_features, client.ctx.params.half_N)
            if client.use_half_ring
            else 0
        )
        if client._cheetah_crypto is not None:
            from phantxm.cuda.cheetah_engine import select_cheetah_tile

            self.cheetah_h, self.cheetah_w = select_cheetah_tile(
                op.out_features, op.in_features, client.ctx.params.N
            )
        else:
            self.cheetah_h = self.cheetah_w = 0
        self._last_input_ref: Optional[torch.Tensor] = None
        self._pending_outputs: Dict[str, torch.Tensor] = {}

    def forward_sub(self, sub_name: str, x: torch.Tensor) -> torch.Tensor:
        if self._last_input_ref is x and sub_name in self._pending_outputs:
            out = self._pending_outputs.pop(sub_name)
            if not self._pending_outputs:
                self._last_input_ref = None
            return out

        orig_shape = x.shape[:-1]
        orig_dtype = x.dtype
        orig_device = x.device
        K = x.shape[-1]
        assert K == self.op.in_features, f"Expected K={self.op.in_features}, got {K}"

        p = self.client.ctx.params
        n_in_ct = (K + p.N - 1) // p.N
        n_out_ct = (self.op.out_features + p.N - 1) // p.N
        hm = self.half_mode

        if self.client._cheetah_crypto is not None and getattr(self.client.transport, "supports_direct_gpu", False):
            # Cheetah Zero-Rotation Coeff-Packed RLWE (3 fused launches, ZERO Galois keys!)
            x_2d_gpu = x.detach().reshape(-1, K)
            n_tokens = int(x_2d_gpu.shape[0])
            chunk_b = 32 if (self.op.out_features >= 65536 and n_tokens > 32) else n_tokens
            outs_gpu = []
            for b0 in range(0, n_tokens, chunk_b):
                xb = x_2d_gpu[b0 : b0 + chunk_b]
                nb = int(xb.shape[0])
                t_enc = time.perf_counter()
                seeds_gpu, c0_gpu, c1_gpu, x_scales_gpu = self.client._cheetah_crypto.encrypt_gpu(
                    xb, act_bits=self.client.act_bits, w_w=self.cheetah_w, return_c1=True
                )
                self.client.stats["client_enc_ms"] += (time.perf_counter() - t_enc) * 1000.0

                y0_gpu, y1_gpu, srv_ms = self.client.transport.cheetah_linear_gpu(
                    self.op.op_id, nb, seeds_gpu, c0_gpu, c1_gpu
                )
                self.client.stats["server_ms"] += srv_ms

                t_dec = time.perf_counter()
                yb_gpu = self.client._cheetah_crypto.decrypt_rescale_gpu(
                    y0_gpu, y1_gpu, x_scales_gpu, self.w_scales_gpu, nb,
                    self.op.out_features, self.cheetah_h, self.cheetah_w,
                )
                self.client.stats["client_dec_ms"] += (time.perf_counter() - t_dec) * 1000.0
                outs_gpu.append(yb_gpu.to(device=orig_device, dtype=orig_dtype))
                del y0_gpu, y1_gpu, c0_gpu, c1_gpu, seeds_gpu
            y_gpu = outs_gpu[0] if len(outs_gpu) == 1 else torch.cat(outs_gpu, dim=0)
            y_tensor = y_gpu.reshape(*orig_shape, self.op.out_features)
        elif self.client._gpu_crypto is not None and getattr(self.client.transport, "supports_direct_gpu", False):
            # Zero-copy GPUDirect ciphertext channel (ZERO Python bytes copies!)
            x_2d_gpu = x.detach().reshape(-1, K)
            n_tokens = int(x_2d_gpu.shape[0])
            t_enc = time.perf_counter()
            seeds_gpu, c0_gpu, x_scales_gpu = self.client._gpu_crypto.quantize_and_encrypt_gpu(
                x_2d_gpu, act_bits=self.client.act_bits, half_mode=hm
            )
            self.client.stats["client_enc_ms"] += (time.perf_counter() - t_enc) * 1000.0

            y0_gpu, y1_gpu, srv_ms = self.client.transport.encrypted_linear_gpu(
                self.client.session_id, self.op.op_id, n_tokens, seeds_gpu, c0_gpu
            )
            self.client.stats["server_ms"] += srv_ms

            t_dec = time.perf_counter()
            y_gpu = self.client._gpu_crypto.decrypt_and_rescale_gpu(
                y0_gpu, y1_gpu, n_tokens, self.op.out_features, x_scales_gpu, self.w_scales_gpu, half_mode=hm
            )
            self.client.stats["client_dec_ms"] += (time.perf_counter() - t_dec) * 1000.0
            y_tensor = y_gpu.to(device=orig_device, dtype=orig_dtype).reshape(
                *orig_shape, self.op.out_features
            )
        else:
            x_2d = x.detach().reshape(-1, K)
            n_tokens = int(x_2d.shape[0])
            up_buf, dctx = self.encode_wire(x_2d)
            down_buf, srv_ms = self.client.transport.encrypted_linear(
                self.client.session_id, self.op.op_id, n_tokens, up_buf
            )
            self.client.stats["server_ms"] += srv_ms
            y_2d = self.decode_wire(down_buf, dctx, orig_device, orig_dtype)
            y_tensor = y_2d.reshape(*orig_shape, self.op.out_features)

        if len(self.op.sub_names) == 1:
            return y_tensor

        splits = torch.split(y_tensor, self.op.split_sizes, dim=-1)
        pending = {name: t for name, t in zip(self.op.sub_names, splits)}
        out = pending.pop(sub_name)
        self._last_input_ref = x
        self._pending_outputs = pending
        return out


class PhantxmLinearProxy(nn.Module):
    """Drop-in zero-weight replacement for nn.Linear that routes through a fused encrypted RPC."""

    def __init__(self, coordinator: _FusedGroupCoordinator, sub_name: str) -> None:
        super().__init__()
        self.coordinator = coordinator
        self.sub_name = sub_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.coordinator.forward_sub(self.sub_name, x)


class PhantxmExpertsProxy(nn.Module):
    """Universal zero-weight encrypted MoE Experts proxy (LFM2, Qwen3.6-MoE, Flint, Inkling2Loop).

    Supports three explicit privacy modes (`client.moe_mode`):
      - "oblivious" (default): evaluates ALL E experts -> 0-bit routing leakage!
      - "decoy":               evaluates shuffled pool of M experts (active union + random decoys)
      - "routed":              evaluates only active expert union (activations & matmuls still 100% encrypted)
    """

    def __init__(
        self,
        moe: MoEOpSpec,
        gu_scales: torch.Tensor,         # (E, 2*d)
        dn_exp_scales: torch.Tensor,     # (E,)
        dn_row_scales: torch.Tensor,     # (H,)
        client: "PhantxmClient",
        gate_act_fn=None,
    ) -> None:
        super().__init__()
        self.moe = moe
        self.client = client
        self.num_experts = moe.num_experts
        self.hidden_dim = moe.hidden_size
        self.intermediate_dim = moe.moe_intermediate_size
        self.gate_act_fn = gate_act_fn

        wb_gu = select_op_weight_bits(moe.hidden_size, client.preset, client.weight_bits_arg)
        wb_dn = select_op_weight_bits(
            max(1, moe.top_k) * moe.moe_intermediate_size, client.preset, client.weight_bits_arg
        )
        gu_sc_f32 = gu_scales.float() * weight_scale_multiplier(wb_gu)
        dn_row_sc_f32 = dn_row_scales.float() * weight_scale_multiplier(wb_dn)
        self.gu_scales = gu_sc_f32.to(client.device)       # (E, 2*d)
        self.gu_scales_np = gu_sc_f32.cpu().numpy()        # (E, 2*d) cached on host
        self.dn_exp_scales = dn_exp_scales.float().to(client.device)  # (E,)
        self.dn_row_scales = dn_row_sc_f32.to(client.device)          # (H,)
        self.dn_row_scales_np = dn_row_sc_f32.cpu().numpy()           # (H,) cached on host
        if client._cheetah_crypto is not None:
            from phantxm.cuda.cheetah_engine import select_cheetah_tile

            self.cheetah_gu_h, self.cheetah_gu_w = select_cheetah_tile(
                moe.num_experts * 2 * moe.moe_intermediate_size, moe.hidden_size,
                client.ctx.params.N, align_m=2 * moe.moe_intermediate_size,
            )
            self.cheetah_dn_h, self.cheetah_dn_w = select_cheetah_tile(
                moe.hidden_size, moe.num_experts * moe.moe_intermediate_size,
                client.ctx.params.N, align_k=moe.moe_intermediate_size,
            )
        else:
            self.cheetah_gu_h = self.cheetah_gu_w = self.cheetah_dn_h = self.cheetah_dn_w = 0

    def _select_pool(self, top_k_index: torch.Tensor) -> Optional[List[int]]:
        import math

        mode = self.client.moe_mode
        if mode == "oblivious":
            return None
        active = sorted(set(int(x) for x in top_k_index.detach().cpu().reshape(-1).tolist() if 0 <= x < self.num_experts))
        if mode == "routed":
            return active if active else [0]
        # In Cheetah mode every single expert is tile-aligned -> exact decoy_pool size with zero lifting!
        if self.client.scheme != "cheetah":
            N = self.client.ctx.params.N
            d_e = self.intermediate_dim
            block_e = N // math.gcd(N, d_e)
            if block_e <= self.client.decoy_pool and self.num_experts % block_e == 0:
                num_blocks = self.num_experts // block_e
                active_blocks = sorted(set(e // block_e for e in active))
                target_blocks = min(num_blocks, max(len(active_blocks), (self.client.decoy_pool + block_e - 1) // block_e))
                if target_blocks >= num_blocks:
                    return None
                active_bset = set(active_blocks)
                cand_blocks = [b for b in range(num_blocks) if b not in active_bset]
                chosen_blocks = active_blocks + random.sample(cand_blocks, target_blocks - len(active_blocks))
                random.shuffle(chosen_blocks)
                pool: List[int] = []
                for b in chosen_blocks:
                    pool.extend(range(b * block_e, (b + 1) * block_e))
                return pool

        target_m = min(self.num_experts, max(len(active), self.client.decoy_pool))
        if target_m >= self.num_experts:
            return None
        active_set = set(active)
        candidates = [e for e in range(self.num_experts) if e not in active_set]
        decoys = random.sample(candidates, target_m - len(active))
        pool = active + decoys
        random.shuffle(pool)
        return pool

    def _run_moe_rpc(
        self,
        is_down: bool,
        x_2d: torch.Tensor,
        out_features: int,
        w_scales_gpu: torch.Tensor,
        expert_pool: Optional[List[int]],
    ) -> torch.Tensor:
        p = self.client.ctx.params
        n_tokens, K = x_2d.shape
        hm = get_half_mode(out_features, K, p.half_N) if self.client.use_half_ring else 0
        n_in_ct = (K + p.N - 1) // p.N
        n_out_ct = (out_features + p.N - 1) // p.N

        if self.client._cheetah_crypto is not None and getattr(self.client.transport, "supports_direct_gpu", False):
            # Cheetah Zero-Rotation Coeff-Packed RLWE MoE (ZERO Galois keys, 100% Pre-NTT!)
            h_w, w_w = (self.cheetah_dn_h, self.cheetah_dn_w) if is_down else (self.cheetah_gu_h, self.cheetah_gu_w)
            t_enc = time.perf_counter()
            seeds_gpu, c0_gpu, c1_gpu, x_scales_gpu = self.client._cheetah_crypto.encrypt_gpu(
                x_2d, act_bits=self.client.act_bits, w_w=w_w, return_c1=True
            )
            self.client.stats["client_enc_ms"] += (time.perf_counter() - t_enc) * 1000.0

            y0_gpu, y1_gpu, srv_ms = self.client.transport.cheetah_moe_gpu(
                self.moe.moe_id, is_down, n_tokens, expert_pool, seeds_gpu, c0_gpu, c1_gpu
            )
            self.client.stats["server_ms"] += srv_ms

            t_dec = time.perf_counter()
            y_gpu = self.client._cheetah_crypto.decrypt_rescale_gpu(
                y0_gpu, y1_gpu, x_scales_gpu, w_scales_gpu, n_tokens, out_features, h_w, w_w
            )
            self.client.stats["client_dec_ms"] += (time.perf_counter() - t_dec) * 1000.0
            return y_gpu
        elif self.client._gpu_crypto is not None and getattr(self.client.transport, "supports_direct_gpu", False):
            t_enc = time.perf_counter()
            seeds_gpu, c0_gpu, x_scales_gpu = self.client._gpu_crypto.quantize_and_encrypt_gpu(
                x_2d, act_bits=self.client.act_bits, half_mode=hm
            )
            self.client.stats["client_enc_ms"] += (time.perf_counter() - t_enc) * 1000.0

            y0_gpu, y1_gpu, srv_ms = self.client.transport.encrypted_moe_gpu(
                self.client.session_id, self.moe.moe_id, is_down, n_tokens, expert_pool, seeds_gpu, c0_gpu
            )
            self.client.stats["server_ms"] += srv_ms

            t_dec = time.perf_counter()
            y_gpu = self.client._gpu_crypto.decrypt_and_rescale_gpu(
                y0_gpu, y1_gpu, n_tokens, out_features, x_scales_gpu, w_scales_gpu, half_mode=hm
            )
            self.client.stats["client_dec_ms"] += (time.perf_counter() - t_dec) * 1000.0
            return y_gpu

        up_buf, dctx = self.encode_moe_wire(is_down, x_2d, out_features, w_scales_gpu)
        down_buf, srv_ms = self.client.transport.encrypted_moe(
            self.client.session_id, self.moe.moe_id, is_down, int(n_tokens), expert_pool, up_buf
        )
        self.client.stats["server_ms"] += srv_ms
        return self.decode_moe_wire(down_buf, dctx, x_2d.device)

    def encode_moe_wire(
        self, is_down: bool, x_2d: torch.Tensor, out_features: int, w_scales_gpu: torch.Tensor
    ) -> Tuple[bytes, tuple]:
        p = self.client.ctx.params
        n_tokens, K = int(x_2d.shape[0]), int(x_2d.shape[1])
        hm = get_half_mode(out_features, K, p.half_N) if self.client.use_half_ring else 0
        n_in_ct = (K + p.N - 1) // p.N
        h_w, w_w = (self.cheetah_dn_h, self.cheetah_dn_w) if is_down else (self.cheetah_gu_h, self.cheetah_gu_w)
        t_enc = time.perf_counter()

        if self.client._cheetah_crypto is not None:
            seeds_g, c0_g, x_scales_g = self.client._cheetah_crypto.encrypt_gpu(
                x_2d, act_bits=self.client.act_bits, w_w=w_w, return_c1=False
            )
            up_buf = serialize_seeded_arrays(seeds_g.cpu().numpy(), c0_g.cpu().numpy().view(np.uint32))
            self.client.stats["client_enc_ms"] += (time.perf_counter() - t_enc) * 1000.0
            return up_buf, ("cheetah", n_tokens, out_features, hm, h_w, w_w, x_scales_g, w_scales_gpu)

        if self.client._gpu_crypto is not None:
            seeds, c0_in, x_scales_gpu = self.client._gpu_crypto.quantize_and_encrypt(
                x_2d, act_bits=self.client.act_bits, half_mode=hm
            )
            up_buf = serialize_seeded_arrays(seeds, c0_in)
            self.client.stats["client_enc_ms"] += (time.perf_counter() - t_enc) * 1000.0
            return up_buf, ("gpu", n_tokens, out_features, hm, h_w, w_w, x_scales_gpu, w_scales_gpu)

        x_np = x_2d.detach().float().cpu().numpy()
        up_buf, x_scales = self.client.ctx.quantize_encrypt_wire_seeded(
            self.client.sk, x_np, self.client.act_bits, hm
        )
        self.client.stats["client_enc_ms"] += (time.perf_counter() - t_enc) * 1000.0
        return up_buf, ("cpu", n_tokens, out_features, hm, h_w, w_w, x_scales, w_scales_gpu)

    def decode_moe_wire(self, down_buf: bytes, dctx: tuple, out_device) -> torch.Tensor:
        p = self.client.ctx.params
        mode, n_tokens, out_features, hm, h_w, w_w, x_scales, w_scales_gpu = dctx
        n_out_ct = (out_features + p.N - 1) // p.N
        t_dec = time.perf_counter()

        if is_modswitched_1limb_buf(down_buf):
            xs_np = x_scales.cpu().numpy() if isinstance(x_scales, torch.Tensor) else x_scales
            ws_np = w_scales_gpu.cpu().numpy() if isinstance(w_scales_gpu, torch.Tensor) else w_scales_gpu
            y_fp = self.client.ctx.decrypt_rescale_modswitched_1limb(
                self.client.sk, down_buf, xs_np, ws_np, n_tokens, out_features, hm
            )
            self.client.stats["client_dec_ms"] += (time.perf_counter() - t_dec) * 1000.0
            return torch.from_numpy(y_fp).to(device=out_device, dtype=torch.float32)

        if mode == "cheetah":
            c0_out, c1_out = deserialize_full_arrays(down_buf, p)
            y0_g = torch.from_numpy(np.ascontiguousarray(c0_out).view(np.int32)).to(self.client.device)
            y1_g = torch.from_numpy(np.ascontiguousarray(c1_out).view(np.int32)).to(self.client.device)
            y_gpu = self.client._cheetah_crypto.decrypt_rescale_gpu(
                y0_g, y1_g, x_scales, w_scales_gpu, n_tokens, out_features, h_w, w_w
            )
            self.client.stats["client_dec_ms"] += (time.perf_counter() - t_dec) * 1000.0
            return y_gpu

        if mode == "gpu":
            c0_out, c1_out = deserialize_full_arrays(down_buf, p)
            y_gpu = self.client._gpu_crypto.decrypt_and_rescale(
                c0_out, c1_out, n_tokens, out_features, x_scales, w_scales_gpu, half_mode=hm
            )
            self.client.stats["client_dec_ms"] += (time.perf_counter() - t_dec) * 1000.0
            return y_gpu

        c0_out, c1_out = deserialize_full_arrays(down_buf, p)
        dec_slots = self.client.ctx.decrypt_batch_arrays(self.client.sk, c0_out, c1_out)
        dec_2d = dec_slots.reshape(n_tokens, n_out_ct * p.N)
        if hm == 2:
            dec_out = dec_2d[:, :out_features] + dec_2d[:, p.half_N : p.half_N + out_features]
        else:
            dec_out = dec_2d[:, :out_features]
        y_fp = dec_out.astype(np.float32) * (x_scales[:, None] * w_scales_gpu.cpu().numpy()[None, :])
        self.client.stats["client_dec_ms"] += (time.perf_counter() - t_dec) * 1000.0
        return torch.from_numpy(y_fp).to(device=out_device, dtype=torch.float32)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        orig_device = hidden_states.device
        n_tokens, H = hidden_states.shape
        d = self.intermediate_dim

        pool = self._select_pool(top_k_index)
        if pool is None:
            P = self.num_experts
            gu_sc_flat = self.gu_scales.reshape(P * 2 * d)
            eid_to_pos = None
        else:
            P = len(pool)
            pool_idx = torch.tensor(pool, dtype=torch.long, device=self.gu_scales.device)
            gu_sc_flat = self.gu_scales.index_select(0, pool_idx).reshape(P * 2 * d)
            eid_to_pos = {eid: pos for pos, eid in enumerate(pool)}

        # 1. Encrypted Gate+Up across pool (1 input CT -> P*2*d outputs!)
        z_all = self._run_moe_rpc(
            is_down=False, x_2d=hidden_states, out_features=P * 2 * d,
            w_scales_gpu=gu_sc_flat, expert_pool=pool,
        ).view(n_tokens, P, 2 * d)

        # 2. Exact client-side nonlinearity + fold routing weight & down_exp_scale[e] into active slots!
        # Fully vectorized on GPU (ZERO .cpu() syncs, ZERO Python loops per layer!).
        dev = z_all.device
        tk_idx = top_k_index.to(device=dev, dtype=torch.long)
        valid_mask = (tk_idx >= 0) & (tk_idx < self.num_experts)
        tk_eid = tk_idx.clamp(0, self.num_experts - 1)
        tk_w = top_k_weights.to(device=dev, dtype=torch.float32) * valid_mask.to(torch.float32)

        if eid_to_pos is None:
            pos_idx = tk_eid
        else:
            lut = torch.zeros(self.num_experts, dtype=torch.long, device=dev)
            lut[pool_idx] = torch.arange(P, dtype=torch.long, device=dev)
            pos_idx = lut[tk_eid]

        # Fused 1-launch CUDA MoE SwiGLU + routing-weight scatter (eliminates 15 PyTorch ops per layer!)
        if self.gate_act_fn is None and self.client._cheetah_crypto is not None:
            down_in = self.client._cheetah_crypto.ext.moe_client_swiglu_scatter(
                z_all, pos_idx, tk_eid, tk_w, self.dn_exp_scales, P, d
            )
        else:
            k_act = tk_idx.shape[1]
            gathered = z_all.gather(1, pos_idx.unsqueeze(-1).expand(-1, -1, 2 * d))
            if self.gate_act_fn is not None:
                act = self.gate_act_fn(gathered.reshape(-1, 2 * d)).reshape(n_tokens, k_act, d).float()
            else:
                gate, up = gathered.chunk(2, dim=-1)
                act = F.silu(gate) * up

            weighted = act * (tk_w * self.dn_exp_scales[tk_eid]).unsqueeze(-1)
            h_pool = torch.zeros((n_tokens, P, d), dtype=torch.float32, device=dev)
            h_pool.scatter_add_(1, pos_idx.unsqueeze(-1).expand(-1, -1, d), weighted)
            down_in = h_pool.view(n_tokens, P * d)

        # 3. Encrypted Down+Sum across pool -> ONE output vector per token (H,)!
        y_out = self._run_moe_rpc(
            is_down=True, x_2d=down_in, out_features=H,
            w_scales_gpu=self.dn_row_scales, expert_pool=pool,
        )
        return y_out.to(device=orig_device, dtype=orig_dtype)


class PhantxmSharedAndRoutedMoeWrapper(nn.Module):
    """Pipelined 1-RTT wrapper fusing `shared_expert` + `experts` RPCs on Qwen3.6 & Flint!

    Cuts MoE block network round-trips in half (4 RTTs -> 2 RTTs per layer: -80 RTTs on Qwen3.6-35B,
    -98 RTTs on Flint 37B) with ZERO weight/bundle changes and 100% identical outputs!
    """

    def __init__(self, orig_block: nn.Module) -> None:
        super().__init__()
        self.gate = orig_block.gate
        self.experts: PhantxmExpertsProxy = orig_block.experts
        self.shared_expert = orig_block.shared_expert
        self.shared_expert_gate = getattr(orig_block, "shared_expert_gate", None)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        orig_dtype = hidden_states.dtype
        orig_device = hidden_states.device
        H = int(orig_shape[-1])
        x_2d = hidden_states.reshape(-1, H)
        n_tokens = int(x_2d.shape[0])
        client = self.experts.client

        # On colocated DirectGPU transport, zero-copy tensor calls have 0 network RTT
        if getattr(client.transport, "supports_direct_gpu", False) or not hasattr(client.transport, "batch_rpc"):
            sh_out = self.shared_expert(x_2d)
            _, routing_weights, selected_experts = self.gate(x_2d)
            ex_out = self.experts(x_2d, selected_experts, routing_weights)
            if self.shared_expert_gate is not None:
                sh_out = F.sigmoid(self.shared_expert_gate(x_2d)) * sh_out
            return (ex_out + sh_out).reshape(*orig_shape)

        # Stage 1: Batch [shared_expert.gate_up, experts.gate_up] in ONE single network RTT!
        sh_gu_coord = self.shared_expert.gate_proj.coordinator
        sh_dn_coord = self.shared_expert.down_proj.coordinator
        _, routing_weights, selected_experts = self.gate(x_2d)
        pool = self.experts._select_pool(selected_experts)
        d = self.experts.intermediate_dim
        if pool is None:
            P = self.experts.num_experts
            gu_sc_flat = self.experts.gu_scales.reshape(P * 2 * d)
            eid_to_pos = None
        else:
            P = len(pool)
            pool_idx = torch.tensor(pool, dtype=torch.long, device=self.experts.gu_scales.device)
            gu_sc_flat = self.experts.gu_scales.index_select(0, pool_idx).reshape(P * 2 * d)
            eid_to_pos = {eid: pos for pos, eid in enumerate(pool)}

        up_sh1, dctx_sh1 = sh_gu_coord.encode_wire(x_2d)
        up_ex1, dctx_ex1 = self.experts.encode_moe_wire(False, x_2d, P * 2 * d, gu_sc_flat)
        (dn_sh1, ms_sh1), (dn_ex1, ms_ex1) = client.transport.batch_rpc([
            {"kind": "linear", "session_id": client.session_id, "op_id": sh_gu_coord.op.op_id, "n_tokens": n_tokens, "buf": up_sh1},
            {"kind": "moe", "session_id": client.session_id, "moe_id": self.experts.moe.moe_id, "is_down": False, "n_tokens": n_tokens, "expert_pool": pool, "buf": up_ex1},
        ])
        client.stats["server_ms"] += (ms_sh1 + ms_ex1)

        sh_gu = sh_gu_coord.decode_wire(dn_sh1, dctx_sh1, orig_device, orig_dtype)
        sh_gate, sh_up = torch.split(sh_gu, sh_gu_coord.op.split_sizes, dim=-1)
        sh_act = self.shared_expert.act_fn(sh_gate) * sh_up

        z_all = self.experts.decode_moe_wire(dn_ex1, dctx_ex1, orig_device).view(n_tokens, P, 2 * d)
        dev = z_all.device
        tk_idx = selected_experts.to(device=dev, dtype=torch.long)
        valid_mask = (tk_idx >= 0) & (tk_idx < self.experts.num_experts)
        tk_eid = tk_idx.clamp(0, self.experts.num_experts - 1)
        tk_w = routing_weights.to(device=dev, dtype=torch.float32) * valid_mask.to(torch.float32)
        if eid_to_pos is None:
            pos_idx = tk_eid
        else:
            lut = torch.zeros(self.experts.num_experts, dtype=torch.long, device=dev)
            lut[pool_idx] = torch.arange(P, dtype=torch.long, device=dev)
            pos_idx = lut[tk_eid]

        if self.experts.gate_act_fn is None and client._cheetah_crypto is not None:
            down_in = client._cheetah_crypto.ext.moe_client_swiglu_scatter(
                z_all, pos_idx, tk_eid, tk_w, self.experts.dn_exp_scales, P, d
            )
        else:
            k_act = tk_idx.shape[1]
            gathered = z_all.gather(1, pos_idx.unsqueeze(-1).expand(-1, -1, 2 * d))
            if self.experts.gate_act_fn is not None:
                act = self.experts.gate_act_fn(gathered.reshape(-1, 2 * d)).reshape(n_tokens, k_act, d).float()
            else:
                gate_e, up_e = gathered.chunk(2, dim=-1)
                act = F.silu(gate_e) * up_e
            weighted = act * (tk_w * self.experts.dn_exp_scales[tk_eid]).unsqueeze(-1)
            h_pool = torch.zeros((n_tokens, P, d), dtype=torch.float32, device=dev)
            h_pool.scatter_add_(1, pos_idx.unsqueeze(-1).expand(-1, -1, d), weighted)
            down_in = h_pool.view(n_tokens, P * d)

        # Stage 2: Batch [shared_expert.down_proj, experts.down_proj] in ONE single network RTT!
        up_sh2, dctx_sh2 = sh_dn_coord.encode_wire(sh_act)
        up_ex2, dctx_ex2 = self.experts.encode_moe_wire(True, down_in, H, self.experts.dn_row_scales)
        (dn_sh2, ms_sh2), (dn_ex2, ms_ex2) = client.transport.batch_rpc([
            {"kind": "linear", "session_id": client.session_id, "op_id": sh_dn_coord.op.op_id, "n_tokens": n_tokens, "buf": up_sh2},
            {"kind": "moe", "session_id": client.session_id, "moe_id": self.experts.moe.moe_id, "is_down": True, "n_tokens": n_tokens, "expert_pool": pool, "buf": up_ex2},
        ])
        client.stats["server_ms"] += (ms_sh2 + ms_ex2)

        sh_out = sh_dn_coord.decode_wire(dn_sh2, dctx_sh2, orig_device, orig_dtype)
        ex_out = self.experts.decode_moe_wire(dn_ex2, dctx_ex2, orig_device).to(dtype=orig_dtype)
        if self.shared_expert_gate is not None:
            sh_out = F.sigmoid(self.shared_expert_gate(x_2d)) * sh_out
        return (ex_out + sh_out).reshape(*orig_shape)


def _set_submodule(root: nn.Module, path: str, module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], module)


def _get_submodule(root: nn.Module, path: str) -> nn.Module:
    cur = root
    for p in path.split("."):
        cur = getattr(cur, p)
    return cur


class PhantxmClient:
    """End-to-end encrypted inference client (Dense + MoE, 3-Limb & 2-Limb, Half-Ring, GPUDirect)."""

    def __init__(
        self,
        bundle_dir: str | Path,
        transport: PhantxmTransport,
        act_bits: Optional[int] = None,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        local_lm_head: bool = False,
        preset: str = "3limb",
        weight_bits: Optional[int] = None,
        use_half_ring: bool = True,
        moe_mode: str = "oblivious",
        decoy_pool: int = 32,
        scheme: str = "bsgs",
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.transport = transport
        self.preset = preset
        self.scheme = scheme
        self.params = PRESET_PARAMS[preset]
        self.weight_bits_arg = 8 if (scheme == "cheetah" and (weight_bits is None or weight_bits <= 0)) else weight_bits
        self.weight_bits = (
            int(self.weight_bits_arg) if (self.weight_bits_arg is not None and self.weight_bits_arg > 0) else (0 if preset == "2limb" else 8)
        )
        self.act_bits = act_bits if act_bits is not None else (8 if preset == "2limb" else 10)
        self._w_scale_mult = weight_scale_multiplier(self.weight_bits if self.weight_bits > 0 else 6)
        self.use_half_ring = use_half_ring
        self.moe_mode = moe_mode
        self.decoy_pool = decoy_pool
        self.device = device
        self.dtype = dtype
        self.local_lm_head = local_lm_head

        self.manifest = json.loads((self.bundle_dir / "manifest.json").read_text())
        self.plan = ModelSplitPlan.from_dict(self.manifest["plan"])
        self.ctx = BGVContext(self.params)
        self.stats = {
            "keygen_ms": 0.0,
            "client_enc_ms": 0.0,
            "client_dec_ms": 0.0,
            "server_ms": 0.0,
        }

        # 1. Generate ephemeral per-session secret key (+ Galois keys only for BSGS; Cheetah needs 0 MB!)
        t0 = time.perf_counter()
        self.sk = self.ctx.keygen()
        self.gks = None if self.scheme == "cheetah" else self.ctx.keygen_galois(self.sk)
        self.stats["keygen_ms"] = (time.perf_counter() - t0) * 1000.0
        self.session_id = self.transport.init_session(self.gks)

        self._gpu_crypto = None
        self._cheetah_crypto = None
        if str(device).startswith("cuda") and torch.cuda.is_available():
            if self.scheme == "cheetah":
                from phantxm.cuda.cheetah_engine import CheetahClientCrypto

                self._cheetah_crypto = CheetahClientCrypto(self.ctx, self.sk, device=device)
            else:
                from phantxm.cuda.client_crypto import CUDAClientCrypto

                self._gpu_crypto = CUDAClientCrypto(self.ctx, self.sk, device=device)
        self._install_fast_cuda_conv1d()

        # 2. Load client-side weights & instantiate zero-linear/zero-expert HF skeleton
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.bundle_dir))
        self.model = self._build_client_model()

    def _install_fast_cuda_conv1d(self) -> None:
        """Replace slow HF fallback causal_conv1d_update & 64-chunk DeltaNet on CPU, MPS, and CUDA."""
        ext = None
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            if self._gpu_crypto is not None and hasattr(self._gpu_crypto.ext, "causal_conv1d_update"):
                ext = self._gpu_crypto.ext
            else:
                try:
                    from phantxm.cuda.engine import get_cuda_ext
                    ext = get_cuda_ext(2)
                except Exception:
                    ext = None

        def _fast_causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
            if ext is not None and hidden_states.is_cuda and conv_state.shape[-1] <= 16:
                apply_silu = 1 if activation in ("silu", "swish") else 0
                if activation is None or apply_silu:
                    return ext.causal_conv1d_update(hidden_states, conv_state, weight, bias, apply_silu)
            _, hidden_size, seq_len = hidden_states.shape
            state_len = conv_state.shape[-1]
            hs_cat = torch.cat([conv_state, hidden_states], dim=-1)
            conv_state.copy_(hs_cat[:, :, -state_len:].to(conv_state.dtype))
            w_len = weight.shape[-1]
            if w_len <= 8 and seq_len <= 32:
                # Vectorized unfold dot-product avoids slow unvectorized BF16 depthwise F.conv1d on CPU/MPS
                win = hs_cat[:, :, -(seq_len + w_len - 1) :].float().unfold(-1, w_len, 1)
                out = (win * weight.float().view(1, hidden_size, 1, w_len)).sum(-1)
                if bias is not None:
                    out = out + bias.float().view(1, hidden_size, 1)
            else:
                out = F.conv1d(hs_cat.float(), weight.float().unsqueeze(1), bias.float() if bias is not None else None, padding=0, groups=hidden_size)[:, :, -seq_len:]
            if activation in ("silu", "swish"):
                out = F.silu(out)
            return out.to(hidden_states.dtype)

        def _fast_causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
            _, hidden_size, seq_len = hidden_states.shape
            w_len = weight.shape[-1]
            if not hidden_states.is_cuda and w_len <= 8:
                # Vectorized unfold dot-product is >1000x faster than depthwise F.conv1d(groups=C) on CPU/MPS!
                padded = F.pad(hidden_states.float(), (w_len - 1, 0))
                win = padded.unfold(-1, w_len, 1)
                out = (win * weight.float().view(1, hidden_size, 1, w_len)).sum(-1)
                if bias is not None:
                    out = out + bias.float().view(1, hidden_size, 1)
            else:
                out = F.conv1d(
                    hidden_states.float(),
                    weight=weight.float().unsqueeze(1),
                    bias=bias.float() if bias is not None else None,
                    padding=w_len - 1,
                    groups=hidden_size,
                )[:, :, :seq_len]
            if activation in ("silu", "swish"):
                out = F.silu(out)
            return out.to(hidden_states.dtype)

        try:
            import phantxm_native as _pn
            _rust_gdr = getattr(_pn, "gated_delta_rule_cpu", None)
        except Exception:
            _rust_gdr = None

        for mod_name in (
            "transformers.models.qwen3_5.modeling_qwen3_5",
            "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
            "transformers.models.lfm2_moe.modeling_lfm2_moe",
            "transformers.models.lfm2.modeling_lfm2",
        ):
            try:
                import importlib

                mod = importlib.import_module(mod_name)
                if hasattr(mod, "causal_conv1d_update"):
                    setattr(mod, "causal_conv1d_update", _fast_causal_conv1d_update)
                if hasattr(mod, "causal_conv1d_fn"):
                    setattr(mod, "causal_conv1d_fn", _fast_causal_conv1d_fn)
                if hasattr(mod, "torch_recurrent_gated_delta_rule"):
                    orig_rec = getattr(mod, "torch_recurrent_gated_delta_rule")
                    raw_rec = getattr(orig_rec, "__wrapped__", orig_rec)
                    if orig_rec is not None and not getattr(orig_rec, "_phantxm_cuda_rec", False):
                        def _make_fast_rec(or_fn, rw_fn):
                            def _fast_rec(query, key, value, g=None, beta=None, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kw):
                                if ext is not None and hasattr(ext, "gated_delta_rule_recurrent") and query.is_cuda and query.shape[1] <= 32 and query.shape[-1] <= 128 and value.shape[-1] <= 128:
                                    B, L, H_k, d_k = query.shape
                                    H_v, d_v = value.shape[2], value.shape[3]
                                    if initial_state is None:
                                        st = torch.zeros((B, H_v, d_k, d_v), dtype=torch.float32, device=query.device)
                                    else:
                                        st = initial_state.float().contiguous().clone()
                                    out = ext.gated_delta_rule_recurrent(
                                        query, key, value, g, beta, st, 1 if use_qk_l2norm_in_kernel else 0
                                    )
                                    return out, (st if output_final_state else None)
                                if _rust_gdr is not None and query.device.type == "cpu":
                                    orig_dt = query.dtype
                                    B, L, H_k, d_k = query.shape
                                    H_v, d_v = value.shape[2], value.shape[3]
                                    qf = query.float().contiguous().view(-1).numpy()
                                    kf = key.float().contiguous().view(-1).numpy()
                                    vf = value.float().contiguous().view(-1).numpy()
                                    gf = g.float().contiguous().view(-1).numpy()
                                    bf = beta.float().contiguous().view(-1).numpy()
                                    if initial_state is None:
                                        st = torch.zeros((B, H_v, d_k, d_v), dtype=torch.float32)
                                    else:
                                        st = initial_state.float().contiguous().clone()
                                    out_np = _rust_gdr(
                                        qf, kf, vf, gf, bf, st.view(-1).numpy(),
                                        B, L, H_k, d_k, H_v, d_v, bool(use_qk_l2norm_in_kernel),
                                    )
                                    out_t = torch.from_numpy(out_np).view(B, H_v, L, d_v)
                                    if L > 1:
                                        out_t = out_t.transpose(1, 2).contiguous()
                                    else:
                                        out_t = out_t.view(B, 1, H_v, d_v)
                                    return out_t.to(orig_dt), (st if output_final_state else None)
                                fn_use = rw_fn if not query.is_cuda else or_fn
                                return fn_use(query, key, value, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
                            _fast_rec._phantxm_cuda_rec = True
                            return _fast_rec
                        fast_rec_fn = _make_fast_rec(orig_rec, raw_rec)
                        setattr(mod, "torch_recurrent_gated_delta_rule", fast_rec_fn)
                        if hasattr(mod, "torch_chunk_gated_delta_rule"):
                            orig_chunk = getattr(mod, "torch_chunk_gated_delta_rule")
                            if orig_chunk is not None and not getattr(orig_chunk, "_phantxm_wrapped", False):
                                def _make_fast_chunk(oc, fr):
                                    def _fast_chunk(q, k, v, g=None, beta=None, **kw):
                                        if q.shape[1] <= 64 or q.device.type == "cpu":
                                            return fr(q, k, v, g=g, beta=beta, **kw)
                                        return oc(q, k, v, g=g, beta=beta, **kw)
                                    _fast_chunk._phantxm_wrapped = True
                                    return _fast_chunk
                                setattr(mod, "torch_chunk_gated_delta_rule", _make_fast_chunk(orig_chunk, fast_rec_fn))
            except Exception:
                pass

    def _build_client_model(self) -> nn.Module:
        raw_cfg = json.loads((self.bundle_dir / "config.json").read_text())
        client_sd = load_file(str(self.bundle_dir / "client_weights.safetensors"))
        mtype = raw_cfg.get("model_type", "")
        key_prefix_strip = self.plan.prefix + "."

        # Instantiate text-only CausalLM skeleton on meta device (ZERO linear/expert weight RAM!)
        if mtype == "qwen3_5" and "text_config" in raw_cfg:
            from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

            text_cfg = Qwen3_5TextConfig(**raw_cfg["text_config"])
            text_cfg._attn_implementation = "sdpa"
            with torch.device("meta"):
                model = Qwen3_5ForCausalLM(text_cfg)
        elif mtype == "qwen3_5_moe" and "text_config" in raw_cfg:
            from transformers.models.qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

            text_cfg = Qwen3_5MoeTextConfig(**raw_cfg["text_config"])
            text_cfg._attn_implementation = "sdpa"
            with torch.device("meta"):
                model = Qwen3_5MoeForCausalLM(text_cfg)
        elif mtype == "muse_glimmer" and "text_config" in raw_cfg:
            from transformers.models.muse_glimmer import MuseGlimmerTextConfig

            text_cfg = MuseGlimmerTextConfig(**raw_cfg["text_config"])
            text_cfg._attn_implementation = "sdpa"
            with torch.device("meta"):
                model = _MuseGlimmerTextCausalLM(text_cfg)
        elif mtype == "inkling2_loop" and "text_config" in raw_cfg:
            from transformers.models.inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

            text_cfg = Inkling2LoopTextConfig(**raw_cfg["text_config"])
            text_cfg._attn_implementation = "eager"
            with torch.device("meta"):
                model = Inkling2LoopForCausalLM(text_cfg)
        else:
            cfg = AutoConfig.from_pretrained(str(self.bundle_dir))
            if hasattr(cfg, "_attn_implementation"):
                cfg._attn_implementation = "eager"
            with torch.device("meta"):
                model = AutoModelForCausalLM.from_config(cfg)

        # Map client_weights keys to text CausalLM state_dict keys
        import re as _re

        mapped_sd: Dict[str, torch.Tensor] = {}
        ink_msg_q_parts: Dict[str, torch.Tensor] = {}
        for k, v in client_sd.items():
            if k.startswith(("op_", "moe_")):
                continue
            if mtype == "inkling2_loop":
                # Exact HF conversion_mapping['inkling2_loop_text'] rules!
                if k == "model.llm.unembed.weight" or k == "lm_head.weight":
                    unpad_v = getattr(model.config, "unpadded_vocab_size", v.shape[0])
                    mapped_sd["lm_head.weight"] = v[:unpad_v].to(device=self.device, dtype=self.dtype)
                    continue
                if "middle_cycle_cross_pass_queries" in k or "middle_cycle_cross_pass_kv_queries" in k:
                    ink_msg_q_parts[k] = v
                    continue
                mk = k
                if mk.startswith("model.llm."):
                    mk = "model." + mk[len("model.llm.") :]
                mk = _re.sub(r"controllers\.attn\.", "q_message_gate.", mk)
                mk = _re.sub(r"controllers\.k\.", "k_message_gate.", mk)
                mk = _re.sub(r"controllers\.v\.", "v_message_gate.", mk)
                mk = _re.sub(r"controllers\.mlp\.", "mlp_message_gate.", mk)
                mk = _re.sub(r"_message_gate\.down_weight", "_message_gate.down_proj.weight", mk)
                mk = _re.sub(r"_message_gate\.gain_weight", "_message_gate.message_gate_proj.weight", mk)
                mk = _re.sub(r"_message_gate\.forget_weight", "_message_gate.forget_gate_proj.weight", mk)
                mk = _re.sub(r"embed\.weight", "embed_tokens.weight", mk)
                mk = _re.sub(r"embed_norm\.", "embed_tokens.embed_norm.", mk)
                mk = _re.sub(r"mlp\.gate\.bias", "mlp.gate.e_score_correction_bias", mk)
                mk = _re.sub(r"\.attn\.", ".self_attn.", mk)
                mk = _re.sub(r"self_attn\.k_sconv\.", "self_attn.k_proj.sconv.", mk)
                mk = _re.sub(r"self_attn\.v_sconv\.", "self_attn.v_proj.sconv.", mk)
                mk = _re.sub(r"self_attn\.rel_logits_proj\.", "self_attn.relative_position_bias.", mk)
                mk = _re.sub(r"self_attn\.q_l2_clip\.", "self_attn.q_proj.norm.", mk)
                mk = _re.sub(r"self_attn\.rel_l2_clip\.", "self_attn.relative_position_bias.norm.", mk)
                mk = _re.sub(r"attn_sconv\.", "post_attention_convolution.", mk)
                mk = _re.sub(r"mlp_sconv\.", "post_mlp_convolution.", mk)
                mk = _re.sub(r"(convolution|sconv)\.weight(?!_)", r"\1.conv1d.weight", mk)
                mk = _re.sub(r"(convolution|sconv)\.static_w", r"\1.static_weight", mk)
                mk = _re.sub(r"(convolution|sconv)\.weight_proj", r"\1.weight_proj.weight", mk)
                mk = _re.sub(r"mlp_norm", "post_attention_layernorm", mk)
                mk = _re.sub(r"attn_norm", "input_layernorm", mk)
                mk = _re.sub(r"(q|k|v)_input_norm", r"\1_input_layernorm", mk)
                m_aq = _re.search(r"attn_res\.attn_queries\.(\d+)", mk)
                if m_aq:
                    mk = _re.sub(
                        r"attn_res\.attn_queries\.\d+",
                        f"layers.{int(m_aq.group(1)) + 1}.attention_input.query",
                        mk,
                    )
                mk = _re.sub(r"attn_res\.mlp_queries\.(\d+)", r"layers.\1.mlp_input.query", mk)
                mk = _re.sub(r"attn_res\.output_query", "final_input.query", mk)
                mapped_sd[mk] = v.to(device=self.device, dtype=self.dtype)
                continue

            if k.startswith(key_prefix_strip):
                mapped_k = "model." + k[len(key_prefix_strip) :]
            else:
                mapped_k = k
            if mtype == "flint":
                mapped_k = mapped_k.replace("self_attn.softmax_offset", "self_attn.sinks")
            mapped_sd[mapped_k] = v.to(device=self.device, dtype=self.dtype)

        if mtype == "inkling2_loop" and ink_msg_q_parts:
            from transformers.core_model_loading import Inkling2LoopMergeMessageQueries

            q_k = next((k for k in ink_msg_q_parts if k.endswith("middle_cycle_cross_pass_queries")), None)
            kv_k = next((k for k in ink_msg_q_parts if k.endswith("middle_cycle_cross_pass_kv_queries")), None)
            if q_k and kv_k:
                merged = Inkling2LoopMergeMessageQueries().convert(
                    {"middle_cycle_cross_pass_queries": ink_msg_q_parts[q_k], "middle_cycle_cross_pass_kv_queries": ink_msg_q_parts[kv_k]},
                    ["middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"],
                    ["message_input.query"],
                )["message_input.query"]
                mapped_sd["model.message_input.query"] = merged.to(device=self.device, dtype=self.dtype)

        # Replace every server linear projection with PhantxmLinearProxy BEFORE materializing
        for op in self.plan.server_ops:
            if op.name == "lm_head" and self.local_lm_head:
                continue
            w_scales = client_sd[f"op_{op.op_id}.w_scales"]
            coord = _FusedGroupCoordinator(op, w_scales, self)
            for src_key, sub_name in zip(op.source_weights, op.sub_names):
                mod_key = src_key.removesuffix(".weight")
                if op.name == "lm_head":
                    mod_path = "lm_head"
                elif mod_key.startswith(key_prefix_strip):
                    mod_path = "model." + mod_key[len(key_prefix_strip) :]
                else:
                    mod_path = mod_key
                if mtype == "inkling2_loop":
                    mod_path = (
                        mod_path.replace(".attn.", ".self_attn.")
                        .replace("self_attn.wq_du", "self_attn.q_proj.linear")
                        .replace("self_attn.wk_dv", "self_attn.k_proj.linear")
                        .replace("self_attn.wv_dv", "self_attn.v_proj.linear")
                        .replace("self_attn.wr_du", "self_attn.relative_position_bias.linear")
                        .replace("self_attn.wo_ud", "self_attn.o_proj.linear")
                        .replace("self_attn.gate_attn", "self_attn.o_proj.gate_proj")
                        .replace("self_attn.attn_sink_proj", "self_attn.sink_proj")
                    )
                _set_submodule(model, mod_path, PhantxmLinearProxy(coord, sub_name))

        # Replace every MoE Experts block with PhantxmExpertsProxy BEFORE materializing!
        for moe in self.plan.moe_ops:
            orig_mod = _get_submodule(model, moe.module_path)
            if type(orig_mod).__name__ == "Inkling2LoopExperts" and hasattr(orig_mod, "act_fn"):
                act_mod = orig_mod.act_fn
                def _make_fn(am):
                    return lambda gu: am(*gu.chunk(2, dim=-1))
                gate_act_fn = _make_fn(act_mod)
            else:
                gate_act_fn = None

            proxy = PhantxmExpertsProxy(
                moe=moe,
                gu_scales=client_sd[f"moe_{moe.moe_id}.gate_up_scales"],
                dn_exp_scales=client_sd[f"moe_{moe.moe_id}.down_exp_scales"],
                dn_row_scales=client_sd[f"moe_{moe.moe_id}.down_row_scales"],
                client=self,
                gate_act_fn=gate_act_fn,
            )
            _set_submodule(model, moe.module_path, proxy)
            # Fuse sibling `shared_expert` + `experts` into 2 batched RTTs/layer instead of 4 (Qwen3.6, Flint)
            parent_path = moe.module_path.rsplit(".", 1)[0]
            parent_mod = _get_submodule(model, parent_path)
            if (
                hasattr(parent_mod, "shared_expert")
                and hasattr(parent_mod, "gate")
                and hasattr(parent_mod.shared_expert, "gate_proj")
                and isinstance(parent_mod.shared_expert.gate_proj, PhantxmLinearProxy)
                and hasattr(parent_mod.shared_expert, "down_proj")
                and isinstance(parent_mod.shared_expert.down_proj, PhantxmLinearProxy)
            ):
                _set_submodule(model, parent_path, PhantxmSharedAndRoutedMoeWrapper(parent_mod))

        # Handle local/tied lm_head whenever lm_head remains a local nn.Linear (never leave uninitialized!)
        lm_is_linear = hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear)
        if lm_is_linear and "lm_head.weight" not in mapped_sd:
            is_tied = getattr(model.config, "tie_word_embeddings", True)
            if is_tied and "model.embed_tokens.weight" in mapped_sd:
                mapped_sd["lm_head.weight"] = mapped_sd["model.embed_tokens.weight"]
            else:
                lm_op = next((o for o in self.plan.server_ops if o.name == "lm_head"), None)
                if lm_op is not None:
                    from safetensors import safe_open
                    with safe_open(str(self.bundle_dir / "server_weights.safetensors"), framework="pt", device="cpu") as sf:
                        w_i8 = sf.get_tensor(f"op_{lm_op.op_id}.w_int8").float()
                    w_sc = client_sd[f"op_{lm_op.op_id}.w_scales"].float()
                    mapped_sd["lm_head.weight"] = (w_i8 * w_sc[:, None]).to(device=self.device, dtype=self.dtype)

        # Materialize remaining non-linear parameters & buffers in target dtype
        model = model.to(dtype=self.dtype)
        model.to_empty(device=self.device)
        # Re-instantiate ALL rotary embedding modules (rotary_emb, pos_emb on LFM2, per-layer RoPE)
        # so non-persistent `inv_freq` buffers are exact rather than uninitialized meta memory!
        for mod_path, submod in list(model.named_modules()):
            if mod_path and hasattr(submod, "inv_freq") and isinstance(getattr(submod, "inv_freq"), torch.Tensor):
                rot_cls = type(submod)
                try:
                    new_rot = rot_cls(model.config).to(self.device)
                except TypeError:
                    new_rot = rot_cls(config=model.config).to(self.device)
                _set_submodule(model, mod_path, new_rot)

        missing, _ = model.load_state_dict(mapped_sd, strict=False)
        bad_missing = [
            k for k in missing
            if "inv_freq" not in k and (lm_is_linear or "lm_head" not in k)
        ]
        if bad_missing:
            raise RuntimeError(f"Missing client weights: {bad_missing[:10]}")

        if (
            lm_is_linear
            and getattr(model.config, "tie_word_embeddings", True)
            and hasattr(model, "model")
            and hasattr(model.model, "embed_tokens")
        ):
            model.lm_head.weight = model.model.embed_tokens.weight

        model.eval()
        return model

    @torch.inference_mode()
    def build_prefix_cache(self, prefix_prompt: str) -> Tuple[object, int]:
        """Prefill a reusable client-side KV/DeltaNet/ShortConv prefix cache (zero server state!)."""
        input_ids = self.tokenizer(prefix_prompt, return_tensors="pt")["input_ids"].to(self.device)
        try:
            out = self.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        except TypeError:
            out = self.model(input_ids=input_ids, use_cache=True)
        return out.past_key_values, int(input_ids.shape[1])

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        prefix_cache: Optional[Tuple[object, int]] = None,
    ) -> Tuple[str, dict]:
        """Run end-to-end encrypted autoregressive generation (supports client-side prefix caching)."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]
        cached_len = 0
        init_cache = None
        if prefix_cache is not None:
            import copy

            init_cache = copy.deepcopy(prefix_cache[0])
            cached_len = int(prefix_cache[1])
            if input_ids.shape[1] > cached_len:
                input_ids = input_ids[:, cached_len:]
            else:
                input_ids = input_ids[:, -1:]

        t_start = time.perf_counter()
        if init_cache is not None:
            try:
                out = self.model(input_ids=input_ids, cache=init_cache, use_cache=True, logits_to_keep=1)
            except TypeError:
                out = self.model(input_ids=input_ids, past_key_values=init_cache, use_cache=True)
        else:
            try:
                out = self.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
            except TypeError:
                out = self.model(input_ids=input_ids, use_cache=True)
        cache = out.past_key_values
        next_logits = out.logits[:, -1, :]
        ttft_s = time.perf_counter() - t_start

        generated: List[int] = []
        t_dec_start = time.perf_counter()
        for _ in range(max_new_tokens):
            if temperature <= 0.0:
                next_tok = int(torch.argmax(next_logits, dim=-1).item())
            else:
                probs = torch.softmax(next_logits / temperature, dim=-1)
                next_tok = int(torch.multinomial(probs, num_samples=1).item())

            generated.append(next_tok)
            if next_tok == self.tokenizer.eos_token_id:
                break

            step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
            try:
                out = self.model(input_ids=step_ids, cache=cache, use_cache=True, logits_to_keep=1)
            except TypeError:
                out = self.model(input_ids=step_ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            next_logits = out.logits[:, -1, :]

        decode_s = time.perf_counter() - t_dec_start
        tok_per_s = len(generated) / decode_s if decode_s > 0 else 0.0
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        metrics = {
            "prompt_tokens": int(input_ids.shape[1]),
            "generated_tokens": len(generated),
            "ttft_s": ttft_s,
            "decode_s": decode_s,
            "tok_per_s": tok_per_s,
            **self.stats,
        }
        return text, metrics
