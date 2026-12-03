"""Phantxm encrypted linear + MoE server (model-agnostic; holds ONLY quantized linear/expert weights)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from safetensors import safe_open

from phantxm.compiler.splitter import LinearOpSpec, MoEOpSpec, ModelSplitPlan
from phantxm.crypto.bgv import BGVContext, Ciphertext, GaloisKeySet
from phantxm.crypto.bsgs import BSGSPackedMatrix, bsgs_matmul, get_half_mode, pack_linear_matrix
from phantxm.crypto.params import DEFAULT_PARAMS, PRESET_PARAMS, select_op_weight_bits
from phantxm.crypto.wire import (
    deserialize_galois_keys,
    deserialize_seeded_arrays,
    serialize_full_arrays,
    serialize_modswitched_1limb,
)
from .transport import (
    OP_BATCH_RESP,
    OP_BATCH_RPC,
    OP_CHUNK_ACK,
    OP_INIT_CHUNK,
    OP_INIT_RESP,
    OP_INIT_SESSION,
    OP_LINEAR_RESP,
    OP_LINEAR_RPC,
    OP_MOE_RESP,
    OP_MOE_RPC,
    unpack_moe_rpc_body,
)


def _requantize_int8_to_nbits(w_int8: np.ndarray, weight_bits: int) -> np.ndarray:
    """Rescale stored INT8 weights [-127, 127] -> symmetric W_bits via a 256-byte LUT (30x faster!)."""
    if weight_bits >= 8:
        return w_int8
    wmax = float((1 << (weight_bits - 1)) - 1)
    ratio = 127.0 / wmax
    # Map uint8 bit pattern (0..255 -> signed int8 -128..127) directly via 1-byte lookup!
    vals = np.arange(256, dtype=np.uint8).view(np.int8).astype(np.float32)
    lut = np.clip(np.rint(vals / ratio), -wmax, wmax).astype(np.int8)
    return lut[w_int8.view(np.uint8)]


class PhantxmServerEngine:
    """Blind GPU/CPU encrypted linear + MoE server.

    Holds ONLY the model's public quantized linear & expert weights. Never sees plaintext prompts,
    intermediate activations, KV/DeltaNet caches, or output tokens.
    """

    def __init__(
        self,
        bundle_dir: str | Path,
        backend: str = "auto",
        op_ids: List[int] | None = None,
        pre_ntt_budget_gb: float | None = None,
        preset: str = "3limb",
        weight_bits: Optional[int] = None,
        use_half_ring: bool = True,
        num_gpus: Optional[int] = None,
        cache_lm_head: Optional[bool] = None,
        parallel_mode: str = "tp",
        scheme: str = "bsgs",
        downlink_modswitch: bool = False,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.manifest = json.loads((self.bundle_dir / "manifest.json").read_text())
        self.plan = ModelSplitPlan.from_dict(self.manifest["plan"])
        self.preset = preset
        self.scheme = scheme
        self.params = PRESET_PARAMS[preset]
        self.downlink_modswitch = bool(downlink_modswitch and self.params.num_q == 2 and scheme == "bsgs")
        self.weight_bits_arg = 8 if (scheme == "cheetah" and (weight_bits is None or weight_bits <= 0)) else weight_bits
        self.weight_bits = (
            int(self.weight_bits_arg) if (self.weight_bits_arg is not None and self.weight_bits_arg > 0) else (0 if preset == "2limb" else 8)
        )
        self.use_half_ring = use_half_ring
        self.ctx = BGVContext(self.params)
        self.ops: Dict[int, LinearOpSpec] = {op.op_id: op for op in self.plan.server_ops}
        self.moe_ops: Dict[int, MoEOpSpec] = {m.moe_id: m for m in self.plan.moe_ops}

        self.sessions: Dict[int, GaloisKeySet] = {}
        self._next_sid = 1

        if backend == "auto":
            try:
                import torch

                backend = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                backend = "cpu"
        self.backend = backend

        self.weights_int8: Dict[int, np.ndarray] = {}
        self.moe_weights_int8: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self.packed_cpu: Dict[int, BSGSPackedMatrix] = {}
        self._cuda_engine = None

        target_ids = set(op_ids) if op_ids is not None else set(self.ops.keys())
        weights_path = self.bundle_dir / "server_weights.safetensors"
        with safe_open(str(weights_path), framework="numpy") as f:
            for oid in sorted(target_ids):
                op = self.ops[oid]
                wb = select_op_weight_bits(op.in_features, self.preset, self.weight_bits_arg)
                w = f.get_tensor(f"op_{oid}.weight_int8")
                self.weights_int8[oid] = _requantize_int8_to_nbits(w, wb)
            for mid in sorted(self.moe_ops.keys()):
                moe = self.moe_ops[mid]
                wb_gu = select_op_weight_bits(moe.hidden_size, self.preset, self.weight_bits_arg)
                wb_dn = select_op_weight_bits(
                    max(1, moe.top_k) * moe.moe_intermediate_size, self.preset, self.weight_bits_arg
                )
                gu = _requantize_int8_to_nbits(f.get_tensor(f"moe_{mid}.gate_up_int8"), wb_gu)
                dn = _requantize_int8_to_nbits(f.get_tensor(f"moe_{mid}.down_int8"), wb_dn)
                self.moe_weights_int8[mid] = (gu, dn)

        if self.backend == "cuda":
            import torch

            n_dev = torch.cuda.device_count()
            eff_gpus = min(n_dev, num_gpus) if num_gpus is not None else n_dev
            if self.scheme == "cheetah":
                from phantxm.cuda.cheetah_engine import MultiGPUCheetahEngine

                self._cuda_engine = MultiGPUCheetahEngine(
                    self.ops,
                    self.weights_int8,
                    self.ctx,
                    pre_ntt_budget_gb=pre_ntt_budget_gb,
                    num_gpus=eff_gpus,
                    cache_lm_head=cache_lm_head,
                    moe_weights=self.moe_weights_int8 if self.moe_weights_int8 else None,
                )
            elif eff_gpus > 1:
                from phantxm.cuda.multi_gpu import DataParallelBSGSEngine, MultiGPUBSGSEngine

                eng_cls = DataParallelBSGSEngine if parallel_mode == "dp" else MultiGPUBSGSEngine
                self._cuda_engine = eng_cls(
                    self.ops,
                    self.weights_int8,
                    self.ctx,
                    pre_ntt_budget_gb=pre_ntt_budget_gb,
                    num_gpus=eff_gpus,
                    use_half_ring=use_half_ring,
                    cache_lm_head=cache_lm_head,
                    moe_weights=self.moe_weights_int8 if self.moe_weights_int8 else None,
                )
            else:
                from phantxm.cuda.engine import CUDABSGSEngine

                self._cuda_engine = CUDABSGSEngine(
                    self.ops,
                    self.weights_int8,
                    self.ctx,
                    pre_ntt_budget_gb=pre_ntt_budget_gb,
                    use_half_ring=use_half_ring,
                    cache_lm_head=bool(cache_lm_head) if cache_lm_head is not None else False,
                    moe_weights=self.moe_weights_int8 if self.moe_weights_int8 else None,
                )

    def register_session(self, galois_keys_buf: bytes) -> int:
        if not galois_keys_buf:
            sid = self._next_sid
            self._next_sid += 1
            if self._cuda_engine is not None:
                self._cuda_engine.register_session(sid, None)
            return sid

        gks = deserialize_galois_keys(galois_keys_buf, self.ctx.params)
        items = sorted(gks.keys.items())
        all_seeds = np.stack(
            [np.frombuffer(sd, dtype=np.uint8) for _, gk in items for sd in gk.a_seeds],
            axis=0,
        )
        expanded = self.ctx.expand_seeds_fast(all_seeds, self.ctx.params.all_primes)
        nq = self.ctx.params.num_q
        for idx, (_, gk) in enumerate(items):
            gk.a_ntt = expanded[idx * nq : (idx + 1) * nq].astype(np.uint64)

        sid = self._next_sid
        self._next_sid += 1
        self.sessions[sid] = gks
        if self._cuda_engine is not None:
            self._cuda_engine.register_session(sid, gks)
        return sid

    def _get_packed_cpu(self, op_id: int) -> BSGSPackedMatrix:
        if op_id not in self.packed_cpu:
            w = self.weights_int8[op_id]
            dummy_scales = np.ones(w.shape[0], dtype=np.float32)
            self.packed_cpu[op_id] = pack_linear_matrix(
                w, dummy_scales, params=self.ctx.params, use_half_ring=self.use_half_ring
            )
        return self.packed_cpu[op_id]

    def run_linear_direct_gpu(self, session_id: int, op_id: int, n_tokens: int, seeds_gpu, c0_gpu):
        assert self._cuda_engine is not None
        return self._cuda_engine.matmul_tensors_direct(session_id, op_id, n_tokens, seeds_gpu, c0_gpu)

    def run_moe_direct_gpu(
        self, session_id: int, moe_id: int, is_down: bool, n_tokens: int,
        expert_pool: Optional[List[int]], seeds_gpu, c0_gpu,
    ):
        assert self._cuda_engine is not None
        return self._cuda_engine.moe_matmul_direct(
            session_id, moe_id, is_down, n_tokens, expert_pool, seeds_gpu, c0_gpu
        )

    def run_cheetah_linear_direct_gpu(self, op_id: int, n_tokens: int, c0_gpu, c1_gpu):
        assert self._cuda_engine is not None
        return self._cuda_engine.matmul_direct(op_id, n_tokens, c0_gpu, c1_gpu)

    def run_cheetah_moe_direct_gpu(
        self, moe_id: int, is_down: bool, n_tokens: int, expert_pool: Optional[List[int]], c0_gpu, c1_gpu
    ):
        assert self._cuda_engine is not None
        return self._cuda_engine.moe_matmul_direct(moe_id, is_down, n_tokens, expert_pool, c0_gpu, c1_gpu)

    def _pack_downlink(self, y_c0: np.ndarray, y_c1: np.ndarray) -> bytes:
        if self.downlink_modswitch:
            return serialize_modswitched_1limb(self.ctx, y_c0, y_c1)
        return serialize_full_arrays(y_c0, y_c1)

    def run_linear_rpc(
        self,
        session_id: int,
        op_id: int,
        n_tokens: int,
        seeded_cts_buf: bytes,
    ) -> bytes:
        """Execute batched encrypted Y = W_op @ X for `n_tokens` tokens (zero-copy fast path)."""
        op = self.ops[op_id]
        p = self.ctx.params

        if self._cuda_engine is not None:
            (B_ct,) = struct.unpack_from("<I", seeded_cts_buf, 0)
            seeds_bytes = B_ct * 32
            seeds_np = np.frombuffer(seeded_cts_buf, dtype=np.uint8, count=seeds_bytes, offset=4).reshape(B_ct, 32)
            c0_np = np.frombuffer(
                seeded_cts_buf, dtype=np.uint32, count=B_ct * p.num_q * p.N, offset=4 + seeds_bytes
            ).reshape(B_ct, p.num_q, p.N)
            if self.downlink_modswitch and hasattr(self._cuda_engine, "_pack_modswitch_1limb_gpu"):
                return self._cuda_engine.matmul_batch_seeded(
                    session_id, op_id, n_tokens, seeds_np, c0_np, modswitch_1limb=True
                )
            y_c0, y_c1 = self._cuda_engine.matmul_batch_seeded(
                session_id, op_id, n_tokens, seeds_np, c0_np
            )
            return self._pack_downlink(y_c0, y_c1)

        gks = self.sessions[session_id]
        c0_in, c1_in = deserialize_seeded_arrays(seeded_cts_buf, self.ctx)
        n_in_ct = (op.in_features + p.N - 1) // p.N
        assert c0_in.shape[0] == n_tokens * n_in_ct
        packed = self._get_packed_cpu(op_id)
        cts_in = [
            Ciphertext(c0=c0_in[i].astype(np.uint64), c1=c1_in[i].astype(np.uint64))
            for i in range(c0_in.shape[0])
        ]
        cts_out: List[Ciphertext] = []
        for t_idx in range(n_tokens):
            tok_in = cts_in[t_idx * n_in_ct : (t_idx + 1) * n_in_ct]
            cts_out.extend(bsgs_matmul(self.ctx, packed, tok_in, gks))
        y_c0 = np.stack([ct.c0.astype(np.uint32) for ct in cts_out], axis=0)
        y_c1 = np.stack([ct.c1.astype(np.uint32) for ct in cts_out], axis=0)
        return self._pack_downlink(y_c0, y_c1)

    def run_moe_rpc(
        self,
        session_id: int,
        moe_id: int,
        is_down: bool,
        n_tokens: int,
        expert_pool: Optional[List[int]],
        seeded_cts_buf: bytes,
    ) -> bytes:
        """Execute batched encrypted MoE gate_up or down across `expert_pool` (None = all E oblivious)."""
        p = self.ctx.params
        if self._cuda_engine is not None:
            (B_ct,) = struct.unpack_from("<I", seeded_cts_buf, 0)
            seeds_bytes = B_ct * 32
            seeds_np = np.frombuffer(seeded_cts_buf, dtype=np.uint8, count=seeds_bytes, offset=4).reshape(B_ct, 32)
            c0_np = np.frombuffer(
                seeded_cts_buf, dtype=np.uint32, count=B_ct * p.num_q * p.N, offset=4 + seeds_bytes
            ).reshape(B_ct, p.num_q, p.N)
            if self.downlink_modswitch and hasattr(self._cuda_engine, "_pack_modswitch_1limb_gpu"):
                return self._cuda_engine.moe_matmul_seeded(
                    session_id, moe_id, is_down, n_tokens, expert_pool, seeds_np, c0_np, modswitch_1limb=True
                )
            y_c0, y_c1 = self._cuda_engine.moe_matmul_seeded(
                session_id, moe_id, is_down, n_tokens, expert_pool, seeds_np, c0_np
            )
            return self._pack_downlink(y_c0, y_c1)

        # CPU fallback (for local unit & E2E MoE testing!)
        gks = self.sessions[session_id]
        w_gu, w_dn = self.moe_weights_int8[moe_id]
        E, M_e, H = w_gu.shape
        d_e = w_dn.shape[2]
        pool = list(range(E)) if expert_pool is None else expert_pool
        if not is_down:
            W_2d = np.ascontiguousarray(w_gu[pool].reshape(len(pool) * M_e, H))
        else:
            W_2d = np.ascontiguousarray(np.transpose(w_dn[pool], (1, 0, 2)).reshape(H, len(pool) * d_e))

        packed = pack_linear_matrix(
            W_2d, np.ones(W_2d.shape[0], dtype=np.float32), params=p, use_half_ring=self.use_half_ring
        )
        c0_in, c1_in = deserialize_seeded_arrays(seeded_cts_buf, self.ctx)
        n_in_ct = packed.n_in_ct
        cts_in = [
            Ciphertext(c0=c0_in[i].astype(np.uint64), c1=c1_in[i].astype(np.uint64))
            for i in range(c0_in.shape[0])
        ]
        cts_out: List[Ciphertext] = []
        for t_idx in range(n_tokens):
            tok_in = cts_in[t_idx * n_in_ct : (t_idx + 1) * n_in_ct]
            cts_out.extend(bsgs_matmul(self.ctx, packed, tok_in, gks))
        y_c0 = np.stack([ct.c0.astype(np.uint32) for ct in cts_out], axis=0)
        y_c1 = np.stack([ct.c1.astype(np.uint32) for ct in cts_out], axis=0)
        return self._pack_downlink(y_c0, y_c1)

    def run_batch_frames(self, count: int, buf: bytes, offset: int = 0) -> bytes:
        """Execute `count` inner RPC frames sequentially on GPU/CPU inside 1 single network RTT!"""
        parts = []
        off = offset
        for _ in range(count):
            (flen,) = struct.unpack_from("<I", buf, off)
            off += 4
            inner = buf[off : off + flen]
            off += flen
            iop = inner[0]
            if iop == OP_LINEAR_RPC:
                sid, op_id, n_tokens = struct.unpack_from("<III", inner, 1)
                out_b = self.run_linear_rpc(sid, op_id, n_tokens, inner[13:])
            elif iop == OP_MOE_RPC:
                sid, moe_id, is_down, n_tokens, pool, cts_b = unpack_moe_rpc_body(inner[1:])
                out_b = self.run_moe_rpc(sid, moe_id, is_down, n_tokens, pool, cts_b)
            else:
                raise ValueError(f"Unsupported inner batch opcode: {iop}")
            parts.append(struct.pack("<I", len(out_b)))
            parts.append(out_b)
        return b"".join(parts)


def create_fastapi_app(
    bundle_dir: str | Path,
    backend: str = "auto",
    preset: str = "2limb",
    weight_bits: Optional[int] = None,
    scheme: str = "bsgs",
    downlink_modswitch: bool = False,
    cache_lm_head: Optional[bool] = None,
    pre_ntt_budget_gb: Optional[float] = None,
):
    """Create a binary WebSocket + HTTP/2 FastAPI server for Phantxm."""
    from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect

    globals().update(Request=Request, Response=Response, WebSocket=WebSocket)

    app = FastAPI(title="Phantxm Encrypted Linear Server")
    engine = PhantxmServerEngine(
        bundle_dir,
        backend=backend,
        preset=preset,
        weight_bits=weight_bits,
        scheme=scheme,
        downlink_modswitch=downlink_modswitch,
        cache_lm_head=cache_lm_head,
        pre_ntt_budget_gb=pre_ntt_budget_gb,
    )

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model": engine.plan.model_id,
            "backend": engine.backend,
            "preset": engine.preset,
            "scheme": engine.scheme,
            "downlink_modswitch": engine.downlink_modswitch,
            "num_ops": len(engine.ops),
            "num_moe_ops": len(engine.moe_ops),
        }

    @app.post("/session")
    async def init_session_http(request: Request):
        body = await request.body()
        sid = engine.register_session(body)
        return Response(content=struct.pack("<I", sid), media_type="application/octet-stream")

    @app.post("/linear")
    async def linear_rpc_http(request: Request):
        body = await request.body()
        sid, op_id, n_tokens = struct.unpack_from("<III", body, 0)
        t0 = time.perf_counter()
        out_buf = engine.run_linear_rpc(sid, op_id, n_tokens, body[12:])
        srv_ms = (time.perf_counter() - t0) * 1000.0
        return Response(
            content=struct.pack("<d", srv_ms) + out_buf,
            media_type="application/octet-stream",
        )

    @app.post("/moe")
    async def moe_rpc_http(request: Request):
        body = await request.body()
        sid, moe_id, is_down, n_tokens, pool, cts_b = unpack_moe_rpc_body(body)
        t0 = time.perf_counter()
        out_buf = engine.run_moe_rpc(sid, moe_id, is_down, n_tokens, pool, cts_b)
        srv_ms = (time.perf_counter() - t0) * 1000.0
        return Response(
            content=struct.pack("<d", srv_ms) + out_buf,
            media_type="application/octet-stream",
        )

    @app.post("/batch")
    async def batch_rpc_http(request: Request):
        body = await request.body()
        (count,) = struct.unpack_from("<H", body, 0)
        t0 = time.perf_counter()
        out_buf = engine.run_batch_frames(count, body, offset=2)
        srv_ms = (time.perf_counter() - t0) * 1000.0
        return Response(
            content=struct.pack("<dH", srv_ms, count) + out_buf,
            media_type="application/octet-stream",
        )

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        init_chunks: list[bytes] = []
        try:
            while True:
                data = await ws.receive_bytes()
                opcode = data[0]
                if opcode == OP_INIT_SESSION:
                    sid = engine.register_session(data[1:])
                    await ws.send_bytes(struct.pack("<BI", OP_INIT_RESP, sid))
                elif opcode == OP_INIT_CHUNK:
                    idx, total = struct.unpack_from("<II", data, 1)
                    if idx == 0:
                        init_chunks = []
                    init_chunks.append(data[9:])
                    if idx + 1 < total:
                        await ws.send_bytes(struct.pack("<B", OP_CHUNK_ACK))
                    else:
                        sid = engine.register_session(b"".join(init_chunks))
                        init_chunks = []
                        await ws.send_bytes(struct.pack("<BI", OP_INIT_RESP, sid))
                elif opcode == OP_LINEAR_RPC:
                    sid, op_id, n_tokens = struct.unpack_from("<III", data, 1)
                    t0 = time.perf_counter()
                    out_buf = engine.run_linear_rpc(sid, op_id, n_tokens, data[13:])
                    srv_ms = (time.perf_counter() - t0) * 1000.0
                    await ws.send_bytes(struct.pack("<Bd", OP_LINEAR_RESP, srv_ms) + out_buf)
                elif opcode == OP_MOE_RPC:
                    sid, moe_id, is_down, n_tokens, pool, cts_b = unpack_moe_rpc_body(data[1:])
                    t0 = time.perf_counter()
                    out_buf = engine.run_moe_rpc(sid, moe_id, is_down, n_tokens, pool, cts_b)
                    srv_ms = (time.perf_counter() - t0) * 1000.0
                    await ws.send_bytes(struct.pack("<Bd", OP_MOE_RESP, srv_ms) + out_buf)
                elif opcode == OP_BATCH_RPC:
                    (count,) = struct.unpack_from("<H", data, 1)
                    t0 = time.perf_counter()
                    out_buf = engine.run_batch_frames(count, data, offset=3)
                    srv_ms = (time.perf_counter() - t0) * 1000.0
                    await ws.send_bytes(struct.pack("<BdH", OP_BATCH_RESP, srv_ms, count) + out_buf)
                else:
                    raise ValueError(f"Unknown opcode: {opcode}")
        except WebSocketDisconnect:
            pass

    return app
