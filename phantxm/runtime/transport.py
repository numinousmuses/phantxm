"""Transport abstraction: in-process local transport & persistent binary WebSocket transport."""

from __future__ import annotations

import asyncio
import struct
import threading
import time
from typing import Protocol, Tuple

from phantxm.crypto.bgv import GaloisKeySet
from phantxm.crypto.wire import serialize_galois_keys

# Binary WebSocket message opcodes:
#   0x01: INIT_SESSION  [u8 opcode][bytes galois_keys]          -> [u8 0x81][u32 session_id]
#   0x02: LINEAR_RPC    [u8 opcode][u32 sid][u32 op_id][u32 B][bytes seeded_cts]
#                    -> [u8 0x82][f64 server_ms][bytes out_cts]
#   0x04: MOE_RPC       [u8 opcode][u32 sid][u32 moe_id][u8 is_down][u32 B][i32 pool_len][u32*pool][bytes seeded_cts]
#                    -> [u8 0x84][f64 server_ms][bytes out_cts]
#   0x05: BATCH_RPC     [u8 opcode][u16 count][ [u32 len][inner_rpc_frame] * count ]
#                    -> [u8 0x85][f64 server_ms][u16 count][ [u32 len][out_cts] * count ]
OP_INIT_SESSION = 0x01
OP_LINEAR_RPC = 0x02
OP_INIT_CHUNK = 0x03
OP_MOE_RPC = 0x04
OP_BATCH_RPC = 0x05
OP_INIT_RESP = 0x81
OP_LINEAR_RESP = 0x82
OP_CHUNK_ACK = 0x83
OP_MOE_RESP = 0x84
OP_BATCH_RESP = 0x85


def pack_moe_rpc_body(
    session_id: int,
    moe_id: int,
    is_down: bool,
    n_tokens: int,
    expert_pool: list[int] | None,
    seeded_cts_buf: bytes,
) -> bytes:
    pool_len = -1 if expert_pool is None else len(expert_pool)
    hdr = struct.pack("<IIBIi", session_id, moe_id, 1 if is_down else 0, n_tokens, pool_len)
    if expert_pool is not None and pool_len > 0:
        pool_bytes = struct.pack(f"<{pool_len}I", *expert_pool)
        return hdr + pool_bytes + seeded_cts_buf
    return hdr + seeded_cts_buf


def unpack_moe_rpc_body(body: bytes) -> tuple[int, int, bool, int, list[int] | None, bytes]:
    sid, moe_id, is_down_u8, n_tokens, pool_len = struct.unpack_from("<IIBIi", body, 0)
    off = 17
    if pool_len < 0:
        pool = None
    elif pool_len == 0:
        pool = []
    else:
        pool = list(struct.unpack_from(f"<{pool_len}I", body, off))
        off += 4 * pool_len
    return sid, moe_id, bool(is_down_u8), n_tokens, pool, body[off:]


class PhantxmTransport(Protocol):
    """Client-to-server encrypted RPC transport."""

    def init_session(self, gks: GaloisKeySet) -> int: ...

    def encrypted_linear(
        self, session_id: int, op_id: int, n_tokens: int, seeded_cts_buf: bytes
    ) -> Tuple[bytes, float]:
        """Execute encrypted linear op; returns (full_cts_buf, server_compute_ms)."""
        ...

    def close(self) -> None: ...


class LocalTransport:
    """Zero-network in-process transport wrapping a PhantxmServerEngine."""

    def __init__(self, server_engine) -> None:
        self.server = server_engine
        self.bytes_up = 0
        self.bytes_down = 0
        self.rpc_count = 0
        self.server_ms_total = 0.0

    def init_session(self, gks: GaloisKeySet | None) -> int:
        if gks is None:
            return 1
        buf = serialize_galois_keys(gks)
        self.bytes_up += len(buf)
        return self.server.register_session(buf)

    def encrypted_linear(
        self, session_id: int, op_id: int, n_tokens: int, seeded_cts_buf: bytes
    ) -> Tuple[bytes, float]:
        self.bytes_up += len(seeded_cts_buf)
        self.rpc_count += 1
        t0 = time.perf_counter()
        resp = self.server.run_linear_rpc(session_id, op_id, n_tokens, seeded_cts_buf)
        server_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_down += len(resp)
        self.server_ms_total += server_ms
        return resp, server_ms

    def encrypted_moe(
        self,
        session_id: int,
        moe_id: int,
        is_down: bool,
        n_tokens: int,
        expert_pool: list[int] | None,
        seeded_cts_buf: bytes,
    ) -> Tuple[bytes, float]:
        self.bytes_up += len(seeded_cts_buf)
        self.rpc_count += 1
        t0 = time.perf_counter()
        resp = self.server.run_moe_rpc(session_id, moe_id, is_down, n_tokens, expert_pool, seeded_cts_buf)
        server_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_down += len(resp)
        self.server_ms_total += server_ms
        return resp, server_ms

    def batch_rpc(self, calls: list[dict]) -> list[Tuple[bytes, float]]:
        """Execute independent sibling RPCs (e.g. shared_expert + MoE) in ONE logical round-trip!"""
        self.rpc_count += 1
        out: list[Tuple[bytes, float]] = []
        n = max(1, len(calls))
        for c in calls:
            buf = c["buf"]
            self.bytes_up += len(buf)
            t0 = time.perf_counter()
            if c["kind"] == "linear":
                resp = self.server.run_linear_rpc(c["session_id"], c["op_id"], c["n_tokens"], buf)
            else:
                resp = self.server.run_moe_rpc(
                    c["session_id"], c["moe_id"], c["is_down"], c["n_tokens"], c["expert_pool"], buf
                )
            ms = (time.perf_counter() - t0) * 1000.0
            self.bytes_down += len(resp)
            self.server_ms_total += ms
            out.append((resp, ms))
        return out

    def close(self) -> None:
        pass


class DirectGPUCipherTransport(LocalTransport):
    """Zero-copy GPUDirect ciphertext channel (passes ONLY encrypted GPU tensors; zero Python bytes copies).

    100% identical RNS-BGV cryptography and blind server isolation as LocalTransport,
    eliminating host PCIe & Python `tobytes()` overhead for colocated / RDMA deployments.
    """

    supports_direct_gpu = True

    def encrypted_linear_gpu(
        self,
        session_id: int,
        op_id: int,
        n_tokens: int,
        seeds_gpu,
        c0_gpu,
    ):
        self.bytes_up += int(seeds_gpu.numel() + c0_gpu.numel() * 4)
        self.rpc_count += 1
        t0 = time.perf_counter()
        y0, y1 = self.server.run_linear_direct_gpu(session_id, op_id, n_tokens, seeds_gpu, c0_gpu)
        server_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_down += int((y0.numel() + y1.numel()) * 4)
        self.server_ms_total += server_ms
        return y0, y1, server_ms

    def encrypted_moe_gpu(
        self,
        session_id: int,
        moe_id: int,
        is_down: bool,
        n_tokens: int,
        expert_pool: list[int] | None,
        seeds_gpu,
        c0_gpu,
    ):
        self.bytes_up += int(seeds_gpu.numel() + c0_gpu.numel() * 4)
        self.rpc_count += 1
        t0 = time.perf_counter()
        y0, y1 = self.server.run_moe_direct_gpu(
            session_id, moe_id, is_down, n_tokens, expert_pool, seeds_gpu, c0_gpu
        )
        server_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_down += int((y0.numel() + y1.numel()) * 4)
        self.server_ms_total += server_ms
        return y0, y1, server_ms

    def cheetah_linear_gpu(self, op_id: int, n_tokens: int, seeds_gpu, c0_gpu, c1_gpu):
        self.bytes_up += int(seeds_gpu.numel() + c0_gpu.numel() * 4)
        self.rpc_count += 1
        t0 = time.perf_counter()
        y0, y1 = self.server.run_cheetah_linear_direct_gpu(op_id, n_tokens, c0_gpu, c1_gpu)
        server_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_down += int((y0.numel() + y1.numel()) * 4)
        self.server_ms_total += server_ms
        return y0, y1, server_ms

    def cheetah_moe_gpu(
        self, moe_id: int, is_down: bool, n_tokens: int, expert_pool: list[int] | None, seeds_gpu, c0_gpu, c1_gpu
    ):
        self.bytes_up += int(seeds_gpu.numel() + c0_gpu.numel() * 4)
        self.rpc_count += 1
        t0 = time.perf_counter()
        y0, y1 = self.server.run_cheetah_moe_direct_gpu(moe_id, is_down, n_tokens, expert_pool, c0_gpu, c1_gpu)
        server_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_down += int((y0.numel() + y1.numel()) * 4)
        self.server_ms_total += server_ms
        return y0, y1, server_ms


class WebSocketTransport:
    """Synchronous wrapper over a persistent binary WebSocket connection (TCP_NODELAY)."""

    def __init__(self, url: str, artificial_rtt_ms: float = 0.0) -> None:
        import websockets

        self.url = url
        self.artificial_rtt_ms = float(artificial_rtt_ms)
        self.bytes_up = 0
        self.bytes_down = 0
        self.rpc_count = 0
        self.server_ms_total = 0.0
        self.net_ms_total = 0.0

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

        async def _connect():
            ws = await websockets.connect(
                url,
                max_size=256 * 1024 * 1024,
                compression=None,
                ping_interval=30,
            )
            return ws

        self._ws = asyncio.run_coroutine_threadsafe(_connect(), self._loop).result(timeout=180)

    def _call(self, payload: bytes) -> bytes:
        rtt_s = self.artificial_rtt_ms / 1000.0

        async def _send_recv():
            if rtt_s > 0.0:
                await asyncio.sleep(rtt_s * 0.5)
            await self._ws.send(payload)
            resp = await self._ws.recv()
            if rtt_s > 0.0:
                await asyncio.sleep(rtt_s * 0.5)
            return resp

        return asyncio.run_coroutine_threadsafe(_send_recv(), self._loop).result(timeout=300)

    def init_session(self, gks: GaloisKeySet | None) -> int:
        gk_buf = b"" if gks is None else serialize_galois_keys(gks)
        chunk_size = 2 * 1024 * 1024  # 2 MiB chunks stay well below any cloud WS proxy frame cap
        if len(gk_buf) <= chunk_size:
            payload = struct.pack("<B", OP_INIT_SESSION) + gk_buf
            self.bytes_up += len(payload)
            resp = self._call(payload)
            self.bytes_down += len(resp)
            opcode, sid = struct.unpack_from("<BI", resp, 0)
            assert opcode == OP_INIT_RESP, f"Unexpected opcode: {opcode}"
            return sid

        total_chunks = (len(gk_buf) + chunk_size - 1) // chunk_size
        sid = -1
        for idx in range(total_chunks):
            chunk = gk_buf[idx * chunk_size : (idx + 1) * chunk_size]
            payload = struct.pack("<BII", OP_INIT_CHUNK, idx, total_chunks) + chunk
            self.bytes_up += len(payload)
            resp = self._call(payload)
            self.bytes_down += len(resp)
            if idx + 1 < total_chunks:
                assert resp[0] == OP_CHUNK_ACK, f"Unexpected chunk ack: {resp[0]}"
            else:
                opcode, sid = struct.unpack_from("<BI", resp, 0)
                assert opcode == OP_INIT_RESP, f"Unexpected opcode: {opcode}"
        return sid

    def encrypted_linear(
        self, session_id: int, op_id: int, n_tokens: int, seeded_cts_buf: bytes
    ) -> Tuple[bytes, float]:
        header = struct.pack("<BIII", OP_LINEAR_RPC, session_id, op_id, n_tokens)
        payload = header + seeded_cts_buf
        self.bytes_up += len(payload)
        self.rpc_count += 1
        t0 = time.perf_counter()
        resp = self._call(payload)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_down += len(resp)

        opcode, server_ms = struct.unpack_from("<Bd", resp, 0)
        assert opcode == OP_LINEAR_RESP, f"Unexpected opcode: {opcode}"
        self.server_ms_total += server_ms
        self.net_ms_total += max(0.0, wall_ms - server_ms)
        return resp[9:], server_ms

    def encrypted_moe(
        self,
        session_id: int,
        moe_id: int,
        is_down: bool,
        n_tokens: int,
        expert_pool: list[int] | None,
        seeded_cts_buf: bytes,
    ) -> Tuple[bytes, float]:
        body = pack_moe_rpc_body(session_id, moe_id, is_down, n_tokens, expert_pool, seeded_cts_buf)
        payload = struct.pack("<B", OP_MOE_RPC) + body
        self.bytes_up += len(payload)
        self.rpc_count += 1
        t0 = time.perf_counter()
        resp = self._call(payload)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_down += len(resp)

        opcode, server_ms = struct.unpack_from("<Bd", resp, 0)
        assert opcode == OP_MOE_RESP, f"Unexpected opcode: {opcode}"
        self.server_ms_total += server_ms
        self.net_ms_total += max(0.0, wall_ms - server_ms)
        return resp[9:], server_ms

    def batch_rpc(self, calls: list[dict]) -> list[Tuple[bytes, float]]:
        """Send multiple independent sibling RPCs in ONE single WebSocket frame (1 network RTT!)."""
        parts = [struct.pack("<BH", OP_BATCH_RPC, len(calls))]
        for c in calls:
            if c["kind"] == "linear":
                inner = struct.pack("<BIII", OP_LINEAR_RPC, c["session_id"], c["op_id"], c["n_tokens"]) + c["buf"]
            else:
                inner = struct.pack("<B", OP_MOE_RPC) + pack_moe_rpc_body(
                    c["session_id"], c["moe_id"], c["is_down"], c["n_tokens"], c["expert_pool"], c["buf"]
                )
            parts.append(struct.pack("<I", len(inner)))
            parts.append(inner)
        payload = b"".join(parts)
        self.bytes_up += len(payload)
        self.rpc_count += 1
        t0 = time.perf_counter()
        resp = self._call(payload)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_down += len(resp)

        opcode, server_ms, count = struct.unpack_from("<BdH", resp, 0)
        assert opcode == OP_BATCH_RESP and count == len(calls), f"Unexpected batch resp: {opcode}, {count}"
        self.server_ms_total += server_ms
        self.net_ms_total += max(0.0, wall_ms - server_ms)
        off = 11
        out: list[Tuple[bytes, float]] = []
        per_ms = server_ms / max(1, count)
        for _ in range(count):
            (rlen,) = struct.unpack_from("<I", resp, off)
            off += 4
            out.append((resp[off : off + rlen], per_ms))
            off += rlen
        return out

    def close(self) -> None:
        async def _close():
            await self._ws.close()

        try:
            asyncio.run_coroutine_threadsafe(_close(), self._loop).result(timeout=5)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=2)


class HTTPTransport:
    """Zero-dependency persistent Keep-Alive binary HTTP/HTTPS transport (works behind all cloud proxies)."""

    def __init__(self, base_url: str) -> None:
        import http.client
        from urllib.parse import urlparse

        parsed = urlparse(base_url.rstrip("/"))
        self.scheme = parsed.scheme or "https"
        self.host = parsed.hostname or "localhost"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self._conn_cls = (
            http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        )
        self._conn = self._conn_cls(self.host, self.port, timeout=300)

        self.bytes_up = 0
        self.bytes_down = 0
        self.rpc_count = 0
        self.server_ms_total = 0.0
        self.net_ms_total = 0.0

    def _post(self, path: str, body: bytes) -> bytes:
        import http.client

        headers = {
            "Content-Type": "application/octet-stream",
            "Content-Length": str(len(body)),
            "Connection": "keep-alive",
        }
        full_path = f"{self.base_path}{path}"
        for attempt in range(2):
            try:
                self._conn.request("POST", full_path, body=body, headers=headers)
                resp = self._conn.getresponse()
                data = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} from {full_path}: {data[:200]!r}")
                return data
            except (http.client.HTTPException, ConnectionError, BrokenPipeError):
                if attempt == 1:
                    raise
                self._conn.close()
                self._conn = self._conn_cls(self.host, self.port, timeout=300)
        raise RuntimeError("unreachable")

    def init_session(self, gks: GaloisKeySet | None) -> int:
        gk_buf = b"" if gks is None else serialize_galois_keys(gks)
        self.bytes_up += len(gk_buf)
        resp = self._post("/session", gk_buf)
        self.bytes_down += len(resp)
        (sid,) = struct.unpack_from("<I", resp, 0)
        return sid

    def encrypted_linear(
        self, session_id: int, op_id: int, n_tokens: int, seeded_cts_buf: bytes
    ) -> Tuple[bytes, float]:
        payload = struct.pack("<III", session_id, op_id, n_tokens) + seeded_cts_buf
        self.bytes_up += len(payload)
        self.rpc_count += 1
        t0 = time.perf_counter()
        resp = self._post("/linear", payload)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_down += len(resp)
        (server_ms,) = struct.unpack_from("<d", resp, 0)
        self.server_ms_total += server_ms
        self.net_ms_total += max(0.0, wall_ms - server_ms)
        return resp[8:], server_ms

    def encrypted_moe(
        self,
        session_id: int,
        moe_id: int,
        is_down: bool,
        n_tokens: int,
        expert_pool: list[int] | None,
        seeded_cts_buf: bytes,
    ) -> Tuple[bytes, float]:
        payload = pack_moe_rpc_body(session_id, moe_id, is_down, n_tokens, expert_pool, seeded_cts_buf)
        self.bytes_up += len(payload)
        self.rpc_count += 1
        t0 = time.perf_counter()
        resp = self._post("/moe", payload)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_down += len(resp)
        (server_ms,) = struct.unpack_from("<d", resp, 0)
        self.server_ms_total += server_ms
        self.net_ms_total += max(0.0, wall_ms - server_ms)
        return resp[8:], server_ms

    def batch_rpc(self, calls: list[dict]) -> list[Tuple[bytes, float]]:
        parts = [struct.pack("<H", len(calls))]
        for c in calls:
            if c["kind"] == "linear":
                inner = struct.pack("<BIII", OP_LINEAR_RPC, c["session_id"], c["op_id"], c["n_tokens"]) + c["buf"]
            else:
                inner = struct.pack("<B", OP_MOE_RPC) + pack_moe_rpc_body(
                    c["session_id"], c["moe_id"], c["is_down"], c["n_tokens"], c["expert_pool"], c["buf"]
                )
            parts.append(struct.pack("<I", len(inner)))
            parts.append(inner)
        payload = b"".join(parts)
        self.bytes_up += len(payload)
        self.rpc_count += 1
        t0 = time.perf_counter()
        resp = self._post("/batch", payload)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_down += len(resp)
        server_ms, count = struct.unpack_from("<dH", resp, 0)
        self.server_ms_total += server_ms
        self.net_ms_total += max(0.0, wall_ms - server_ms)
        off = 10
        out: list[Tuple[bytes, float]] = []
        per_ms = server_ms / max(1, count)
        for _ in range(count):
            (rlen,) = struct.unpack_from("<I", resp, off)
            off += 4
            out.append((resp[off : off + rlen], per_ms))
            off += rlen
        return out

    def close(self) -> None:
        self._conn.close()
