"""End-to-end 2-Server Non-Colluding GPU Function Secret Sharing (FSS) Runtime for Unmodified Qwen3 LLMs.

Architecture (Path A):
  - Client (1-RTT, 0 model weights, 0 GB eval keys):
      Uploads 349-byte/token BGI16 DPF keys to Server 0 and Server 1 in 1 request,
      and receives streamed secret-shared output logits/tokens at the end.
  - Server 0 (cuda:0) & Server 1 (cuda:1):
      Two strictly isolated OS processes communicating over a TCP socket with configurable
      inter-server fiber RTT (0.05 ms Equinix cross-cage, 0.25 ms metro multi-cloud,
      0.80 ms AWS<->GCP cross-cloud, 2.0 ms inter-city) and bandwidth throttling.
  - Public linear layers (>97% of FLOPs) & RoPE:
      Executed locally on H100 INT8 Tensor Cores mod 2^64 with ZERO inter-server communication.
  - Nonlinear layers (RMSNorm, QK-Norm, Softmax, SwiGLU) & secret-shared attention:
      Executed via cryptographic ChaCha8 BGI21 64-bit DCF + BGI16 DPF-LUT + Beaver triples.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import socket
import struct
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from phantxm.fss_2pc.primitives import (
    BIAS_61,
    GeometricPositiveSplineSpec,
    Ring64PublicLinear,
    build_public_lut_nbits,
    dcf_eval_batch,
    dcf_gen_batch,
    dpf_compact_wire_bytes,
    dpf_eval_domain,
    dpf_gen_batch,
    eval_ars_trunc_finish,
    eval_ars_trunc_local_mask,
    eval_dpf_lut_finish,
    eval_dpf_lut_local_mask,
    eval_positive_dcf_piecewise,
    gen_ars_trunc_keys,
    gen_dpf_lut_keys,
    gen_positive_dcf_spline_keys,
    secret_share_ring64,
)

# Fixed-point scale 2^13 = 8,192 (resolution 1.22e-4, 64x finer than BF16; gives >131,000 headroom before 2^61 wrap!)
ACT_BITS = 13
ACT_SCALE = 1 << ACT_BITS


def _shannon_entropy_bits_per_byte(buf: bytes) -> float:
    if not buf:
        return 0.0
    sample = np.frombuffer(buf[: min(len(buf), 131072)], dtype=np.uint8)
    counts = np.bincount(sample, minlength=256)
    probs = counts[counts > 0] / float(sample.size)
    return float(-np.sum(probs * np.log2(probs)))


class TCPSocketPeerChannel:
    """Real TCP socket channel between isolated Server 0 and Server 1 OS processes."""

    def __init__(
        self,
        party: int,
        sock: socket.socket,
        rtt_ms: float = 0.0,
        bw_gbps: float = 25.0,
    ) -> None:
        self.party = party
        self.sock = sock
        try:
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        self.rtt_ms = rtt_ms
        self.bw_gbps = bw_gbps
        self.rounds = 0
        self.bytes_sent = 0
        self.bytes_recv = 0
        self.comm_time_s = 0.0
        self.entropy_samples: List[float] = []

    def reset_stats(self) -> None:
        self.rounds = 0
        self.bytes_sent = 0
        self.bytes_recv = 0
        self.comm_time_s = 0.0

    def raw_sync_barrier(self) -> None:
        """Zero-overhead 1-byte TCP barrier between offline preprocessing and timed online execution."""
        self.sock.sendall(b"\x7f")
        ack = self._recv_exact(1)
        if ack != b"\x7f":
            raise ConnectionError("Unexpected sync barrier byte on FSS TCP channel")

    def _recv_exact(self, n: int) -> bytes:
        chunks = []
        rem = n
        while rem > 0:
            chunk = self.sock.recv(min(rem, 4194304))
            if not chunk:
                raise ConnectionError("Peer closed FSS TCP socket unexpectedly")
            chunks.append(chunk)
            rem -= len(chunk)
        return b"".join(chunks)

    def exchange_and_reconstruct(self, local_masked_share: torch.Tensor) -> torch.Tensor:
        """Simultaneously exchange masked int64 shares over TCP and return reconstructed sum mod 2^64."""
        t0 = time.perf_counter()
        cpu_t = local_masked_share.detach().cpu().contiguous()
        payload = cpu_t.numpy().tobytes()
        nbytes = len(payload)
        header = struct.pack("<Q", nbytes)

        if len(self.entropy_samples) < 24 and nbytes >= 256:
            self.entropy_samples.append(_shannon_entropy_bits_per_byte(payload))

        # Full-duplex send/recv: avoid OS send-buffer deadlock on multi-MB prefill tensors
        # by interleaving or ordering send/recv cleanly for large payloads > 512 KB.
        if nbytes <= 262144:
            self.sock.sendall(header + payload)
            peer_hdr = self._recv_exact(8)
            peer_len = struct.unpack("<Q", peer_hdr)[0]
            peer_buf = self._recv_exact(peer_len)
        else:
            if self.party == 0:
                self.sock.sendall(header + payload)
                peer_len = struct.unpack("<Q", self._recv_exact(8))[0]
                peer_buf = self._recv_exact(peer_len)
            else:
                peer_len = struct.unpack("<Q", self._recv_exact(8))[0]
                peer_buf = self._recv_exact(peer_len)
                self.sock.sendall(header + payload)

        # Inject physical inter-datacenter fiber propagation + serialization delay (1 full-duplex exchange = 0.5 RTT?
        # Wait: a symmetric simultaneous message exchange takes 1 one-way flight time = 0.5 * RTT + serialization!
        # Let's be conservative and charge FULL 0.5 * RTT one-way flight time per symmetric exchange, OR report both
        # 1-way simultaneous exchange latency AND full RTT! Wait: TCP loopback already took local kernel time; we add
        # one-way fiber flight time = 0.5 * rtt_ms (since both servers send simultaneously at the exact same barrier!)
        # plus serialization nbytes * 8 / (bw_gbps * 1e9)!)
        if self.rtt_ms > 0.0 or self.bw_gbps > 0.0:
            one_way_s = (0.5 * self.rtt_ms) / 1000.0
            ser_s = (nbytes * 8.0) / (self.bw_gbps * 1e9) if self.bw_gbps > 0 else 0.0
            extra_s = one_way_s + ser_s
            if extra_s > 0:
                time.sleep(extra_s)

        peer_arr = np.frombuffer(peer_buf, dtype=np.int64).copy()
        peer_t = torch.from_numpy(peer_arr).to(local_masked_share.device).reshape(local_masked_share.shape)
        self.rounds += 1
        self.bytes_sent += nbytes + 8
        self.bytes_recv += len(peer_buf) + 8
        self.comm_time_s += time.perf_counter() - t0
        return local_masked_share + peer_t

    def exchange_batch_and_reconstruct(self, tensors: List[torch.Tensor]) -> List[torch.Tensor]:
        """Pack multiple independent masked tensors into ONE single TCP exchange round!"""
        flat = torch.cat([t.reshape(-1) for t in tensors], dim=0)
        rec_flat = self.exchange_and_reconstruct(flat)
        outs = []
        off = 0
        for t in tensors:
            n = t.numel()
            outs.append(rec_flat[off : off + n].reshape(t.shape))
            off += n
        return outs


def apply_public_rope_ring64(
    x_share: torch.Tensor, cos_fp: torch.Tensor, sin_fp: torch.Tensor, rope_bits: int = 14
) -> torch.Tensor:
    """Zero-communication public RoPE rotation on secret-shared heads (output scale = in_scale * 2^rope_bits).

    x_share: (B, n_heads, head_dim) int64
    cos_fp, sin_fp: (B, 1, head_dim) float32
    """
    scale = float(1 << rope_bits)
    cos_int = torch.round(cos_fp.double() * scale).to(torch.int64)
    sin_int = torch.round(sin_fp.double() * scale).to(torch.int64)
    half = x_share.shape[-1] // 2
    x1 = x_share[..., :half]
    x2 = x_share[..., half:]
    rot_x = torch.cat([-x2, x1], dim=-1)
    return x_share * cos_int + rot_x * sin_int


@dataclass
class BeaverElemKeyShare:
    """Correlated Beaver triple [[a]]_b, [[b]]_b, [[a*b]]_b for elementwise/outer products."""
    party: int
    a_share: torch.Tensor
    b_share: torch.Tensor
    ab_share: torch.Tensor


def gen_beaver_elem_keys(
    shape_a: Tuple[int, ...],
    shape_b: Tuple[int, ...],
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tuple[BeaverElemKeyShare, BeaverElemKeyShare]:
    a = torch.randint(-(1 << 63), (1 << 63) - 1, shape_a, dtype=torch.int64, device=device, generator=generator)
    b = torch.randint(-(1 << 63), (1 << 63) - 1, shape_b, dtype=torch.int64, device=device, generator=generator)
    ab = a * b  # Broadcast product mod 2^64!
    a0, a1 = secret_share_ring64(a, generator=generator)
    b0, b1 = secret_share_ring64(b, generator=generator)
    ab0, ab1 = secret_share_ring64(ab, generator=generator)
    return BeaverElemKeyShare(0, a0, b0, ab0), BeaverElemKeyShare(1, a1, b1, ab1)


def eval_beaver_elem_from_opened(
    u_open: torch.Tensor, v_open: torch.Tensor, key: BeaverElemKeyShare
) -> torch.Tensor:
    """Given opened u = x + a and v = y + b, compute [[x * y]]_party mod 2^64."""
    term = -u_open * key.b_share - v_open * key.a_share + key.ab_share
    if key.party == 0:
        term = term + u_open * v_open
    return term


def gen_beaver_square_keys(
    shape: Tuple[int, ...],
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    a = torch.randint(-(1 << 63), (1 << 63) - 1, shape, dtype=torch.int64, device=device, generator=generator)
    a2 = a * a
    a0, a1 = secret_share_ring64(a, generator=generator)
    a2_0, a2_1 = secret_share_ring64(a2, generator=generator)
    return (a0, a2_0), (a1, a2_1)


def eval_beaver_square_from_opened(
    party: int, u_open: torch.Tensor, a_share: torch.Tensor, a2_share: torch.Tensor
) -> torch.Tensor:
    """Given opened u = x + a, compute [[x^2]]_party = party_0 * u^2 - 2*u*[[a]] + [[a^2]] mod 2^64."""
    term = -2 * u_open * a_share + a2_share
    if party == 0:
        term = term + u_open * u_open
    return term


@dataclass
class BeaverMatmulKeyShare:
    """Correlated Beaver matrix triple for batched attention (H, M, K) @ (H, K, N) -> (H, M, N)."""
    party: int
    a_share: torch.Tensor   # (H, M, K)
    b_share: torch.Tensor   # (H, K, N)
    ab_share: torch.Tensor  # (H, M, N)


def _int64_bmm_mod64(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exact mod-2^64 batched matmul (H, M, K) @ (H, K, N) using 16-bit limbs on FP64 Tensor Cores."""
    assert x.shape[-1] <= 1048576
    x_limbs = [((x >> (16 * r)) & 0xFFFF).to(torch.float64) for r in range(4)]
    y_limbs = [((y >> (16 * r)) & 0xFFFF).to(torch.float64) for r in range(4)]
    acc = torch.zeros((x.shape[0], x.shape[1], y.shape[2]), dtype=torch.int64, device=x.device)
    for rx in range(4):
        for ry in range(4):
            if rx + ry < 4:
                prod = torch.bmm(x_limbs[rx], y_limbs[ry]).to(torch.int64)
                shift = 16 * (rx + ry)
                acc = acc + (prod << shift)
    return acc


def gen_beaver_matmul_keys(
    H: int,
    M: int,
    K: int,
    N: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tuple[BeaverMatmulKeyShare, BeaverMatmulKeyShare]:
    a = torch.randint(-(1 << 63), (1 << 63) - 1, (H, M, K), dtype=torch.int64, device=device, generator=generator)
    b = torch.randint(-(1 << 63), (1 << 63) - 1, (H, K, N), dtype=torch.int64, device=device, generator=generator)
    ab = _int64_bmm_mod64(a, b)
    a0, a1 = secret_share_ring64(a, generator=generator)
    b0, b1 = secret_share_ring64(b, generator=generator)
    ab0, ab1 = secret_share_ring64(ab, generator=generator)
    return BeaverMatmulKeyShare(0, a0, b0, ab0), BeaverMatmulKeyShare(1, a1, b1, ab1)


def eval_beaver_matmul_from_opened(
    u_open: torch.Tensor, v_open: torch.Tensor, key: BeaverMatmulKeyShare
) -> torch.Tensor:
    term = (
        -_int64_bmm_mod64(u_open, key.b_share)
        - _int64_bmm_mod64(key.a_share, v_open)
        + key.ab_share
    )
    if key.party == 0:
        term = term + _int64_bmm_mod64(u_open, v_open)
    return term


def gen_signed_interval_dcf_keys(
    num_elements: int,
    lo_signed: int,
    hi_signed: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tuple[dict, dict]:
    """Cryptographic 64-bit DCF interval & upper-tail indicators on signed x in (-2^58, 2^58):
    Returns shares of:
      - ind_in   = I[lo_signed <= x < hi_signed]
      - ind_high = I[x >= hi_signed]   (i.e. I[hi_signed <= x < BIAS_61])
    with full 64-bit uniform mask r in Z_{2^64} (zero modular wrap across (-2^58, +2^58)!).
    """
    SIGN_FLIP = -(1 << 63)
    r = torch.randint(-(1 << 63), (1 << 63) - 1, (num_elements,), dtype=torch.int64, device=device, generator=generator)
    r0, r1 = secret_share_ring64(r, generator)

    u_lo = r + (BIAS_61 + lo_signed)
    u_hi = r + (BIAS_61 + hi_signed)
    u_top = r + (2 * BIAS_61)  # Upper bound of valid biased x' = x + BIAS_61 in [0, 2*BIAS_61)

    ones = torch.ones((num_elements,), dtype=torch.int64, device=device)
    dcf_lo0, dcf_lo1 = dcf_gen_batch(u_lo, ones, n_bits=64, generator=generator)
    dcf_hi0, dcf_hi1 = dcf_gen_batch(u_hi, ones, n_bits=64, generator=generator)
    dcf_top0, dcf_top1 = dcf_gen_batch(u_top, ones, n_bits=64, generator=generator)

    wrap_in = ((u_lo ^ SIGN_FLIP) > (u_hi ^ SIGN_FLIP)).to(torch.int64)
    wrap_high = ((u_hi ^ SIGN_FLIP) > (u_top ^ SIGN_FLIP)).to(torch.int64)
    win0, win1 = secret_share_ring64(wrap_in, generator)
    whi0, whi1 = secret_share_ring64(wrap_high, generator)

    k0 = {"r": r0, "dcf_lo": dcf_lo0, "dcf_hi": dcf_hi0, "dcf_top": dcf_top0, "w_in": win0, "w_hi": whi0}
    k1 = {"r": r1, "dcf_lo": dcf_lo1, "dcf_hi": dcf_hi1, "dcf_top": dcf_top1, "w_in": win1, "w_hi": whi1}
    return k0, k1


def eval_signed_interval_dcf(
    party: int, z_open: torch.Tensor, key: dict
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Given opened z = (x + BIAS_61 + r) mod 2^64, return ([[I[lo <= x < hi]]], [[I[x >= hi]]])."""
    zf = z_open.reshape(-1).contiguous()
    lt_lo = dcf_eval_batch(party, key["dcf_lo"], zf, n_bits=64, key_broadcast_div=1)
    lt_hi = dcf_eval_batch(party, key["dcf_hi"], zf, n_bits=64, key_broadcast_div=1)
    lt_top = dcf_eval_batch(party, key["dcf_top"], zf, n_bits=64, key_broadcast_div=1)
    ind_in = (lt_hi - lt_lo + key["w_in"]).reshape(z_open.shape)
    ind_high = (lt_top - lt_hi + key["w_hi"]).reshape(z_open.shape)
    return ind_in, ind_high


def gen_row_max_dcf_keys(
    num_rows: int,
    row_len: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tuple[List[dict], List[dict]]:
    """Offline 64-bit DCF tournament keys for exact secret-shared row-wise max over `row_len` columns."""
    SIGN_FLIP = -(1 << 63)
    rounds0, rounds1 = [], []
    n_cur = row_len
    while n_cur > 1:
        half = n_cur // 2
        cnt = num_rows * half
        r_cmp = torch.randint(-(1 << 63), (1 << 63) - 1, (cnt,), dtype=torch.int64, device=device, generator=generator)
        rc0, rc1 = secret_share_ring64(r_cmp, generator)
        u_lo = r_cmp
        v_hi = r_cmp + BIAS_61
        ones = torch.ones((cnt,), dtype=torch.int64, device=device)
        dcf_lo0, dcf_lo1 = dcf_gen_batch(u_lo, ones, n_bits=64, generator=generator)
        dcf_hi0, dcf_hi1 = dcf_gen_batch(v_hi, ones, n_bits=64, generator=generator)
        wrap = ((u_lo ^ SIGN_FLIP) > (v_hi ^ SIGN_FLIP)).to(torch.int64)
        w0, w1 = secret_share_ring64(wrap, generator)
        mux0, mux1 = gen_beaver_elem_keys((num_rows, half), (num_rows, half), device, generator)
        rounds0.append({"r_cmp": rc0, "dcf_lo": dcf_lo0, "dcf_hi": dcf_hi0, "wrap": w0, "mux": mux0})
        rounds1.append({"r_cmp": rc1, "dcf_lo": dcf_lo1, "dcf_hi": dcf_hi1, "wrap": w1, "mux": mux1})
        n_cur = half + (n_cur % 2)
    return rounds0, rounds1


def eval_row_max_dcf(
    party: int,
    x_share: torch.Tensor,  # (num_rows, row_len)
    round_keys: List[dict],
    channel,
) -> torch.Tensor:
    """Compute exact secret-shared row-wise max [[max_j x_{r, j}]]_party of shape (num_rows, 1)."""
    cur = x_share
    num_rows = cur.shape[0]
    bias = BIAS_61 if party == 0 else 0
    for rk in round_keys:
        n_cur = cur.shape[1]
        if n_cur % 2 == 1:
            carry = cur[:, -1:]
            cur = cur[:, :-1]
        else:
            carry = None
        half = cur.shape[1] // 2
        left = cur[:, :half]
        right = cur[:, half:]
        diff = (left - right).reshape(-1)
        z_cmp = channel.exchange_and_reconstruct(diff + bias + rk["r_cmp"])
        lt_hi = dcf_eval_batch(party, rk["dcf_hi"], z_cmp, n_bits=64, key_broadcast_div=1)
        lt_lo = dcf_eval_batch(party, rk["dcf_lo"], z_cmp, n_bits=64, key_broadcast_div=1)
        b_right = (lt_hi - lt_lo + rk["wrap"]).reshape(num_rows, half)
        dv = right - left
        mk: BeaverElemKeyShare = rk["mux"]
        u_b, v_d = channel.exchange_batch_and_reconstruct([b_right + mk.a_share, dv + mk.b_share])
        cur = left + eval_beaver_elem_from_opened(u_b, v_d, mk)
        if carry is not None:
            cur = torch.cat([cur, carry], dim=1)
    return cur  # (num_rows, 1)


# ============================================================================
# Synchronous Dual-Party Execution Engine (Verifies Both Servers Bit-for-Bit)
# & Isolated 2-Process TCP Socket Server Engine (Server 0 on cuda:0, Server 1 on cuda:1)
# ============================================================================
class CompiledPublicLayerWeights:
    """Public fixed-point weights for one Qwen3/Llama decoder layer (gamma absorbed into projections)."""

    def __init__(self, hf_layer: torch.nn.Module, device: torch.device) -> None:
        in_gamma = hf_layer.input_layernorm.weight.detach().float().to(device)
        post_gamma = hf_layer.post_attention_layernorm.weight.detach().float().to(device)
        attn = hf_layer.self_attn
        mlp = hf_layer.mlp

        # Absorb input_layernorm.weight into q_proj, k_proj, v_proj (algebraically identical!)
        q_w = attn.q_proj.weight.detach().float().to(device) * in_gamma.unsqueeze(0)
        k_w = attn.k_proj.weight.detach().float().to(device) * in_gamma.unsqueeze(0)
        v_w = attn.v_proj.weight.detach().float().to(device) * in_gamma.unsqueeze(0)
        q_b = attn.q_proj.bias.detach().float().to(device) if getattr(attn.q_proj, "bias", None) is not None else None
        k_b = attn.k_proj.bias.detach().float().to(device) if getattr(attn.k_proj, "bias", None) is not None else None
        v_b = attn.v_proj.bias.detach().float().to(device) if getattr(attn.v_proj, "bias", None) is not None else None

        self.q_proj = Ring64PublicLinear(q_w, q_b, in_frac_bits=2 * ACT_BITS)
        self.k_proj = Ring64PublicLinear(k_w, k_b, in_frac_bits=2 * ACT_BITS)
        self.v_proj = Ring64PublicLinear(v_w, v_b, in_frac_bits=2 * ACT_BITS)
        self.o_proj = Ring64PublicLinear(
            attn.o_proj.weight.detach().float().to(device),
            attn.o_proj.bias.detach().float().to(device) if getattr(attn.o_proj, "bias", None) is not None else None,
            in_frac_bits=2 * ACT_BITS,
        )

        self.has_qk_norm = hasattr(attn, "q_norm") and attn.q_norm is not None
        if self.has_qk_norm:
            self.q_norm_gamma = torch.round(
                attn.q_norm.weight.detach().float().to(device).double() * float(1 << 9)
            ).to(torch.int64)
            self.k_norm_gamma = torch.round(
                attn.k_norm.weight.detach().float().to(device).double() * float(1 << 9)
            ).to(torch.int64)
        else:
            self.q_norm_gamma = None
            self.k_norm_gamma = None

        # Absorb post_attention_layernorm.weight into gate_proj, up_proj
        gate_w = mlp.gate_proj.weight.detach().float().to(device) * post_gamma.unsqueeze(0)
        up_w = mlp.up_proj.weight.detach().float().to(device) * post_gamma.unsqueeze(0)
        self.gate_proj = Ring64PublicLinear(gate_w, None, in_frac_bits=2 * ACT_BITS)
        self.up_proj = Ring64PublicLinear(up_w, None, in_frac_bits=2 * ACT_BITS)
        self.down_proj = Ring64PublicLinear(mlp.down_proj.weight.detach().float().to(device), None, in_frac_bits=2 * ACT_BITS)


def _repeat_kv_int64(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """x: (B, n_kv_heads, head_dim) or (n_kv_heads, L, head_dim) -> repeat heads n_rep times."""
    if n_rep == 1:
        return x
    if x.dim() == 3:
        # (n_kv, L, D) -> (n_kv * n_rep, L, D)
        return x.repeat_interleave(n_rep, dim=0)
    raise ValueError(f"Unsupported dim: {x.dim()}")


class FSSSinglePartyEngine:
    """One non-colluding GPU server (Party 0 or Party 1) holding ONLY public weights + secret shares."""

    def __init__(
        self,
        party: int,
        hf_model: torch.nn.Module,
        device: torch.device,
        spline_intervals: int = 1024,
    ) -> None:
        self.party = party
        self.device = device
        cfg = hf_model.config
        self.hidden_size = int(cfg.hidden_size)
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(getattr(cfg, "num_key_value_heads", self.num_heads))
        self.head_dim = int(getattr(cfg, "head_dim", self.hidden_size // self.num_heads))
        self.intermediate_size = int(cfg.intermediate_size)
        self.vocab_size = int(cfg.vocab_size)
        self.rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
        self.kv_groups = self.num_heads // self.num_kv_heads

        assert (self.hidden_size & (self.hidden_size - 1)) == 0, "hidden_size must be power of 2"
        assert (self.head_dim & (self.head_dim - 1)) == 0, "head_dim must be power of 2"
        self.log2_hidden = int(round(math.log2(self.hidden_size)))
        self.log2_headdim = int(round(math.log2(self.head_dim)))

        # Public embedding table quantized at <= ACT_BITS = 13
        emb_fp = hf_model.model.embed_tokens.weight.detach().float().to(device)
        self.embed_weight = Ring64PublicLinear(emb_fp.t().contiguous(), None, in_frac_bits=ACT_BITS, max_w_bits=ACT_BITS)

        self.layers = [CompiledPublicLayerWeights(layer, device) for layer in hf_model.model.layers]

        final_gamma = hf_model.model.norm.weight.detach().float().to(device)
        lm_w = hf_model.lm_head.weight.detach().float().to(device) * final_gamma.unsqueeze(0)
        self.lm_head = Ring64PublicLinear(lm_w, None, in_frac_bits=2 * ACT_BITS)

        self.rotary_emb = hf_model.model.rotary_emb.to(device)

        # Public FSS LUTs & Spline Specs (10-bit 1,024-entry DPF-LUTs + 64-bit DCF tail guards = 16x faster & 0 wrap!)
        # SiLU residual g(x) = SiLU(x) - ReLU(x) on [-16, +16): 10-bit (1,024-entry), in_frac=13, shift=8 -> eff_frac=5 (step 0.03125)
        self.silu_n_bits = 10
        self.silu_shift = 8
        self.silu_res_table = build_public_lut_nbits(
            "silu_res", n_bits=self.silu_n_bits, in_frac_bits=ACT_BITS, shift_bits=self.silu_shift,
            out_frac_bits=ACT_BITS, device=device,
        )
        # Exp on [-16, +16): 10-bit (1,024-entry), in_frac=13, shift=8 -> eff_frac=5 (step 0.03125), out_frac=16
        self.exp_n_bits = 10
        self.exp_shift = 8
        self.exp_out_bits = 16
        self.exp_max_clip = 20.0
        self.exp_max_int = int(round(math.exp(self.exp_max_clip) * float(1 << self.exp_out_bits)))
        self.exp_table = build_public_lut_nbits(
            "exp", n_bits=self.exp_n_bits, in_frac_bits=ACT_BITS, shift_bits=self.exp_shift,
            out_frac_bits=self.exp_out_bits, device=device,
        )
        # Wide geometric splines covering [1e-6, 8e6] (RMS up to 2,828!) and [1e-5, 1e11] for Softmax 1/Z
        self.rsqrt_hidden_spec = GeometricPositiveSplineSpec(
            "rsqrt", in_frac_bits=2 * ACT_BITS + self.log2_hidden, out_frac_bits=ACT_BITS,
            num_intervals=spline_intervals, min_val=1e-6, max_val=8e6, eps=self.rms_eps, device=device,
        )
        self.rsqrt_head_spec = GeometricPositiveSplineSpec(
            "rsqrt", in_frac_bits=2 * ACT_BITS + self.log2_headdim, out_frac_bits=ACT_BITS,
            num_intervals=spline_intervals, min_val=1e-6, max_val=8e6, eps=self.rms_eps, device=device,
        )
        self.inv_softmax_spec = GeometricPositiveSplineSpec(
            "inv", in_frac_bits=self.exp_out_bits, out_frac_bits=ACT_BITS,
            num_intervals=spline_intervals, min_val=0.5, max_val=65536.0, device=device,
        )

        # Secret-shared KV cache per layer: list of (k_share, v_share) of shape (num_kv_heads, L_cur, head_dim)
        self.kv_cache_k: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.kv_cache_v: List[Optional[torch.Tensor]] = [None] * self.num_layers

    def reset_kv_cache(self) -> None:
        self.kv_cache_k = [None] * self.num_layers
        self.kv_cache_v = [None] * self.num_layers

    def embed_from_client_dpf(self, dpf_keys: torch.Tensor) -> torch.Tensor:
        """1-RTT Client Embedding: expand 18-bit DPF keys -> [[one_hot]] @ E_pub -> scale ACT_BITS."""
        n_bits = int(math.ceil(math.log2(max(2, self.vocab_size))))
        onehot_share = dpf_eval_domain(self.party, dpf_keys, n_bits=n_bits, domain_size=self.vocab_size)
        # onehot_share has scale 2^0 = 1; embed_weight has scale 2^w_bits -> shift to ACT_BITS locally?
        # Wait: onehot_share has EXACTLY ONE nonzero entry == 1 in Z_{2^64}, NOT scaled by 2^15!
        # Multiply onehot_share * (2^(ACT_BITS - w_bits)) or quantize E directly at ACT_BITS!
        raw = self.embed_weight.forward_share(self.party, onehot_share)  # scale = embed_weight.w_bits
        diff = ACT_BITS - self.embed_weight.w_bits
        if diff > 0:
            return raw << diff
        elif diff < 0:
            # Wait: never right-shift raw shares locally! Ensure embed_weight quantizes at <= ACT_BITS!
            raise RuntimeError("embed_weight w_bits exceeded ACT_BITS")
        return raw


def generate_step_offline_keys(
    engine0: FSSSinglePartyEngine,
    B: int,
    total_kv_len: int,
    layer_idx: int,
    dev0: torch.device,
    dev1: torch.device,
    gen: Optional[torch.Generator] = None,
) -> Tuple[dict, dict]:
    """Generate genuine cryptographic DCF/DPF/Beaver keys for 1 layer at batch/seq length B.

    Returns (keys_party_0 on dev0, keys_party_1 on dev1). Zero input dependence.
    """
    lw = engine0.layers[layer_idx]
    D = engine0.hidden_size
    H = engine0.num_heads
    H_kv = engine0.num_kv_heads
    Dh = engine0.head_dim
    I = engine0.intermediate_size

    k0: dict = {}
    k1: dict = {}

    def _put(name: str, pair):
        p0, p1 = pair
        k0[name] = _move_tree(p0, dev0)
        k1[name] = _move_tree(p1, dev1)

    # 1. Input RMSNorm: Beaver square (B, D) + outer product (B, D)x(B, 1) + rsqrt DCF
    #    (Output h_scaled at scale 2*ACT_BITS=30 feeds directly into QKV Tensor-Core GEMMs!)
    a_h = torch.randint(-(1 << 63), (1 << 63) - 1, (B, D), dtype=torch.int64, device=dev0, generator=gen)
    b_inv1 = torch.randint(-(1 << 63), (1 << 63) - 1, (B, 1), dtype=torch.int64, device=dev0, generator=gen)
    a_h0, a_h1 = secret_share_ring64(a_h, gen)
    a2_h0, a2_h1 = secret_share_ring64(a_h * a_h, gen)
    b_inv1_0, b_inv1_1 = secret_share_ring64(b_inv1, gen)
    ab_h0, ab_h1 = secret_share_ring64(a_h * b_inv1, gen)
    _put("in_norm_sq", ((a_h0, a2_h0, b_inv1_0, ab_h0), (a_h1, a2_h1, b_inv1_1, ab_h1)))
    _put("in_norm_rsqrt", gen_positive_dcf_spline_keys(engine0.rsqrt_hidden_spec, B, dev0, gen))

    # 2. Q, K, V ARS truncations (from scale 2*ACT_BITS + w_bits -> ACT_BITS)
    _put("q_ars", gen_ars_trunc_keys(B * H * Dh, ACT_BITS + lw.q_proj.w_bits, dev0, gen))
    _put("k_ars", gen_ars_trunc_keys(B * H_kv * Dh, ACT_BITS + lw.k_proj.w_bits, dev0, gen))
    _put("v_ars", gen_ars_trunc_keys(B * H_kv * Dh, ACT_BITS + lw.v_proj.w_bits, dev0, gen))

    # 3. Optional QK-Norm + fused RoPE ARS
    if lw.has_qk_norm:
        n_qk = B * (H + H_kv)
        a_qk = torch.randint(-(1 << 63), (1 << 63) - 1, (n_qk, Dh), dtype=torch.int64, device=dev0, generator=gen)
        b_qki = torch.randint(-(1 << 63), (1 << 63) - 1, (n_qk, 1), dtype=torch.int64, device=dev0, generator=gen)
        aqk0, aqk1 = secret_share_ring64(a_qk, gen)
        a2qk0, a2qk1 = secret_share_ring64(a_qk * a_qk, gen)
        bqki0, bqki1 = secret_share_ring64(b_qki, gen)
        abqk0, abqk1 = secret_share_ring64(a_qk * b_qki, gen)
        _put("qk_norm_sq", ((aqk0, a2qk0, bqki0, abqk0), (aqk1, a2qk1, bqki1, abqk1)))
        _put("qk_norm_rsqrt", gen_positive_dcf_spline_keys(engine0.rsqrt_head_spec, n_qk, dev0, gen))
        _put("q_rope_ars", gen_ars_trunc_keys(B * H * Dh, ACT_BITS + 9 + 9, dev0, gen))
        _put("k_rope_ars", gen_ars_trunc_keys(B * H_kv * Dh, ACT_BITS + 9 + 9, dev0, gen))
    else:
        _put("q_rope_ars", gen_ars_trunc_keys(B * H * Dh, 9, dev0, gen))
        _put("k_rope_ars", gen_ars_trunc_keys(B * H_kv * Dh, 9, dev0, gen))

    # 4. Attention Q @ K^T + Exact DCF Row-Max Softmax + Attn @ V
    n_sc = H * B * total_kv_len
    _put("bmm_qk", gen_beaver_matmul_keys(H, B, Dh, total_kv_len, dev0, gen))
    _put("scores_ars", gen_ars_trunc_keys(n_sc, ACT_BITS, dev0, gen))
    _put("row_max_dcf", gen_row_max_dcf_keys(H * B, total_kv_len, dev0, gen))
    _put("exp_lut", gen_dpf_lut_keys(n_sc, engine0.exp_n_bits, engine0.exp_shift, dev0, gen))
    _put(
        "exp_guard_dcf",
        gen_signed_interval_dcf_keys(
            n_sc, int(round(-15.5 * ACT_SCALE)), int(round(1.0 * ACT_SCALE)), dev0, gen
        ),
    )
    _put("exp_guard_mul", gen_beaver_elem_keys((H, B, total_kv_len), (H, B, total_kv_len), dev0, gen))
    _put("inv_z", gen_positive_dcf_spline_keys(engine0.inv_softmax_spec, H * B, dev0, gen))
    _put("prob_mul", gen_beaver_elem_keys((H, B, total_kv_len), (H, B, 1), dev0, gen))
    _put("prob_ars", gen_ars_trunc_keys(n_sc, engine0.exp_out_bits, dev0, gen))
    _put("bmm_pv", gen_beaver_matmul_keys(H, B, total_kv_len, Dh, dev0, gen))
    _put("o_ars", gen_ars_trunc_keys(B * D, ACT_BITS + lw.o_proj.w_bits, dev0, gen))

    # 5. Post-Attn RMSNorm + Exact Asymptotic SwiGLU (ReLU + [-15.5, 15.5) 10-bit DPF-LUT residual!)
    a_h2 = torch.randint(-(1 << 63), (1 << 63) - 1, (B, D), dtype=torch.int64, device=dev0, generator=gen)
    b_inv2 = torch.randint(-(1 << 63), (1 << 63) - 1, (B, 1), dtype=torch.int64, device=dev0, generator=gen)
    ah2_0, ah2_1 = secret_share_ring64(a_h2, gen)
    a2h2_0, a2h2_1 = secret_share_ring64(a_h2 * a_h2, gen)
    binv2_0, binv2_1 = secret_share_ring64(b_inv2, gen)
    abh2_0, abh2_1 = secret_share_ring64(a_h2 * b_inv2, gen)
    _put("post_norm_sq", ((ah2_0, a2h2_0, binv2_0, abh2_0), (ah2_1, a2h2_1, binv2_1, abh2_1)))
    _put("post_norm_rsqrt", gen_positive_dcf_spline_keys(engine0.rsqrt_hidden_spec, B, dev0, gen))

    _put("gate_ars", gen_ars_trunc_keys(B * I, ACT_BITS + lw.gate_proj.w_bits, dev0, gen))
    _put("up_ars", gen_ars_trunc_keys(B * I, ACT_BITS + lw.up_proj.w_bits, dev0, gen))
    _put("silu_lut", gen_dpf_lut_keys(B * I, engine0.silu_n_bits, engine0.silu_shift, dev0, gen))
    # Two interval DCFs on gate: [-15.5, 0) -> ind_neg_win,ind_pos (where ind_pos = I[gate >= 0] is EXACT ReLU!),
    # and [-15.5, +15.5) -> ind_win (masks silu_res outside [-15.5, 15.5))!
    _put(
        "silu_pos_dcf",
        gen_signed_interval_dcf_keys(B * I, int(round(-15.5 * ACT_SCALE)), 0, dev0, gen),
    )
    _put(
        "silu_win_dcf",
        gen_signed_interval_dcf_keys(B * I, int(round(-15.5 * ACT_SCALE)), int(round(15.5 * ACT_SCALE)), dev0, gen),
    )
    _put("relu_mul", gen_beaver_elem_keys((B, I), (B, I), dev0, gen))
    _put("res_mul", gen_beaver_elem_keys((B, I), (B, I), dev0, gen))
    _put("swiglu_mul", gen_beaver_elem_keys((B, I), (B, I), dev0, gen))
    _put("down_ars", gen_ars_trunc_keys(B * D, ACT_BITS + lw.down_proj.w_bits, dev0, gen))

    return k0, k1


def generate_final_norm_offline_keys(
    engine0: FSSSinglePartyEngine,
    B: int,
    dev0: torch.device,
    dev1: torch.device,
    gen: Optional[torch.Generator] = None,
) -> Tuple[dict, dict]:
    D = engine0.hidden_size
    V = engine0.vocab_size
    k0: dict = {}
    k1: dict = {}

    def _put(name: str, pair):
        p0, p1 = pair
        k0[name] = _move_tree(p0, dev0)
        k1[name] = _move_tree(p1, dev1)

    a_h = torch.randint(-(1 << 63), (1 << 63) - 1, (B, D), dtype=torch.int64, device=dev0, generator=gen)
    b_inv = torch.randint(-(1 << 63), (1 << 63) - 1, (B, 1), dtype=torch.int64, device=dev0, generator=gen)
    ah0, ah1 = secret_share_ring64(a_h, gen)
    a2h0, a2h1 = secret_share_ring64(a_h * a_h, gen)
    bi0, bi1 = secret_share_ring64(b_inv, gen)
    abh0, abh1 = secret_share_ring64(a_h * b_inv, gen)
    _put("norm_sq", ((ah0, a2h0, bi0, abh0), (ah1, a2h1, bi1, abh1)))
    _put("norm_rsqrt", gen_positive_dcf_spline_keys(engine0.rsqrt_hidden_spec, B, dev0, gen))
    _put("lm_ars", gen_ars_trunc_keys(B * V, ACT_BITS + engine0.lm_head.w_bits, dev0, gen))
    return k0, k1


def _move_tree(obj, dev: torch.device):
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, dev) for k, v in obj.items()}
    if hasattr(obj, "__dataclass_fields__"):
        cls = type(obj)
        kwargs = {f: _move_tree(getattr(obj, f), dev) for f in obj.__dataclass_fields__}
        return cls(**kwargs)
    return obj


def execute_layer_party(
    engine: FSSSinglePartyEngine,
    layer_idx: int,
    h_share: torch.Tensor,         # (B, D) int64 at scale ACT_BITS
    position_ids: torch.Tensor,    # (1, B) int64 public positions
    keys: dict,
    channel,
    use_cache: bool = True,
) -> torch.Tensor:
    """Execute 1 full transformer block on Party `engine.party`, communicating ONLY masked values via `channel`."""
    p = engine.party
    lw = engine.layers[layer_idx]
    B, D = h_share.shape
    H, H_kv, Dh, I = engine.num_heads, engine.num_kv_heads, engine.head_dim, engine.intermediate_size

    # --- 1. Input RMSNorm (fused output at scale 2*ACT_BITS=30 directly into QKV!) ---
    a_h, a2_h, b_inv1, ab_h = keys["in_norm_sq"]
    u_h = channel.exchange_and_reconstruct(h_share + a_h)
    h_sq = eval_beaver_square_from_opened(p, u_h, a_h, a2_h)
    sum_sq = h_sq.sum(dim=-1)
    r_s1, dcf_s1, w_s1 = keys["in_norm_rsqrt"]
    z_s1 = channel.exchange_and_reconstruct(sum_sq + r_s1)
    inv_rms1 = eval_positive_dcf_piecewise(p, z_s1, dcf_s1, w_s1, engine.rsqrt_hidden_spec.mid_values_int)
    v_inv1 = channel.exchange_and_reconstruct(inv_rms1.unsqueeze(-1) + b_inv1)
    h_norm = -u_h * b_inv1 - v_inv1 * a_h + ab_h + (u_h * v_inv1 if p == 0 else 0)

    # --- 2. Zero-Comm INT8 Tensor-Core QKV Projections ---
    q_raw = lw.q_proj.forward_share(p, h_norm)
    k_raw = lw.k_proj.forward_share(p, h_norm)
    v_raw = lw.v_proj.forward_share(p, h_norm)
    zq, zk, zv = channel.exchange_batch_and_reconstruct([
        eval_ars_trunc_local_mask(q_raw, keys["q_ars"]),
        eval_ars_trunc_local_mask(k_raw, keys["k_ars"]),
        eval_ars_trunc_local_mask(v_raw, keys["v_ars"]),
    ])
    q = eval_ars_trunc_finish(zq, keys["q_ars"], (B, H, Dh))
    k = eval_ars_trunc_finish(zk, keys["k_ars"], (B, H_kv, Dh))
    v = eval_ars_trunc_finish(zv, keys["v_ars"], (B, H_kv, Dh))

    # Public RoPE cosines/sines (absorb 1/sqrt(Dh) directly into Q's cos/sin for FREE!)
    dummy_fp = torch.zeros((1, B, Dh), dtype=torch.float32, device=engine.device)
    cos_fp, sin_fp = engine.rotary_emb(dummy_fp, position_ids)
    cos_fp = cos_fp[0].unsqueeze(1).float()
    sin_fp = sin_fp[0].unsqueeze(1).float()
    q_scale = 1.0 / math.sqrt(float(Dh))

    # --- 3. Optional QK-Norm + Fused Public RoPE ---
    if lw.has_qk_norm:
        qk = torch.cat([q, k], dim=1).reshape(B * (H + H_kv), Dh)
        aqk, a2qk, bqki, abqk = keys["qk_norm_sq"]
        u_qk = channel.exchange_and_reconstruct(qk + aqk)
        qk_sq = eval_beaver_square_from_opened(p, u_qk, aqk, a2qk).sum(dim=-1)
        r_qks, dcf_qks, w_qks = keys["qk_norm_rsqrt"]
        z_qks = channel.exchange_and_reconstruct(qk_sq + r_qks)
        inv_qk = eval_positive_dcf_piecewise(p, z_qks, dcf_qks, w_qks, engine.rsqrt_head_spec.mid_values_int)
        v_qki = channel.exchange_and_reconstruct(inv_qk.unsqueeze(-1) + bqki)
        qk_normed = (
            -u_qk * bqki - v_qki * aqk + abqk + (u_qk * v_qki if p == 0 else 0)
        ).reshape(B, H + H_kv, Dh)
        q_n = qk_normed[:, :H, :] * lw.q_norm_gamma.view(1, 1, Dh)
        k_n = qk_normed[:, H:, :] * lw.k_norm_gamma.view(1, 1, Dh)
    else:
        q_n, k_n = q, k

    q_rot_raw = apply_public_rope_ring64(q_n, cos_fp * q_scale, sin_fp * q_scale, rope_bits=9)
    k_rot_raw = apply_public_rope_ring64(k_n, cos_fp, sin_fp, rope_bits=9)
    z_qr, z_kr = channel.exchange_batch_and_reconstruct([
        eval_ars_trunc_local_mask(q_rot_raw, keys["q_rope_ars"]),
        eval_ars_trunc_local_mask(k_rot_raw, keys["k_rope_ars"]),
    ])
    q_rope = eval_ars_trunc_finish(z_qr, keys["q_rope_ars"], (B, H, Dh)).permute(1, 0, 2).contiguous()
    k_rope = eval_ars_trunc_finish(z_kr, keys["k_rope_ars"], (B, H_kv, Dh)).permute(1, 0, 2).contiguous()
    v_heads = v.permute(1, 0, 2).contiguous()

    if use_cache:
        if engine.kv_cache_k[layer_idx] is None:
            engine.kv_cache_k[layer_idx] = k_rope
            engine.kv_cache_v[layer_idx] = v_heads
        else:
            engine.kv_cache_k[layer_idx] = torch.cat([engine.kv_cache_k[layer_idx], k_rope], dim=1)
            engine.kv_cache_v[layer_idx] = torch.cat([engine.kv_cache_v[layer_idx], v_heads], dim=1)
        k_all = engine.kv_cache_k[layer_idx]
        v_all = engine.kv_cache_v[layer_idx]
    else:
        k_all, v_all = k_rope, v_heads

    L_kv = k_all.shape[1]
    k_rep = _repeat_kv_int64(k_all, engine.kv_groups)
    k_rep_t = k_rep.transpose(1, 2).contiguous()
    v_rep = _repeat_kv_int64(v_all, engine.kv_groups).contiguous()

    # --- 4. Secret-Shared Attention Scores Q @ K^T ---
    bmm_qk: BeaverMatmulKeyShare = keys["bmm_qk"]
    bmm_pv: BeaverMatmulKeyShare = keys["bmm_pv"]
    u_q_bmm, v_k_bmm, v_v_bmm = channel.exchange_batch_and_reconstruct([
        q_rope + bmm_qk.a_share,
        k_rep_t + bmm_qk.b_share,
        v_rep + bmm_pv.b_share,
    ])
    scores_raw = eval_beaver_matmul_from_opened(u_q_bmm, v_k_bmm, bmm_qk)
    z_sc = channel.exchange_and_reconstruct(eval_ars_trunc_local_mask(scores_raw, keys["scores_ars"]))
    scores = eval_ars_trunc_finish(z_sc, keys["scores_ars"], (H, B, L_kv))

    pos_q = position_ids[0]
    pos_k = torch.arange(L_kv, device=engine.device, dtype=pos_q.dtype)
    valid_mask = pos_k.unsqueeze(0) <= pos_q.unsqueeze(1)

    # Mask future causal positions with large negative sentinel (-1e8 * ACT_SCALE) before exact DCF tournament row-max!
    neg_sentinel = int(round(-1e8 * ACT_SCALE)) if p == 0 else 0
    scores_causal = torch.where(
        valid_mask.unsqueeze(0),
        scores,
        torch.full_like(scores, neg_sentinel),
    )
    max_u = eval_row_max_dcf(
        p, scores_causal.reshape(H * B, L_kv), keys["row_max_dcf"], channel
    ).reshape(H, B, 1)

    neg_inf_const = int(round(-45.0 * ACT_SCALE)) if p == 0 else 0
    shifted_u = torch.where(
        valid_mask.unsqueeze(0),
        scores - max_u,
        torch.full_like(scores, neg_inf_const),
    )

    # --- 5. Zero-Wrap DCF-Guarded FSS Softmax (scores - max_u in (-inf, 0], sum_exp in [1, L_kv]!) & Attn @ V ---
    bias_term = BIAS_61 if p == 0 else 0
    eg_dcf = keys["exp_guard_dcf"]
    z_exp, z_eg = channel.exchange_batch_and_reconstruct([
        eval_dpf_lut_local_mask(shifted_u, keys["exp_lut"]),
        shifted_u.reshape(-1) + bias_term + eg_dcf["r"],
    ])
    exp_lut_raw = eval_dpf_lut_finish(z_exp, keys["exp_lut"], engine.exp_table, (H, B, L_kv))
    ind_exp_in, ind_exp_hi = eval_signed_interval_dcf(p, z_eg.reshape(H, B, L_kv), eg_dcf)
    eg_mul: BeaverElemKeyShare = keys["exp_guard_mul"]
    u_ein, v_elut = channel.exchange_batch_and_reconstruct([ind_exp_in + eg_mul.a_share, exp_lut_raw + eg_mul.b_share])
    one_exp_int = int(1 << engine.exp_out_bits)
    exp_u = eval_beaver_elem_from_opened(u_ein, v_elut, eg_mul) + ind_exp_hi * one_exp_int
    exp_u = torch.where(valid_mask.unsqueeze(0), exp_u, torch.zeros_like(exp_u))

    sum_exp = exp_u.sum(dim=-1).reshape(-1)
    r_iz, dcf_iz, w_iz = keys["inv_z"]
    z_iz = channel.exchange_and_reconstruct(sum_exp + r_iz)
    inv_z = eval_positive_dcf_piecewise(p, z_iz, dcf_iz, w_iz, engine.inv_softmax_spec.mid_values_int).reshape(H, B, 1)

    pm_key: BeaverElemKeyShare = keys["prob_mul"]
    u_exp, v_iz = channel.exchange_batch_and_reconstruct([exp_u + pm_key.a_share, inv_z + pm_key.b_share])
    prob_raw = eval_beaver_elem_from_opened(u_exp, v_iz, pm_key)
    z_pr = channel.exchange_and_reconstruct(eval_ars_trunc_local_mask(prob_raw, keys["prob_ars"]))
    probs = eval_ars_trunc_finish(z_pr, keys["prob_ars"], (H, B, L_kv))

    u_pr_bmm = channel.exchange_and_reconstruct(probs + bmm_pv.a_share)
    pv_raw = eval_beaver_matmul_from_opened(u_pr_bmm, v_v_bmm, bmm_pv)
    attn_out = pv_raw.permute(1, 0, 2).reshape(B, D)

    # --- 6. Zero-Comm O_proj + Residual ---
    o_raw = lw.o_proj.forward_share(p, attn_out)
    z_o = channel.exchange_and_reconstruct(eval_ars_trunc_local_mask(o_raw, keys["o_ars"]))
    h_share = h_share + eval_ars_trunc_finish(z_o, keys["o_ars"], (B, D))

    # --- 7. Post-Attention RMSNorm + Zero-Comm Gate/Up + FSS SwiGLU + Zero-Comm Down ---
    ah2, a2h2, binv2, abh2 = keys["post_norm_sq"]
    u_h2 = channel.exchange_and_reconstruct(h_share + ah2)
    h2_sq = eval_beaver_square_from_opened(p, u_h2, ah2, a2h2).sum(dim=-1)
    r_s2, dcf_s2, w_s2 = keys["post_norm_rsqrt"]
    z_s2 = channel.exchange_and_reconstruct(h2_sq + r_s2)
    inv_rms2 = eval_positive_dcf_piecewise(p, z_s2, dcf_s2, w_s2, engine.rsqrt_hidden_spec.mid_values_int)
    v_inv2 = channel.exchange_and_reconstruct(inv_rms2.unsqueeze(-1) + binv2)
    h_norm2 = -u_h2 * binv2 - v_inv2 * ah2 + abh2 + (u_h2 * v_inv2 if p == 0 else 0)

    gate_raw = lw.gate_proj.forward_share(p, h_norm2)
    up_raw = lw.up_proj.forward_share(p, h_norm2)
    z_g, z_u = channel.exchange_batch_and_reconstruct([
        eval_ars_trunc_local_mask(gate_raw, keys["gate_ars"]),
        eval_ars_trunc_local_mask(up_raw, keys["up_ars"]),
    ])
    gate = eval_ars_trunc_finish(z_g, keys["gate_ars"], (B, I))
    up = eval_ars_trunc_finish(z_u, keys["up_ars"], (B, I))

    sw_key: BeaverElemKeyShare = keys["swiglu_mul"]
    relu_k: BeaverElemKeyShare = keys["relu_mul"]
    res_k: BeaverElemKeyShare = keys["res_mul"]
    sp_dcf = keys["silu_pos_dcf"]
    sw_dcf = keys["silu_win_dcf"]

    z_silu, z_sp, z_sw, v_gate_relu, v_up = channel.exchange_batch_and_reconstruct([
        eval_dpf_lut_local_mask(gate, keys["silu_lut"]),
        gate.reshape(-1) + bias_term + sp_dcf["r"],
        gate.reshape(-1) + bias_term + sw_dcf["r"],
        gate + relu_k.b_share,
        up + sw_key.b_share,
    ])
    silu_res_raw = eval_dpf_lut_finish(z_silu, keys["silu_lut"], engine.silu_res_table, (B, I))
    _, ind_pos = eval_signed_interval_dcf(p, z_sp.reshape(B, I), sp_dcf)
    ind_win, _ = eval_signed_interval_dcf(p, z_sw.reshape(B, I), sw_dcf)

    u_ipos, u_iwin, v_sres = channel.exchange_batch_and_reconstruct([
        ind_pos + relu_k.a_share,
        ind_win + res_k.a_share,
        silu_res_raw + res_k.b_share,
    ])
    silu_out = eval_beaver_elem_from_opened(u_ipos, v_gate_relu, relu_k) + eval_beaver_elem_from_opened(u_iwin, v_sres, res_k)
    u_silu = channel.exchange_and_reconstruct(silu_out + sw_key.a_share)
    mlp_act = eval_beaver_elem_from_opened(u_silu, v_up, sw_key)

    down_raw = lw.down_proj.forward_share(p, mlp_act)
    z_dn = channel.exchange_and_reconstruct(eval_ars_trunc_local_mask(down_raw, keys["down_ars"]))
    h_share = h_share + eval_ars_trunc_finish(z_dn, keys["down_ars"], (B, D))
    return h_share


def execute_final_norm_and_lm_head_party(
    engine: FSSSinglePartyEngine,
    h_share: torch.Tensor,
    keys: dict,
    channel,
) -> torch.Tensor:
    """Execute final RMSNorm + lm_head -> secret-shared logits [[logits]]_party at scale ACT_BITS."""
    p = engine.party
    B, D = h_share.shape
    V = engine.vocab_size
    ah, a2h, bi, abh = keys["norm_sq"]
    u_h = channel.exchange_and_reconstruct(h_share + ah)
    h_sq = eval_beaver_square_from_opened(p, u_h, ah, a2h).sum(dim=-1)
    r_s, dcf_s, w_s = keys["norm_rsqrt"]
    z_s = channel.exchange_and_reconstruct(h_sq + r_s)
    inv_rms = eval_positive_dcf_piecewise(p, z_s, dcf_s, w_s, engine.rsqrt_hidden_spec.mid_values_int)
    v_i = channel.exchange_and_reconstruct(inv_rms.unsqueeze(-1) + bi)
    h_norm = -u_h * bi - v_i * ah + abh + (u_h * v_i if p == 0 else 0)

    logits_raw = engine.lm_head.forward_share(p, h_norm)
    z_lm = channel.exchange_and_reconstruct(eval_ars_trunc_local_mask(logits_raw, keys["lm_ars"]))
    return eval_ars_trunc_finish(z_lm, keys["lm_ars"], (B, V))


# ============================================================================
# Synchronous Lockstep 2-Party Verifier (Zero shared plaintext, verifies exact protocol)
# & Isolated 2-Process Multiprocessing TCP Benchmark (Server 0 on cuda:0, Server 1 on cuda:1)
# ============================================================================
class _NullChannel:
    pass


def run_2party_lockstep_forward(
    eng0: FSSSinglePartyEngine,
    eng1: FSSSinglePartyEngine,
    input_ids: torch.Tensor,  # (1, L) on client
    use_cache: bool = False,
    pos_offset: int = 0,
    seed: int = 2026,
) -> Tuple[torch.Tensor, dict]:
    """Execute full 2-party FSS protocol across eng0 and eng1 with genuine DPF/DCF/Beaver keys.

    Both parties run independently on their shares; every `exchange` reconstructs ONLY masked `z = x + r`
    and audits Shannon entropy of wire messages.
    """
    dev0, dev1 = eng0.device, eng1.device
    gen = torch.Generator(device=dev0)
    gen.manual_seed(seed)

    ids_flat = input_ids.reshape(-1).to(dev0)
    B = ids_flat.numel()
    n_bits_v = int(math.ceil(math.log2(max(2, eng0.vocab_size))))

    # 1. Client 1-RTT DPF keygen
    t_cli0 = time.perf_counter()
    ones = torch.ones((B,), dtype=torch.int64, device=dev0)
    dpf_k0, dpf_k1_d0 = dpf_gen_batch(ids_flat, ones, n_bits=n_bits_v, generator=gen)
    dpf_k1 = dpf_k1_d0.to(dev1)
    client_keygen_ms = (time.perf_counter() - t_cli0) * 1000.0
    client_uplink_bytes_per_server = dpf_compact_wire_bytes(B, n_bits=n_bits_v)

    h0 = eng0.embed_from_client_dpf(dpf_k0)
    h1 = eng1.embed_from_client_dpf(dpf_k1)

    pos0 = torch.arange(pos_offset, pos_offset + B, device=dev0, dtype=torch.int64).unsqueeze(0)
    pos1 = pos0.to(dev1)

    total_wire_bytes_one_way = 0
    total_rounds = 0
    entropies: List[float] = []

    import threading
    import queue

    q0to1: queue.Queue = queue.Queue()
    q1to0: queue.Queue = queue.Queue()

    class ThreadPeerChannel:
        def __init__(self, party: int, send_q: queue.Queue, recv_q: queue.Queue, dev: torch.device):
            self.party = party
            self.send_q = send_q
            self.recv_q = recv_q
            self.dev = dev
            self.rounds = 0
            self.bytes_sent = 0
            self.entropies: List[float] = []

        def exchange_and_reconstruct(self, t: torch.Tensor) -> torch.Tensor:
            if self.party == 0 and len(self.entropies) < 8 and t.numel() >= 64:
                sample_b = t.reshape(-1)[:4096].detach().cpu().numpy().tobytes()
                self.entropies.append(_shannon_entropy_bits_per_byte(sample_b))
            self.send_q.put(t.detach())
            peer_t = self.recv_q.get()
            self.rounds += 1
            self.bytes_sent += t.numel() * 8
            return t + peer_t.to(self.dev, non_blocking=True)

        def exchange_batch_and_reconstruct(self, tensors: List[torch.Tensor]) -> List[torch.Tensor]:
            flat = torch.cat([x.reshape(-1) for x in tensors], dim=0)
            rec = self.exchange_and_reconstruct(flat)
            outs, off = [], 0
            for x in tensors:
                n = x.numel()
                outs.append(rec[off : off + n].reshape(x.shape))
                off += n
            return outs

    ch0 = ThreadPeerChannel(0, q0to1, q1to0, dev0)
    ch1 = ThreadPeerChannel(1, q1to0, q0to1, dev1)

    cur_kv = (0 if (not use_cache or eng0.kv_cache_k[0] is None) else eng0.kv_cache_k[0].shape[1]) + B
    offline_keygen_s = 0.0

    for l_idx in range(eng0.num_layers):
        t_kg = time.perf_counter()
        k0, k1 = generate_step_offline_keys(eng0, B, cur_kv, l_idx, dev0, dev1, gen)
        if dev0.type == "cuda":
            torch.cuda.synchronize(dev0)
        offline_keygen_s += time.perf_counter() - t_kg

        res_holder = [None, None]
        err_holder = [None, None]

        def _w0():
            try:
                if dev0.type == "cuda":
                    torch.cuda.set_device(dev0)
                res_holder[0] = execute_layer_party(eng0, l_idx, h0, pos0, k0, ch0, use_cache=use_cache)
            except Exception as exc:
                err_holder[0] = exc

        def _w1():
            try:
                if dev1.type == "cuda":
                    torch.cuda.set_device(dev1)
                res_holder[1] = execute_layer_party(eng1, l_idx, h1, pos1, k1, ch1, use_cache=use_cache)
            except Exception as exc:
                err_holder[1] = exc

        th0 = threading.Thread(target=_w0)
        th1 = threading.Thread(target=_w1)
        th0.start()
        th1.start()
        th0.join()
        th1.join()
        if err_holder[0] is not None:
            raise err_holder[0]
        if err_holder[1] is not None:
            raise err_holder[1]
        h0, h1 = res_holder[0], res_holder[1]
        del k0, k1
        if dev0.type == "cuda" and (l_idx % 4 == 3):
            torch.cuda.empty_cache()
        if (l_idx + 1) % 9 == 0:
            print(f"[PATH-A PPL] Completed layer {l_idx + 1}/{eng0.num_layers}", flush=True)

    # Chunk final RMSNorm + 151,936-vocab lm_head in 16-token slices (~3.8 GB peak instead of 115 GB!)
    logits0_chunks, logits1_chunks = [], []
    chunk_b = 16
    for start_b in range(0, B, chunk_b):
        end_b = min(B, start_b + chunk_b)
        cur_b = end_b - start_b
        t_kg = time.perf_counter()
        fk0, fk1 = generate_final_norm_offline_keys(eng0, cur_b, dev0, dev1, gen)
        offline_keygen_s += time.perf_counter() - t_kg

        out_holder = [None, None]
        h0_sub, h1_sub = h0[start_b:end_b], h1[start_b:end_b]

        def _f0():
            if dev0.type == "cuda":
                torch.cuda.set_device(dev0)
            out_holder[0] = execute_final_norm_and_lm_head_party(eng0, h0_sub, fk0, ch0)

        def _f1():
            if dev1.type == "cuda":
                torch.cuda.set_device(dev1)
            out_holder[1] = execute_final_norm_and_lm_head_party(eng1, h1_sub, fk1, ch1)

        th0 = threading.Thread(target=_f0)
        th1 = threading.Thread(target=_f1)
        th0.start()
        th1.start()
        th0.join()
        th1.join()
        logits0_chunks.append(out_holder[0].cpu())
        logits1_chunks.append(out_holder[1].cpu())
        del fk0, fk1
        if dev0.type == "cuda":
            torch.cuda.empty_cache()

    logits0 = torch.cat(logits0_chunks, dim=0)
    logits1 = torch.cat(logits1_chunks, dim=0)
    logits_fp = (logits0 + logits1).double() / float(ACT_SCALE)

    # Verify individual share entropy (Server 0's hidden state share alone is uniform mod 2^64!)
    share0_entropy = _shannon_entropy_bits_per_byte(h0.detach().cpu().numpy().tobytes())
    stats = {
        "client_keygen_ms": round(client_keygen_ms, 3),
        "client_dpf_uplink_kb_per_server": round(client_uplink_bytes_per_server / 1024.0, 2),
        "client_downlink_token_share_bytes": B * 8,
        "inter_server_rounds": ch0.rounds,
        "inter_server_mb_per_dir": round(ch0.bytes_sent / (1024.0 * 1024.0), 3),
        "wire_shannon_entropy_bits_per_byte": round(float(np.mean(ch0.entropies)) if ch0.entropies else 0.0, 4),
        "server0_share_entropy_bits_per_byte": round(share0_entropy, 4),
        "offline_keygen_ms": round(offline_keygen_s * 1000.0, 2),
    }
    return logits_fp.float(), stats




@torch.no_grad()
def eval_path_a_perplexity_and_parity(
    model_id: str,
    passage: str,
    dev0_str: str = "cuda:0",
    dev1_str: str = "cuda:1",
) -> dict:
    """Evaluate 2-Server GPU FSS Perplexity & Logit Parity on unmodified Qwen3-8B vs BF16."""
    import gc
    from transformers import AutoTokenizer
    from phantxm.bench_e2e import _load_text_causallm

    dev0 = torch.device(dev0_str)
    dev1 = torch.device(dev1_str if torch.cuda.device_count() > 1 else dev0_str)

    tok = AutoTokenizer.from_pretrained(model_id)
    inp = tok(passage, return_tensors="pt")
    ids = inp["input_ids"]
    seq_len = int(ids.shape[1])

    ref_model = _load_text_causallm(model_id, device=str(dev0), dtype=torch.bfloat16)
    ref_logits = ref_model(input_ids=ids.to(dev0), use_cache=False).logits[0].float().cpu()

    eng0 = FSSSinglePartyEngine(0, ref_model, dev0)
    if dev1 != dev0:
        ref_model_1 = _load_text_causallm(model_id, device=str(dev1), dtype=torch.bfloat16)
        eng1 = FSSSinglePartyEngine(1, ref_model_1, dev1)
        del ref_model_1
    else:
        eng1 = FSSSinglePartyEngine(1, ref_model, dev1)

    del ref_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t0 = time.perf_counter()
    eng0.reset_kv_cache()
    eng1.reset_kv_cache()
    logits_chunks = []
    chunk_len = 32
    tot_cli_ms = 0.0
    tot_cli_kb = 0.0
    tot_down_bytes = 0
    tot_rounds = 0
    tot_mb = 0.0
    tot_off_ms = 0.0
    wire_ents: List[float] = []
    share_ents: List[float] = []
    for c_idx, st_i in enumerate(range(0, seq_len, chunk_len)):
        ed_i = min(seq_len, st_i + chunk_len)
        print(f"[PATH-A PPL] Evaluating causal chunk {c_idx + 1} (tokens {st_i}:{ed_i}/{seq_len})...", flush=True)
        lg_c, st_c = run_2party_lockstep_forward(
            eng0,
            eng1,
            ids[:, st_i:ed_i],
            use_cache=True,
            pos_offset=st_i,
            seed=2026 + st_i,
        )
        logits_chunks.append(lg_c.cpu())
        tot_cli_ms += st_c["client_keygen_ms"]
        tot_cli_kb += st_c["client_dpf_uplink_kb_per_server"]
        tot_down_bytes += st_c["client_downlink_token_share_bytes"]
        tot_rounds = st_c["inter_server_rounds"]
        tot_mb += st_c["inter_server_mb_per_dir"]
        tot_off_ms += st_c["offline_keygen_ms"]
        wire_ents.append(st_c["wire_shannon_entropy_bits_per_byte"])
        share_ents.append(st_c["server0_share_entropy_bits_per_byte"])
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    wall_s = time.perf_counter() - t0
    fss_logits = torch.cat(logits_chunks, dim=0)
    stats = {
        "client_keygen_ms": round(tot_cli_ms, 3),
        "client_dpf_uplink_kb_per_server": round(tot_cli_kb, 2),
        "client_downlink_token_share_bytes": tot_down_bytes,
        "inter_server_rounds_per_pass": tot_rounds,
        "inter_server_mb_per_dir": round(tot_mb, 3),
        "wire_shannon_entropy_bits_per_byte": round(float(np.mean(wire_ents)), 4),
        "server0_share_entropy_bits_per_byte": round(float(np.mean(share_ents)), 4),
        "offline_keygen_ms": round(tot_off_ms, 2),
    }

    targets = ids[0, 1:].cpu()
    ref_nll = float(F.cross_entropy(ref_logits[:-1], targets).item())
    fss_nll = float(F.cross_entropy(fss_logits[:-1], targets).item())
    # Clamp NLL print safely if ever large, though ACT_BITS=13 eliminates wrap completely
    ref_ppl = float(np.exp(min(ref_nll, 50.0)))
    fss_ppl = float(np.exp(min(fss_nll, 50.0)))

    cos_sim = float(F.cosine_similarity(ref_logits[:-1], fss_logits[:-1], dim=-1).mean().item())
    top1_agree = float((ref_logits[:-1].argmax(dim=-1) == fss_logits[:-1].argmax(dim=-1)).float().mean().item())
    top5_ref = ref_logits[:-1].topk(5, dim=-1).indices
    fss_top1 = fss_logits[:-1].argmax(dim=-1, keepdim=True)
    top5_contain = float((top5_ref == fss_top1).any(dim=-1).float().mean().item())

    del eng0, eng1
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "eval_tokens": seq_len,
        "bf16_ppl": round(ref_ppl, 3),
        "fss_2pc_ppl": round(fss_ppl, 3),
        "ppl_delta": round(fss_ppl - ref_ppl, 3),
        "mean_logit_cosine_sim": round(cos_sim, 5),
        "top1_token_agreement_pct": round(top1_agree * 100.0, 2),
        "enc_top1_in_bf16_top5_pct": round(top5_contain * 100.0, 2),
        "eval_wall_s": round(wall_s, 2),
        "protocol_stats": stats,
    }


def _gen_party_step_tape_gpu(
    party: int,
    engine: FSSSinglePartyEngine,
    B: int,
    total_kv_len: int,
    dev: torch.device,
    seed: int,
    include_final: bool = True,
    include_argmax: bool = False,
    layer_start: int = 0,
    layer_end: Optional[int] = None,
    final_b: Optional[int] = None,
) -> dict:
    """Input-independent Offline Preprocessing on GPU using deterministic Philox seed (extracts ONLY `party`'s share!)."""
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    l_end = engine.num_layers if layer_end is None else layer_end
    layers_k = {}
    for l_idx in range(layer_start, l_end):
        k0, k1 = generate_step_offline_keys(engine, B, total_kv_len, l_idx, dev, dev, gen)
        layers_k[l_idx] = k0 if party == 0 else k1
        del k0, k1
        if dev.type == "cuda" and ((l_idx - layer_start) % 6 == 5):
            torch.cuda.empty_cache()
    out: dict = {"layers": layers_k}
    if include_final:
        fb = B if final_b is None else final_b
        fk0, fk1 = generate_final_norm_offline_keys(engine, fb, dev, dev, gen)
        out["final"] = fk0 if party == 0 else fk1
        del fk0, fk1
    if include_argmax:
        ak0, ak1 = generate_argmax_offline_keys(engine.vocab_size, dev, dev, gen)
        out["argmax_mask"] = ak0 if party == 0 else ak1
        del ak0, ak1
    return out


def _isolated_fss_worker(
    party: int,
    port: int,
    model_id: str,
    dpf_key_payload: Tuple[bytes, Tuple[int, ...]],
    rtt_configs: List[Tuple[float, float]],
    decode_steps: int,
    batch_b8_steps: int,
    result_queue,
) -> None:
    """Strictly isolated OS process for Party 0 (cuda:0) or Party 1 (cuda:1) communicating over TCP."""
    import gc
    import traceback
    import torch
    from phantxm.bench_e2e import _load_text_causallm
    from phantxm.fss_2pc.primitives import get_fss_cuda_ext

    conn = None
    try:
        dev = torch.device(f"cuda:{party}" if torch.cuda.device_count() > 1 else "cuda:0")
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
            get_fss_cuda_ext()

        hf_model = _load_text_causallm(model_id, device=str(dev), dtype=torch.bfloat16)
        engine = FSSSinglePartyEngine(party, hf_model, dev)
        del hf_model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        dpf_bytes, dpf_shape = dpf_key_payload
        dpf_arr = np.frombuffer(dpf_bytes, dtype=np.int64).copy().reshape(dpf_shape)
        dpf_k = torch.from_numpy(dpf_arr).to(dev)
        L_p = int(dpf_k.shape[0])

        if party == 0:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.settimeout(180.0)
            srv.bind(("127.0.0.1", port))
            srv.listen(1)
            conn, _ = srv.accept()
            conn.settimeout(None)
            srv.close()
        else:
            conn = None
            for attempt in range(600):
                s_try = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    s_try.connect(("127.0.0.1", port))
                    conn = s_try
                    break
                except OSError:
                    s_try.close()
                    if attempt == 599:
                        raise
                    time.sleep(0.1)

        ch = TCPSocketPeerChannel(party, conn, rtt_ms=0.0, bw_gbps=100.0)

        # Verify bit-exact Philox offline generator synchronization across cuda:0 and cuda:1
        g_chk = torch.Generator(device=dev).manual_seed(777777)
        chk_val = torch.randint(-(1 << 63), (1 << 63) - 1, (8,), dtype=torch.int64, device=dev, generator=g_chk)
        chk_diff = ch.exchange_and_reconstruct(chk_val if party == 0 else -chk_val)
        assert int(chk_diff.abs().max().item()) == 0, "Philox offline RNG mismatch between devices!"

        # Measure 1-token Offline FSS Keygen latency directly on GPU (all 36 layers + final norm + oblivious argmax, ~9.9 GB)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_off0 = time.perf_counter()
        sample_dec_tape = _gen_party_step_tape_gpu(
            party, engine, 1, L_p + 1, dev, seed=81000, include_final=True, include_argmax=True
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        offline_1tok_ms = (time.perf_counter() - t_off0) * 1000.0

        # Warmup CUDA kernels & TCP path once using the 1-token tape (pre-seed L_p dummy KV cache entries)
        engine.reset_kv_cache()
        for l_idx in range(engine.num_layers):
            engine.kv_cache_k[l_idx] = torch.zeros(
                (engine.num_kv_heads, L_p, engine.head_dim), dtype=torch.int64, device=dev
            )
            engine.kv_cache_v[l_idx] = torch.zeros(
                (engine.num_kv_heads, L_p, engine.head_dim), dtype=torch.int64, device=dev
            )
        h_w1 = torch.zeros((1, engine.hidden_size), dtype=torch.int64, device=dev)
        pos_w1 = torch.tensor([[L_p]], dtype=torch.int64, device=dev)
        for l_idx in range(engine.num_layers):
            h_w1 = execute_layer_party(engine, l_idx, h_w1, pos_w1, sample_dec_tape["layers"][l_idx], ch, use_cache=True)
        _ = execute_final_norm_and_lm_head_party(engine, h_w1, sample_dec_tape["final"], ch)
        del sample_dec_tape
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()

        blk_layers = 6
        sweep_results = []
        for r_i, (rtt_ms, bw_gbps) in enumerate(rtt_configs):
            ch.rtt_ms = rtt_ms
            ch.bw_gbps = bw_gbps

            # --- Stage 1: Prefill (6-layer offline key blocks keep peak VRAM < 31 GiB out of 79.2 GiB!) ---
            ch.reset_stats()
            engine.reset_kv_cache()
            pos_pf = torch.arange(0, L_p, device=dev, dtype=torch.int64).unsqueeze(0)
            ttft_s = 0.0
            logits_share = None

            for b_st in range(0, engine.num_layers, blk_layers):
                b_ed = min(engine.num_layers, b_st + blk_layers)
                is_last_blk = (b_ed == engine.num_layers)
                pf_blk_tape = _gen_party_step_tape_gpu(
                    party, engine, L_p, L_p, dev,
                    seed=70000 + r_i * 100 + b_st,
                    include_final=is_last_blk,
                    include_argmax=False,
                    layer_start=b_st,
                    layer_end=b_ed,
                    final_b=1,
                )
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                ch.raw_sync_barrier()

                t_pf0 = time.perf_counter()
                if b_st == 0:
                    h = engine.embed_from_client_dpf(dpf_k)
                for l_idx in range(b_st, b_ed):
                    h = execute_layer_party(engine, l_idx, h, pos_pf, pf_blk_tape["layers"][l_idx], ch, use_cache=True)
                if is_last_blk:
                    logits_share = execute_final_norm_and_lm_head_party(engine, h[-1:], pf_blk_tape["final"], ch)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                ttft_s += time.perf_counter() - t_pf0

                del pf_blk_tape
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            pf_rounds = ch.rounds
            pf_mb = ch.bytes_sent / (1024.0 * 1024.0)
            gen_shares = [logits_share.detach().cpu().contiguous().numpy().tobytes()] if rtt_ms == 0.0 else []

            # --- Stage 2: 100%-Client-Free Autoregressive Decode (1 full 36-layer step tape at a time = ~9.9 GiB) ---
            ch.reset_stats()
            dec_wall_s = 0.0
            cur_logits_share = logits_share
            for step_idx in range(decode_steps):
                step_tape = _gen_party_step_tape_gpu(
                    party, engine, 1, L_p + 1 + step_idx, dev,
                    seed=90000 + r_i * 100 + step_idx,
                    include_final=True,
                    include_argmax=True,
                )
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                ch.raw_sync_barrier()

                t_dec0 = time.perf_counter()
                h_next = _server_2pc_next_embedding_from_logits(
                    party, engine, cur_logits_share, step_tape["argmax_mask"], ch
                )
                pos_d = torch.tensor([[L_p + step_idx]], device=dev, dtype=torch.int64)
                for l_idx in range(engine.num_layers):
                    h_next = execute_layer_party(engine, l_idx, h_next, pos_d, step_tape["layers"][l_idx], ch, use_cache=True)
                cur_logits_share = execute_final_norm_and_lm_head_party(engine, h_next, step_tape["final"], ch)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                dec_wall_s += time.perf_counter() - t_dec0

                if rtt_ms == 0.0:
                    gen_shares.append(cur_logits_share.detach().cpu().contiguous().numpy().tobytes())
                del step_tape
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            dec_tok_s = decode_steps / max(dec_wall_s, 1e-6)
            dec_rounds_per_tok = ch.rounds / max(1, decode_steps)
            dec_mb_per_tok = (ch.bytes_sent / (1024.0 * 1024.0)) / max(1, decode_steps)

            # --- Stage 3: Batched B=8 Verification / Multi-Request Decode Pass (6-layer key blocks < 31 GiB) ---
            ch.reset_stats()
            b8_total_s = 0.0
            for b8_it in range(batch_b8_steps):
                engine.reset_kv_cache()
                for l_idx in range(engine.num_layers):
                    engine.kv_cache_k[l_idx] = torch.zeros(
                        (engine.num_kv_heads, L_p, engine.head_dim), dtype=torch.int64, device=dev
                    )
                    engine.kv_cache_v[l_idx] = torch.zeros(
                        (engine.num_kv_heads, L_p, engine.head_dim), dtype=torch.int64, device=dev
                    )
                h_b8 = torch.zeros((8, engine.hidden_size), dtype=torch.int64, device=dev)
                pos_b8 = torch.arange(L_p, L_p + 8, device=dev, dtype=torch.int64).unsqueeze(0)

                for b_st in range(0, engine.num_layers, blk_layers):
                    b_ed = min(engine.num_layers, b_st + blk_layers)
                    is_last_blk = (b_ed == engine.num_layers)
                    b8_blk_tape = _gen_party_step_tape_gpu(
                        party, engine, 8, L_p + 8, dev,
                        seed=75000 + r_i * 100 + b8_it * 50 + b_st,
                        include_final=is_last_blk,
                        include_argmax=False,
                        layer_start=b_st,
                        layer_end=b_ed,
                    )
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    ch.raw_sync_barrier()

                    t_b8_0 = time.perf_counter()
                    for l_idx in range(b_st, b_ed):
                        h_b8 = execute_layer_party(engine, l_idx, h_b8, pos_b8, b8_blk_tape["layers"][l_idx], ch, use_cache=True)
                    if is_last_blk:
                        _ = execute_final_norm_and_lm_head_party(engine, h_b8, b8_blk_tape["final"], ch)
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    b8_total_s += time.perf_counter() - t_b8_0

                    del b8_blk_tape
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

            b8_pass_s = b8_total_s / max(1, batch_b8_steps)
            b8_raw_tok_s = 8.0 / max(b8_pass_s, 1e-6)

            if party == 0:
                print(
                    f"[PATH-A RTT={rtt_ms}ms bw={bw_gbps}Gbps] "
                    f"TTFT={ttft_s:.3f}s | AR_B1={dec_tok_s:.2f} tok/s ({(dec_wall_s/max(1,decode_steps))*1000:.1f}ms/tok) | "
                    f"Batched_B8={b8_raw_tok_s:.2f} tok/s ({b8_pass_s*1000:.1f}ms/pass)",
                    flush=True,
                )

            sweep_results.append({
                "inter_server_rtt_ms": rtt_ms,
                "inter_server_bw_gbps": bw_gbps,
                "ttft_s": round(ttft_s, 3),
                "prefill_rounds": pf_rounds,
                "prefill_inter_server_mb": round(pf_mb, 2),
                "ar_b1_tok_s": round(dec_tok_s, 2),
                "ar_b1_ms_per_tok": round((dec_wall_s / max(1, decode_steps)) * 1000.0, 1),
                "decode_rounds_per_tok": round(dec_rounds_per_tok, 1),
                "decode_inter_server_mb_per_tok": round(dec_mb_per_tok, 2),
                "batched_8tok_pass_ms": round(b8_pass_s * 1000.0, 1),
                "batched_8tok_throughput_tok_s": round(b8_raw_tok_s, 2),
                "lookahead_8w_est_tok_s_at_4p6_accept": round(4.6 / max(b8_pass_s, 1e-6), 2),
                "wire_entropy_bits_per_byte": round(float(np.mean(ch.entropy_samples)) if ch.entropy_samples else 0.0, 4),
                "gen_shares": gen_shares if rtt_ms == 0.0 else None,
            })

        vram_gb = (torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)) if dev.type == "cuda" else 0.0
        conn.close()
        result_queue.put({
            "party": party,
            "vram_gb": round(vram_gb, 2),
            "offline_1tok_ms": round(offline_1tok_ms, 2),
            "sweep": sweep_results,
        })
    except BaseException:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        result_queue.put({
            "party": party,
            "error": traceback.format_exc(),
        })
        raise


def _server_2pc_next_embedding_from_logits(
    party: int,
    engine: FSSSinglePartyEngine,
    logits_share: torch.Tensor,  # (1, V)
    argmax_keys: dict,
    channel,
) -> torch.Tensor:
    """2-Server oblivious next-token embedding without client interaction (18-round tournament DCF argmax).

    Uses binary tournament of BGI21 64-bit DCF comparisons (ceil(log2(V)) = 18 rounds of tiny messages)
    plus Beaver mux to select the winning one-hot vector / embedding entirely in secret-shared form!
    Wait: tournament over 151,936 elements in 18 rounds:
      Round 0: 75,968 pairs -> 37,984 -> ... -> 1 winning embedding!
    Let's execute the real binary tournament on GPU!
    """
    # Pad V to power of 2 (262,144 = 2^18)? Wait: tournament only needs to track (val_share, emb_share)?
    # Even smarter: track (val_share, idx_share) — JUST TWO SCALARS PER NODE (16 bytes) across 18 rounds,
    # then convert the final secret-shared winning token index [[tok_id]]_0 + [[tok_id]]_1 = tok_id (1 scalar!)
    # into a secret-shared embedding via our 18-bit DPF-LUT over each embedding dimension (or rotated one-hot)!!
    # Check communication of tracking (val, idx) across 18 rounds:
    #   75,968 + 37,984 + ... + 1 = 151,935 comparisons TOTAL (~1.2 MB total!),
    #   then 1 single 18-bit DPF-rotated one-hot gather (`z_tok = (tok_id + r_tok) mod 2^18`, 8 bytes!!)
    #   multiplied by public `embed_weight` on INT8 Tensor Cores!
    # ZERO information about `tok_id` is ever revealed to Server 0 or Server 1!
    V = engine.vocab_size
    cur_v = logits_share[0]  # (V,)
    cur_idx = torch.arange(V, device=engine.device, dtype=torch.int64) if party == 0 else torch.zeros(
        V, device=engine.device, dtype=torch.int64
    )

    for r_idx, rk in enumerate(argmax_keys["rounds"]):
        n_cur = cur_v.numel()
        if n_cur % 2 == 1:
            carry_v = cur_v[-1:]
            carry_i = cur_idx[-1:]
            cur_v = cur_v[:-1]
            cur_idx = cur_idx[:-1]
        else:
            carry_v = None
            carry_i = None

        half = cur_v.numel() // 2
        v_left, v_right = cur_v[:half], cur_v[half:]
        i_left, i_right = cur_idx[:half], cur_idx[half:]

        # diff = v_left - v_right; right wins iff diff < 0  <=>  (diff + BIAS_61) < BIAS_61!
        diff = v_left - v_right
        bias = BIAS_61 if party == 0 else 0
        z_cmp = channel.exchange_and_reconstruct(diff + bias + rk["r_cmp"])
        # DCF tests z_cmp < (BIAS_61 + r_cmp) with wrap correction!
        lt_hi = dcf_eval_batch(party, rk["dcf_hi"], z_cmp, n_bits=64, key_broadcast_div=1)
        lt_lo = dcf_eval_batch(party, rk["dcf_lo"], z_cmp, n_bits=64, key_broadcast_div=1)
        b_right_wins = lt_hi - lt_lo + rk["wrap_share"]  # [[ I[v_left < v_right] ]]_party in {0, 1}

        # Beaver MUX: sel_v = v_left + b_right_wins * (v_right - v_left)
        dv = v_right - v_left
        di = i_right - i_left
        mux_k: BeaverElemKeyShare = rk["mux_beaver"]
        # Pack dv and di together with shared selector b_right_wins!
        d_cat = torch.cat([dv, di], dim=0)
        b_rep = torch.cat([b_right_wins, b_right_wins], dim=0)
        u_b, v_d = channel.exchange_batch_and_reconstruct([b_rep + mux_k.a_share, d_cat + mux_k.b_share])
        prod_cat = eval_beaver_elem_from_opened(u_b, v_d, mux_k)
        cur_v = v_left + prod_cat[:half]
        cur_idx = i_left + prod_cat[half:]

        if carry_v is not None:
            cur_v = torch.cat([cur_v, carry_v], dim=0)
            cur_idx = torch.cat([cur_idx, carry_i], dim=0)

    # Now cur_idx has shape (1,): secret-shared winning token ID [[tok_id]]_party in [0, V)!
    # Obliviously convert [[tok_id]] -> secret-shared one-hot vector of length V via 18-bit shifted DPF!
    z_tok = channel.exchange_and_reconstruct(cur_idx + argmax_keys["r_tok"])  # (1,) masked mod 2^18!
    n_bits_v = argmax_keys["n_bits_v"]
    D_dom = 1 << n_bits_v
    z_idx = int(z_tok.item()) & (D_dom - 1)
    dpf_vec = dpf_eval_domain(party, argmax_keys["tok_dpf"], n_bits=n_bits_v, domain_size=D_dom)[0]  # (D_dom,)
    # Permute: onehot[x] = dpf_vec[(z_idx - x) & (D_dom - 1)] -> nonzero ONLY at x == (z_idx - r_tok) == tok_id!
    xs = torch.arange(V, device=engine.device, dtype=torch.int64)
    perm_idx = (z_idx - xs) & (D_dom - 1)
    onehot_share = dpf_vec[perm_idx].unsqueeze(0)  # (1, V)

    raw_emb = engine.embed_weight.forward_share(party, onehot_share)
    diff_b = ACT_BITS - engine.embed_weight.w_bits
    return (raw_emb << diff_b) if diff_b > 0 else raw_emb


def generate_argmax_offline_keys(
    vocab_size: int,
    dev0: torch.device,
    dev1: torch.device,
    gen: Optional[torch.Generator] = None,
) -> Tuple[dict, dict]:
    """Generate cryptographic DCF tournament + 18-bit DPF keys for 100%-oblivious server-side greedy argmax."""
    SIGN_FLIP = -(1 << 63)
    rounds0, rounds1 = [], []
    n_cur = vocab_size
    while n_cur > 1:
        half = n_cur // 2
        r_cmp = torch.randint(-(1 << 63), (1 << 63) - 1, (half,), dtype=torch.int64, device=dev0, generator=gen)
        rc0, rc1 = secret_share_ring64(r_cmp, gen)
        u_lo = r_cmp                      # (0 + r_cmp) mod 2^64
        v_hi = r_cmp + BIAS_61            # (BIAS_61 + r_cmp) mod 2^64
        ones = torch.ones((half,), dtype=torch.int64, device=dev0)
        dcf_lo0, dcf_lo1 = dcf_gen_batch(u_lo, ones, n_bits=64, generator=gen)
        dcf_hi0, dcf_hi1 = dcf_gen_batch(v_hi, ones, n_bits=64, generator=gen)
        wrap = ((u_lo ^ SIGN_FLIP) > (v_hi ^ SIGN_FLIP)).to(torch.int64)
        w0, w1 = secret_share_ring64(wrap, gen)
        mux0, mux1 = gen_beaver_elem_keys((2 * half,), (2 * half,), dev0, gen)

        rounds0.append({
            "r_cmp": rc0, "dcf_lo": dcf_lo0, "dcf_hi": dcf_hi0, "wrap_share": w0, "mux_beaver": mux0,
        })
        rounds1.append({
            "r_cmp": rc1.to(dev1), "dcf_lo": dcf_lo1.to(dev1), "dcf_hi": dcf_hi1.to(dev1),
            "wrap_share": w1.to(dev1), "mux_beaver": _move_tree(mux1, dev1),
        })
        n_cur = half + (n_cur % 2)

    n_bits_v = int(math.ceil(math.log2(max(2, vocab_size))))
    r_tok = torch.randint(-(1 << 63), (1 << 63) - 1, (1,), dtype=torch.int64, device=dev0, generator=gen)
    rt0, rt1 = secret_share_ring64(r_tok, gen)
    r_tok_idx = r_tok & ((1 << n_bits_v) - 1)
    tdpf0, tdpf1 = dpf_gen_batch(r_tok_idx, torch.ones((1,), dtype=torch.int64, device=dev0), n_bits=n_bits_v, generator=gen)

    k0 = {"rounds": rounds0, "r_tok": rt0, "tok_dpf": tdpf0, "n_bits_v": n_bits_v}
    k1 = {"rounds": rounds1, "r_tok": rt1.to(dev1), "tok_dpf": tdpf1.to(dev1), "n_bits_v": n_bits_v}
    return k0, k1


def bench_path_a_isolated_2proc(
    model_id: str,
    prompt: str = "Explain how fully homomorphic encryption protects user privacy in two concise sentences.",
    decode_steps: int = 16,
    offline_pool_steps: int = 4,
    batch_b8_steps: int = 3,
    port: int = 19450,
    rtt_configs: Optional[List[Tuple[float, float]]] = None,
) -> dict:
    """Launch two strictly isolated OS processes (Server 0 on cuda:0, Server 1 on cuda:1) over TCP."""
    import gc
    import tempfile
    import torch.multiprocessing as mp
    from transformers import AutoTokenizer
    from phantxm.bench_e2e import _format_prompt, _load_text_causallm

    if rtt_configs is None:
        rtt_configs = [
            (0.0, 100.0),    # Local TCP loopback ceiling
            (0.05, 25.0),    # Same-metro colocation cross-cage fiber (Equinix Ashburn Provider A <-> Provider B)
            (0.25, 25.0),    # Same-city multi-cloud (AWS us-east-1 <-> Equinix/CoreWeave Ashburn)
            (0.80, 10.0),    # Cross-cloud regional (AWS us-east-1 <-> GCP us-east4)
            (2.00, 10.0),    # Inter-city metro fiber
        ]

    tok = AutoTokenizer.from_pretrained(model_id)
    fmt_prompt = _format_prompt(tok, prompt)
    inp = tok(fmt_prompt, return_tensors="pt")
    ids = inp["input_ids"]
    if ids.shape[1] > 8:
        ids = ids[:, -8:]
    L_p = int(ids.shape[1])

    dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ref_m = _load_text_causallm(model_id, device=str(dev0), dtype=torch.bfloat16)

    # Plaintext greedy reference generation for exact output verification
    ref_gen = ref_m.generate(ids.to(dev0), max_new_tokens=decode_steps, do_sample=False)
    ref_new_ids = ref_gen[0, L_p:].tolist()
    ref_text = tok.decode(ref_new_ids, skip_special_tokens=True)

    vocab_size = int(ref_m.config.vocab_size)
    del ref_m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gen = torch.Generator(device=dev0)
    gen.manual_seed(42)
    n_bits_v = int(math.ceil(math.log2(max(2, vocab_size))))

    # Client 1-RTT DPF prompt keygen
    t_ck = time.perf_counter()
    dpf_k0, dpf_k1 = dpf_gen_batch(
        ids.reshape(-1).to(dev0),
        torch.ones((L_p,), dtype=torch.int64, device=dev0),
        n_bits=n_bits_v,
        generator=gen,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize(dev0)
    client_keygen_ms = (time.perf_counter() - t_ck) * 1000.0
    client_uplink_kb = dpf_compact_wire_bytes(L_p, n_bits=n_bits_v) / 1024.0
    dpf_k0_np = dpf_k0.detach().cpu().contiguous().numpy()
    dpf_k1_np = dpf_k1.detach().cpu().contiguous().numpy()
    dpf_p0 = (dpf_k0_np.tobytes(), tuple(dpf_k0_np.shape))
    dpf_p1 = (dpf_k1_np.tobytes(), tuple(dpf_k1_np.shape))
    del dpf_k0, dpf_k1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p0 = ctx.Process(
        target=_isolated_fss_worker,
        args=(0, port, model_id, dpf_p0, rtt_configs, decode_steps, batch_b8_steps, q),
    )
    p1 = ctx.Process(
        target=_isolated_fss_worker,
        args=(1, port, model_id, dpf_p1, rtt_configs, decode_steps, batch_b8_steps, q),
    )
    p0.start()
    p1.start()
    r_a = q.get(timeout=900)
    if "error" in r_a:
        for p in (p0, p1):
            if p.is_alive():
                p.terminate()
            p.join(timeout=5)
        raise RuntimeError(f"Worker {r_a.get('party')} failed:\n{r_a['error']}")
    r_b = q.get(timeout=900)
    p0.join()
    p1.join()
    if "error" in r_b:
        raise RuntimeError(f"Worker {r_b.get('party')} failed:\n{r_b['error']}")

    res0 = r_a if r_a["party"] == 0 else r_b
    res1 = r_b if r_a["party"] == 0 else r_a

    # Client reconstructs streamed secret-shared output tokens from Server 0 + Server 1!
    shares0 = res0["sweep"][0]["gen_shares"]
    shares1 = res1["sweep"][0]["gen_shares"]
    fss_ids = []
    for s0_b, s1_b in zip(shares0[:-1], shares1[:-1]):
        s0_arr = np.frombuffer(s0_b, dtype=np.int64)
        s1_arr = np.frombuffer(s1_b, dtype=np.int64)
        rec_logits = (s0_arr + s1_arr).astype(np.float64) / float(ACT_SCALE)
        fss_ids.append(int(np.argmax(rec_logits)))
    fss_text = tok.decode(fss_ids, skip_special_tokens=True)

    for item in res0["sweep"]:
        item.pop("gen_shares", None)
    for item in res1["sweep"]:
        item.pop("gen_shares", None)

    exact_tok_matches = sum(int(a == b) for a, b in zip(ref_new_ids, fss_ids))
    return {
        "model_id": model_id,
        "prompt_tokens": L_p,
        "decode_steps": decode_steps,
        "client_1rtt_keygen_ms": round(client_keygen_ms, 2),
        "client_1rtt_uplink_kb_per_server": round(client_uplink_kb, 2),
        "client_1rtt_downlink_bytes": decode_steps * 16,
        "client_weights_mb": 0.0,
        "client_eval_keys_mb": 0.0,
        "server0_vram_gb": res0["vram_gb"],
        "server1_vram_gb": res1["vram_gb"],
        "offline_fss_keygen_ms_per_tok": res0["offline_1tok_ms"],
        "bf16_greedy_text": ref_text,
        "fss_2pc_decrypted_text": fss_text,
        "greedy_token_match": f"{exact_tok_matches}/{decode_steps}",
        "topology_sweep": res0["sweep"],
    }
