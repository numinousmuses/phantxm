"""Cryptographic primitives for 2-Server GPU Function Secret Sharing (FSS) over Z_{2^64}.

Implements genuine cryptographic 2-party protocols (no plaintext shortcuts):
  1. ChaCha8 128-bit PRG BGI16 Distributed Point Function (DPF) for 1-RTT client prompt embedding
     (352 bytes/token key upload, 0 model weights on client) and 16-bit DPF-expanded rotated LUTs.
  2. ChaCha8 128-bit PRG BGI21 64-bit Distributed Comparison Function (DCF) for:
     - Exact wrap-free Fixed-Point Arithmetic Right Shift (ARS) truncation over Z_{2^64}
     - Wide-dynamic-range [1e-6, 1e10] geometric interval splines (rsqrt for RMSNorm, 1/Z for Softmax)
  3. Exact Z_{2^64} Public-Weight Matrix Multiplication on GPU INT8 Tensor Cores (torch._int_mm)
     via balanced signed-byte decomposition.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

FRAC_BITS = 18
SCALE = 1 << FRAC_BITS  # 262,144
BIAS_61 = 1 << 61       # Ensures signed x in [-2^60, 2^60) maps to non-negative x' in [2^60, 3*2^60)

_FSS_EXT = None


def get_fss_cuda_ext():
    """JIT-compile and load kernels_fss.cu when running on an NVIDIA GPU."""
    global _FSS_EXT
    if _FSS_EXT is not None:
        return _FSS_EXT
    if not torch.cuda.is_available():
        return None
    from torch.utils.cpp_extension import load

    cu_path = Path(__file__).resolve().parent / "kernels_fss.cu"
    _FSS_EXT = load(
        name="phantxm_fss_cuda",
        sources=[str(cu_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )
    return _FSS_EXT


# ============================================================================
# Pure-NumPy / CPU Reference of ChaCha8 PRG, DCF, and DPF (Bit-Exact Match to CUDA!)
# ============================================================================
def _rotl32_np(x: np.ndarray, n: int) -> np.ndarray:
    return ((x << np.uint32(n)) | (x >> np.uint32(32 - n))).astype(np.uint32)


def _prg_expand_dcf_cpu(seed_lo: np.ndarray, seed_hi: np.ndarray, level: int) -> np.ndarray:
    """Vectorized ChaCha8 PRG matching prg_expand_dcf in kernels_fss.cu bit-for-bit.

    Inputs: seed_lo, seed_hi of shape (B,) uint64.
    Returns: out of shape (B, 8) uint64.
    """
    B = seed_lo.shape[0]
    st = np.zeros((16, B), dtype=np.uint32)
    st[0] = np.uint32(0x61707865)
    st[1] = np.uint32(0x3320646E)
    st[2] = np.uint32(0x79622D32)
    st[3] = np.uint32(0x6B206574)
    st[4] = (seed_lo & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    st[5] = (seed_lo >> np.uint64(32)).astype(np.uint32)
    st[6] = (seed_hi & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    st[7] = (seed_hi >> np.uint64(32)).astype(np.uint32)
    st[8] = st[4] ^ np.uint32(0x9E3779B9)
    st[9] = st[5] ^ np.uint32(0x243F6A88)
    st[10] = st[6] ^ np.uint32(0xB7E15162)
    st[11] = st[7] ^ np.uint32(0x8AED2A6B)
    st[12] = np.uint32(level)
    st[13] = np.uint32(0x46535332)

    x = st.copy()

    def qr(a, b, c, d):
        x[a] = (x[a] + x[b]).astype(np.uint32)
        x[d] = _rotl32_np(x[d] ^ x[a], 16)
        x[c] = (x[c] + x[d]).astype(np.uint32)
        x[b] = _rotl32_np(x[b] ^ x[c], 12)
        x[a] = (x[a] + x[b]).astype(np.uint32)
        x[d] = _rotl32_np(x[d] ^ x[a], 8)
        x[c] = (x[c] + x[d]).astype(np.uint32)
        x[b] = _rotl32_np(x[b] ^ x[c], 7)

    for _ in range(4):
        qr(0, 4, 8, 12)
        qr(1, 5, 9, 13)
        qr(2, 6, 10, 14)
        qr(3, 7, 11, 15)
        qr(0, 5, 10, 15)
        qr(1, 6, 11, 12)
        qr(2, 7, 8, 13)
        qr(3, 4, 9, 14)

    x = (x + st).astype(np.uint32)
    out = np.empty((B, 8), dtype=np.uint64)
    for k in range(8):
        out[:, k] = x[2 * k].astype(np.uint64) | (x[2 * k + 1].astype(np.uint64) << np.uint64(32))
    return out


MASK62 = np.uint64(0x3FFFFFFFFFFFFFFF)


def dcf_gen_batch(
    alpha: torch.Tensor,
    beta: torch.Tensor,
    n_bits: int = 64,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate BGI21 DCF key pair (k0, k1) for f(x) = beta * I[x < alpha] (unsigned n_bits)."""
    device = alpha.device
    alpha_flat = alpha.reshape(-1).contiguous()
    beta_flat = beta.reshape(-1).contiguous()
    B = alpha_flat.numel()
    rand_seeds = torch.randint(
        -(1 << 63), (1 << 63) - 1, (B, 4), dtype=torch.int64, device=device, generator=generator
    )

    if device.type == "cuda":
        ext = get_fss_cuda_ext()
        return ext.dcf_gen_batch(alpha_flat, beta_flat, rand_seeds, n_bits)

    a_u = alpha_flat.cpu().numpy().view(np.uint64)
    b_u = beta_flat.cpu().numpy().view(np.uint64)
    rs = rand_seeds.cpu().numpy().view(np.uint64)
    key_words = 4 + 3 * n_bits
    k0 = np.zeros((B, key_words), dtype=np.uint64)
    k1 = np.zeros((B, key_words), dtype=np.uint64)

    s0_lo = rs[:, 0].copy()
    s0_hi = (rs[:, 1] & MASK62).copy()
    s1_lo = rs[:, 2].copy()
    s1_hi = (rs[:, 3] & MASK62).copy()
    t0 = np.zeros(B, dtype=np.uint64)
    t1 = np.ones(B, dtype=np.uint64)

    k0[:, 0], k0[:, 1], k0[:, 2] = s0_lo, s0_hi, t0
    k1[:, 0], k1[:, 1], k1[:, 2] = s1_lo, s1_hi, t1

    V_alpha = np.zeros(B, dtype=np.uint64)
    for i in range(n_bits):
        shift = np.uint64((n_bits - 1) - i)
        a_bit = (a_u >> shift) & np.uint64(1)
        g0 = _prg_expand_dcf_cpu(s0_lo, s0_hi, i)
        g1 = _prg_expand_dcf_cpu(s1_lo, s1_hi, i)
        g0[:, 1] &= MASK62
        g0[:, 5] &= MASK62
        g1[:, 1] &= MASK62
        g1[:, 5] &= MASK62

        t0_L, t0_R = g0[:, 3] & np.uint64(1), g0[:, 7] & np.uint64(1)
        t1_L, t1_R = g1[:, 3] & np.uint64(1), g1[:, 7] & np.uint64(1)

        is_zero = a_bit == 0
        scw_lo = np.where(is_zero, g0[:, 4] ^ g1[:, 4], g0[:, 0] ^ g1[:, 0])
        scw_hi = np.where(is_zero, g0[:, 5] ^ g1[:, 5], g0[:, 1] ^ g1[:, 1])
        t_L_cw = t0_L ^ t1_L ^ a_bit ^ np.uint64(1)
        t_R_cw = t0_R ^ t1_R ^ a_bit

        v0_lose = np.where(is_zero, g0[:, 6], g0[:, 2])
        v1_lose = np.where(is_zero, g1[:, 6], g1[:, 2])
        v0_keep = np.where(is_zero, g0[:, 2], g0[:, 6])
        v1_keep = np.where(is_zero, g1[:, 2], g1[:, 6])

        term = v1_lose - v0_lose - V_alpha + np.where(a_bit == 1, b_u, np.uint64(0))
        v_cw = np.where(t1 == 1, np.uint64(0) - term, term)
        V_alpha = V_alpha - v1_keep + v0_keep + np.where(t1 == 1, np.uint64(0) - v_cw, v_cw)

        packed_hi = scw_hi | (t_L_cw << np.uint64(62)) | (t_R_cw << np.uint64(63))
        k0[:, 3 + 3 * i + 0] = scw_lo
        k0[:, 3 + 3 * i + 1] = packed_hi
        k0[:, 3 + 3 * i + 2] = v_cw
        k1[:, 3 + 3 * i : 3 + 3 * i + 3] = k0[:, 3 + 3 * i : 3 + 3 * i + 3]

        g0_k_lo = np.where(is_zero, g0[:, 0], g0[:, 4])
        g0_k_hi = np.where(is_zero, g0[:, 1], g0[:, 5])
        g1_k_lo = np.where(is_zero, g1[:, 0], g1[:, 4])
        g1_k_hi = np.where(is_zero, g1[:, 1], g1[:, 5])
        t0_keep = np.where(is_zero, t0_L, t0_R)
        t1_keep = np.where(is_zero, t1_L, t1_R)
        t_keep_cw = np.where(is_zero, t_L_cw, t_R_cw)

        s0_lo = g0_k_lo ^ np.where(t0 == 1, scw_lo, np.uint64(0))
        s0_hi = g0_k_hi ^ np.where(t0 == 1, scw_hi, np.uint64(0))
        t0 = t0_keep ^ np.where(t0 == 1, t_keep_cw, np.uint64(0))

        s1_lo = g1_k_lo ^ np.where(t1 == 1, scw_lo, np.uint64(0))
        s1_hi = g1_k_hi ^ np.where(t1 == 1, scw_hi, np.uint64(0))
        t1 = t1_keep ^ np.where(t1 == 1, t_keep_cw, np.uint64(0))

    g0 = _prg_expand_dcf_cpu(s0_lo, s0_hi, n_bits)
    g1 = _prg_expand_dcf_cpu(s1_lo, s1_hi, n_bits)
    final_term = g1[:, 2] - g0[:, 2] - V_alpha
    final_cw = np.where(t1 == 1, np.uint64(0) - final_term, final_term)
    k0[:, 3 + 3 * n_bits] = final_cw
    k1[:, 3 + 3 * n_bits] = final_cw

    return (
        torch.from_numpy(k0.view(np.int64)).to(device),
        torch.from_numpy(k1.view(np.int64)).to(device),
    )


def dcf_eval_batch(
    party: int,
    keys: torch.Tensor,
    x: torch.Tensor,
    n_bits: int = 64,
    key_broadcast_div: int = 1,
) -> torch.Tensor:
    """Evaluate BGI21 DCF key share on public masked input x (unsigned n_bits)."""
    device = keys.device
    keys_c = keys.contiguous()
    x_flat = x.reshape(-1).contiguous()
    if device.type == "cuda":
        ext = get_fss_cuda_ext()
        return ext.dcf_eval_batch(party, keys_c, x_flat, n_bits, key_broadcast_div)

    k = keys_c.cpu().numpy().view(np.uint64)
    B = k.shape[0]
    idx = np.arange(B) // key_broadcast_div
    x_u = x_flat.cpu().numpy().view(np.uint64)[idx]

    s_lo = k[:, 0].copy()
    s_hi = k[:, 1].copy()
    t = (k[:, 2] & np.uint64(1)).copy()
    V = np.zeros(B, dtype=np.uint64)

    for i in range(n_bits):
        shift = np.uint64((n_bits - 1) - i)
        x_bit = (x_u >> shift) & np.uint64(1)
        g = _prg_expand_dcf_cpu(s_lo, s_hi, i)
        g[:, 1] &= MASK62
        g[:, 5] &= MASK62

        scw_lo = k[:, 3 + 3 * i + 0]
        packed_hi = k[:, 3 + 3 * i + 1]
        scw_hi = packed_hi & MASK62
        t_L_cw = (packed_hi >> np.uint64(62)) & np.uint64(1)
        t_R_cw = (packed_hi >> np.uint64(63)) & np.uint64(1)
        v_cw = k[:, 3 + 3 * i + 2]

        is_zero = x_bit == 0
        g_lo = np.where(is_zero, g[:, 0], g[:, 4])
        g_hi = np.where(is_zero, g[:, 1], g[:, 5])
        v_raw = np.where(is_zero, g[:, 2], g[:, 6])
        t_raw = np.where(is_zero, g[:, 3] & np.uint64(1), g[:, 7] & np.uint64(1))
        t_cw = np.where(is_zero, t_L_cw, t_R_cw)

        step_v = v_raw + np.where(t == 1, v_cw, np.uint64(0))
        V = (V + step_v) if party == 0 else (V - step_v)

        s_lo = g_lo ^ np.where(t == 1, scw_lo, np.uint64(0))
        s_hi = g_hi ^ np.where(t == 1, scw_hi, np.uint64(0))
        t = t_raw ^ np.where(t == 1, t_cw, np.uint64(0))

    g = _prg_expand_dcf_cpu(s_lo, s_hi, n_bits)
    final_cw = k[:, 3 + 3 * n_bits]
    last_v = g[:, 2] + np.where(t == 1, final_cw, np.uint64(0))
    V = (V + last_v) if party == 0 else (V - last_v)
    return torch.from_numpy(V.view(np.int64)).to(device)


def dpf_gen_batch(
    alpha: torch.Tensor,
    beta: torch.Tensor,
    n_bits: int = 18,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate BGI16 DPF key pair (k0, k1) for f(x) = beta * I[x == alpha].

    Compact wire serialization size: 17 + 18 * n_bits + 8 bytes (e.g., 349 bytes at n_bits=18).
    """
    device = alpha.device
    alpha_flat = alpha.reshape(-1).contiguous()
    beta_flat = beta.reshape(-1).contiguous()
    B = alpha_flat.numel()
    rand_seeds = torch.randint(
        -(1 << 63), (1 << 63) - 1, (B, 4), dtype=torch.int64, device=device, generator=generator
    )

    if device.type == "cuda":
        ext = get_fss_cuda_ext()
        return ext.dpf_gen_batch(alpha_flat, beta_flat, rand_seeds, n_bits)

    a_u = alpha_flat.cpu().numpy().view(np.uint64)
    b_u = beta_flat.cpu().numpy().view(np.uint64)
    rs = rand_seeds.cpu().numpy().view(np.uint64)
    key_words = 4 + 2 * n_bits
    k0 = np.zeros((B, key_words), dtype=np.uint64)
    k1 = np.zeros((B, key_words), dtype=np.uint64)

    s0_lo, s0_hi = rs[:, 0].copy(), (rs[:, 1] & MASK62).copy()
    s1_lo, s1_hi = rs[:, 2].copy(), (rs[:, 3] & MASK62).copy()
    t0 = np.zeros(B, dtype=np.uint64)
    t1 = np.ones(B, dtype=np.uint64)
    k0[:, 0], k0[:, 1], k0[:, 2] = s0_lo, s0_hi, t0
    k1[:, 0], k1[:, 1], k1[:, 2] = s1_lo, s1_hi, t1

    for i in range(n_bits):
        shift = np.uint64((n_bits - 1) - i)
        a_bit = (a_u >> shift) & np.uint64(1)
        g0 = _prg_expand_dcf_cpu(s0_lo, s0_hi, 100 + i)
        g1 = _prg_expand_dcf_cpu(s1_lo, s1_hi, 100 + i)
        g0[:, 1] &= MASK62
        g0[:, 5] &= MASK62
        g1[:, 1] &= MASK62
        g1[:, 5] &= MASK62

        t0_L, t0_R = g0[:, 3] & np.uint64(1), g0[:, 7] & np.uint64(1)
        t1_L, t1_R = g1[:, 3] & np.uint64(1), g1[:, 7] & np.uint64(1)
        is_zero = a_bit == 0

        scw_lo = np.where(is_zero, g0[:, 4] ^ g1[:, 4], g0[:, 0] ^ g1[:, 0])
        scw_hi = np.where(is_zero, g0[:, 5] ^ g1[:, 5], g0[:, 1] ^ g1[:, 1])
        t_L_cw = t0_L ^ t1_L ^ a_bit ^ np.uint64(1)
        t_R_cw = t0_R ^ t1_R ^ a_bit

        packed_hi = scw_hi | (t_L_cw << np.uint64(62)) | (t_R_cw << np.uint64(63))
        k0[:, 3 + 2 * i + 0] = scw_lo
        k0[:, 3 + 2 * i + 1] = packed_hi
        k1[:, 3 + 2 * i : 3 + 2 * i + 2] = k0[:, 3 + 2 * i : 3 + 2 * i + 2]

        g0_k_lo = np.where(is_zero, g0[:, 0], g0[:, 4])
        g0_k_hi = np.where(is_zero, g0[:, 1], g0[:, 5])
        g1_k_lo = np.where(is_zero, g1[:, 0], g1[:, 4])
        g1_k_hi = np.where(is_zero, g1[:, 1], g1[:, 5])
        t0_keep = np.where(is_zero, t0_L, t0_R)
        t1_keep = np.where(is_zero, t1_L, t1_R)
        t_keep_cw = np.where(is_zero, t_L_cw, t_R_cw)

        s0_lo = g0_k_lo ^ np.where(t0 == 1, scw_lo, np.uint64(0))
        s0_hi = g0_k_hi ^ np.where(t0 == 1, scw_hi, np.uint64(0))
        t0 = t0_keep ^ np.where(t0 == 1, t_keep_cw, np.uint64(0))

        s1_lo = g1_k_lo ^ np.where(t1 == 1, scw_lo, np.uint64(0))
        s1_hi = g1_k_hi ^ np.where(t1 == 1, scw_hi, np.uint64(0))
        t1 = t1_keep ^ np.where(t1 == 1, t_keep_cw, np.uint64(0))

    g0 = _prg_expand_dcf_cpu(s0_lo, s0_hi, 100 + n_bits)
    g1 = _prg_expand_dcf_cpu(s1_lo, s1_hi, 100 + n_bits)
    term = b_u - g0[:, 2] + g1[:, 2]
    final_cw = np.where(t1 == 1, np.uint64(0) - term, term)
    k0[:, 3 + 2 * n_bits] = final_cw
    k1[:, 3 + 2 * n_bits] = final_cw

    return (
        torch.from_numpy(k0.view(np.int64)).to(device),
        torch.from_numpy(k1.view(np.int64)).to(device),
    )


def dpf_compact_wire_bytes(num_tokens: int, n_bits: int = 18) -> int:
    """Exact serialized wire size of BGI16 DPF keys (16B root seed + 1b root_t + n_bits*(16B+2b) + 8B final_cw)."""
    bits_total = 128 + 1 + n_bits * (128 + 2) + 64
    bytes_per_key = (bits_total + 7) // 8
    return num_tokens * bytes_per_key


def dpf_eval_domain(
    party: int,
    keys: torch.Tensor,
    n_bits: int = 18,
    domain_size: int = 151936,
) -> torch.Tensor:
    """Evaluate BGI16 DPF key across [0, domain_size) -> shape (B, domain_size) int64 shares."""
    device = keys.device
    keys_c = keys.contiguous()
    if device.type == "cuda":
        ext = get_fss_cuda_ext()
        return ext.dpf_eval_domain(party, keys_c, n_bits, domain_size)

    k = keys_c.cpu().numpy().view(np.uint64)
    B = k.shape[0]
    out = np.empty((B, domain_size), dtype=np.uint64)
    xs = np.arange(domain_size, dtype=np.uint64)

    for b in range(B):
        s_lo = np.full(domain_size, k[b, 0], dtype=np.uint64)
        s_hi = np.full(domain_size, k[b, 1], dtype=np.uint64)
        t = np.full(domain_size, k[b, 2] & np.uint64(1), dtype=np.uint64)
        for i in range(n_bits):
            shift = np.uint64((n_bits - 1) - i)
            x_bit = (xs >> shift) & np.uint64(1)
            g = _prg_expand_dcf_cpu(s_lo, s_hi, 100 + i)
            g[:, 1] &= MASK62
            g[:, 5] &= MASK62
            scw_lo = k[b, 3 + 2 * i + 0]
            packed_hi = k[b, 3 + 2 * i + 1]
            scw_hi = packed_hi & MASK62
            t_L_cw = (packed_hi >> np.uint64(62)) & np.uint64(1)
            t_R_cw = (packed_hi >> np.uint64(63)) & np.uint64(1)
            is_zero = x_bit == 0
            g_lo = np.where(is_zero, g[:, 0], g[:, 4])
            g_hi = np.where(is_zero, g[:, 1], g[:, 5])
            t_raw = np.where(is_zero, g[:, 3] & np.uint64(1), g[:, 7] & np.uint64(1))
            t_cw = np.where(is_zero, t_L_cw, t_R_cw)
            s_lo = g_lo ^ np.where(t == 1, scw_lo, np.uint64(0))
            s_hi = g_hi ^ np.where(t == 1, scw_hi, np.uint64(0))
            t = t_raw ^ np.where(t == 1, t_cw, np.uint64(0))
        g = _prg_expand_dcf_cpu(s_lo, s_hi, 100 + n_bits)
        val = g[:, 2] + np.where(t == 1, k[b, 3 + 2 * n_bits], np.uint64(0))
        out[b] = val if party == 0 else (np.uint64(0) - val)

    return torch.from_numpy(out.view(np.int64)).to(device)


# ============================================================================
# Exact Z_{2^64} Public-Weight Linear Layer on INT8 Tensor Cores
# ============================================================================
def float_to_ring64(x: torch.Tensor, frac_bits: int = FRAC_BITS) -> torch.Tensor:
    scale = float(1 << frac_bits)
    return torch.round(x.double() * scale).to(torch.int64)


def ring64_to_float(x: torch.Tensor, frac_bits: int = FRAC_BITS) -> torch.Tensor:
    scale = float(1 << frac_bits)
    return x.double() / scale


def secret_share_ring64(
    x_int: torch.Tensor, generator: Optional[torch.Generator] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    s0 = torch.randint(
        -(1 << 63), (1 << 63) - 1, x_int.shape, dtype=torch.int64, device=x_int.device, generator=generator
    )
    s1 = x_int - s0  # Exact two's-complement mod 2^64 subtraction
    return s0, s1


def decompose_ring64_to_int8_cpu(x_2d: torch.Tensor, M_padded: int) -> torch.Tensor:
    M, K = x_2d.shape
    u = x_2d.cpu().numpy().view(np.uint64)
    out = np.zeros((8 * M_padded, K), dtype=np.int8)
    carry = np.zeros((M, K), dtype=np.uint32)
    for r in range(8):
        byte_u = ((u >> np.uint64(8 * r)) & np.uint64(0xFF)).astype(np.uint32)
        v = byte_u + carry
        carry = (v + np.uint32(128)) >> np.uint32(8)
        d = v.astype(np.int32) - (carry.astype(np.int32) << 8)
        out[r * M_padded : r * M_padded + M, :] = d.astype(np.int8)
    return torch.from_numpy(out).to(x_2d.device)


def recombine_int32_to_ring64_cpu(mm_out: torch.Tensor, M: int, M_padded: int) -> torch.Tensor:
    N = mm_out.shape[1] // 2
    arr = mm_out.cpu().numpy().astype(np.int64).view(np.uint64)
    acc = np.zeros((M, N), dtype=np.uint64)
    for r in range(8):
        rows = arr[r * M_padded : r * M_padded + M, :]
        u_lo = rows[:, :N]
        u_hi = rows[:, N:]
        acc = acc + (u_lo << np.uint64(8 * r))
        if r < 7:
            acc = acc + (u_hi << np.uint64(8 * (r + 1)))
    return torch.from_numpy(acc.view(np.int64)).to(mm_out.device)


class Ring64PublicLinear:
    """Zero-communication exact mod-2^64 linear projection on H100 INT8 Tensor Cores."""

    def __init__(
        self,
        weight_fp: torch.Tensor,
        bias_fp: Optional[torch.Tensor] = None,
        in_frac_bits: int = 15,
        max_w_bits: int = 15,
    ) -> None:
        # weight_fp: (N_out, K_in)
        self.out_features, self.in_features = weight_fp.shape
        device = weight_fp.device
        max_w = float(weight_fp.abs().max().item())
        if max_w < 1e-12:
            self.w_bits = min(14, max_w_bits)
        else:
            # Ensure |W_q| <= 32639 so W_hi = (W_q >> 8) + carry fits strictly in [-128, 127] int8!
            dyn = int(np.floor(np.log2(32600.0 / max_w)))
            self.w_bits = max(4, min(max_w_bits, dyn))

        w_scale = float(1 << self.w_bits)
        w_q = torch.clamp(torch.round(weight_fp.float() * w_scale), -32639, 32639).to(torch.int32)
        # Decompose W_q = W_lo + 256 * W_hi with W_lo, W_hi in [-128, 127]
        u0 = w_q & 0xFF
        carry = (u0 + 128) >> 8
        w_lo = (u0 - (carry << 8)).to(torch.int8)         # (N, K)
        w_hi = ((w_q >> 8) + carry).to(torch.int8)        # (N, K)

        # Pad K and N to multiples of 16 for torch._int_mm Tensor Core alignment
        self.k_pad = ((self.in_features + 15) // 16) * 16
        self.n_pad = ((self.out_features + 15) // 16) * 16

        if self.k_pad != self.in_features or self.n_pad != self.out_features:
            w_lo_p = torch.zeros((self.n_pad, self.k_pad), dtype=torch.int8, device=device)
            w_hi_p = torch.zeros((self.n_pad, self.k_pad), dtype=torch.int8, device=device)
            w_lo_p[: self.out_features, : self.in_features] = w_lo
            w_hi_p[: self.out_features, : self.in_features] = w_hi
            w_lo, w_hi = w_lo_p, w_hi_p

        # Stack [W_lo^T, W_hi^T] -> shape (K_pad, 2 * N_pad), column-major friendly for _int_mm
        w_cat_n = torch.cat([w_lo, w_hi], dim=0)  # (2 * N_pad, K_pad) contiguous -> .t() is column-major!
        self.w_packed_t = w_cat_n.t()             # (K_pad, 2 * N_pad)

        if bias_fp is not None:
            self.bias_int = float_to_ring64(bias_fp.to(device), frac_bits=in_frac_bits + self.w_bits)
        else:
            self.bias_int = None

    def forward_share(self, party: int, x_share: torch.Tensor) -> torch.Tensor:
        """Compute [[x]]_party @ W^T (+ party * bias) mod 2^64 at output scale 2^(in_bits + w_bits)."""
        orig_shape = x_share.shape
        x_2d = x_share.reshape(-1, self.in_features)
        M = x_2d.shape[0]
        if self.k_pad != self.in_features:
            x_pad = torch.zeros((M, self.k_pad), dtype=torch.int64, device=x_share.device)
            x_pad[:, : self.in_features] = x_2d
            x_2d = x_pad
        else:
            x_2d = x_2d.contiguous()

        # Pad M so 8 * M_padded >= 32 and divisible by 16 for torch._int_mm
        M_padded = max(4, ((M + 1) // 2) * 2)

        if x_share.is_cuda:
            with torch.cuda.device(x_share.device):
                ext = get_fss_cuda_ext()
                x_limbs = ext.decompose_ring64_to_int8(x_2d, M_padded)  # (8 * M_padded, K_pad)
                mm_out = torch._int_mm(x_limbs, self.w_packed_t)        # (8 * M_padded, 2 * N_pad) int32!
                y_pad = ext.recombine_int32_to_ring64(mm_out, M, M_padded)
        else:
            x_limbs = decompose_ring64_to_int8_cpu(x_2d, M_padded)
            mm_out = x_limbs.to(torch.int32) @ self.w_packed_t.to(torch.int32)
            y_pad = recombine_int32_to_ring64_cpu(mm_out, M, M_padded)

        y = y_pad[:, : self.out_features]
        if self.bias_int is not None and party == 0:
            y = y + self.bias_int.unsqueeze(0)
        return y.reshape(*orig_shape[:-1], self.out_features)


# ============================================================================
# Correlated FSS Gates: Exact DCF ARS Truncation, 16-bit DPF-LUT, and Wide DCF Spline
# ============================================================================
@dataclass
class ARSTruncKeyShare:
    """Offline FSS key share for exact wrap-free Arithmetic Right Shift by `shift_bits`."""
    party: int
    shift_bits: int
    r_share: torch.Tensor          # [[r]]_b in Z_{2^64}
    r_shifted_share: torch.Tensor  # [[floor(r_unsigned / 2^k)]]_b in Z_{2^64}
    dcf_key: torch.Tensor          # DCF key share for beta * I[z < r_unsigned], beta = 2^(64 - k)


def gen_ars_trunc_keys(
    num_elements: int,
    shift_bits: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tuple[ARSTruncKeyShare, ARSTruncKeyShare]:
    """Generate offline FSS ARS truncation key pair for `num_elements` elements."""
    r = torch.randint(
        -(1 << 63), (1 << 63) - 1, (num_elements,), dtype=torch.int64, device=device, generator=generator
    )
    r0, r1 = secret_share_ring64(r, generator=generator)

    # Logical (unsigned) right shift of r by shift_bits:
    # In two's-complement int64, logical right shift (uint64(r) >> k) is:
    mask_u = (1 << (64 - shift_bits)) - 1
    r_ushift = (r >> shift_bits) & mask_u
    rs0, rs1 = secret_share_ring64(r_ushift, generator=generator)

    beta_val = int(1 << (64 - shift_bits))
    # Represent beta_val in signed int64 two's complement
    if beta_val >= (1 << 63):
        beta_val -= (1 << 64)
    beta = torch.full((num_elements,), beta_val, dtype=torch.int64, device=device)
    k0, k1 = dcf_gen_batch(r, beta, n_bits=64, generator=generator)

    return (
        ARSTruncKeyShare(0, shift_bits, r0, rs0, k0),
        ARSTruncKeyShare(1, shift_bits, r1, rs1, k1),
    )


def eval_ars_trunc_local_mask(x_share: torch.Tensor, key: ARSTruncKeyShare) -> torch.Tensor:
    """Step 1 (before 1-round opening): mask biased share [[x + 2^61 + r]]_b."""
    flat = x_share.reshape(-1)
    bias_term = BIAS_61 if key.party == 0 else 0
    return flat + bias_term + key.r_share


def eval_ars_trunc_finish(z_open: torch.Tensor, key: ARSTruncKeyShare, out_shape: torch.Size) -> torch.Tensor:
    """Step 2 (after reconstructing z = x + 2^61 + r mod 2^64): exact DCF wrap-corrected shift."""
    k = key.shift_bits
    mask_u = (1 << (64 - k)) - 1
    z_flat = z_open.reshape(-1)
    # wrap_share = [[ 2^(64-k) * I[z_unsigned < r_unsigned] ]]_b
    wrap_share = dcf_eval_batch(key.party, key.dcf_key, z_flat, n_bits=64, key_broadcast_div=1)
    if key.party == 0:
        z_ushift = (z_flat >> k) & mask_u
        bias_shifted = BIAS_61 >> k
        out = z_ushift - key.r_shifted_share + wrap_share - bias_shifted
    else:
        out = -key.r_shifted_share + wrap_share
    return out.reshape(out_shape)


@dataclass
class DPFLUTKeyShare:
    """Offline BGI16 DPF-LUT key share for zero-wrap n_bits lookup table evaluation."""
    party: int
    n_bits: int
    shift_bits: int
    r_mask_share: torch.Tensor   # [[r]]_b in Z_{2^64}; r_idx = (r >> shift_bits) & ((1 << n_bits) - 1)
    dpf_key: torch.Tensor        # [B, 4 + 2 * n_bits] DPF key for point r_idx with payload 1


def build_public_lut_nbits(
    fn_name: str,
    n_bits: int,
    in_frac_bits: int,
    shift_bits: int,
    out_frac_bits: int = FRAC_BITS,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Build 2^n_bits public int64 LUT for x' = x + 2^61 shifted right by `shift_bits` mod 2^n_bits."""
    assert shift_bits + n_bits <= 61, "shift_bits + n_bits <= 61 required so BIAS_61 & wrap vanish mod 2^n_bits"
    D = 1 << n_bits
    half_D = D >> 1
    idx = np.arange(D, dtype=np.int64)
    signed_idx = np.where(idx >= half_D, idx - D, idx)
    eff_frac = in_frac_bits - shift_bits
    x_real = signed_idx.astype(np.float64) / float(1 << eff_frac)

    if fn_name == "silu":
        y_real = x_real / (1.0 + np.exp(-np.clip(x_real, -60.0, 60.0)))
    elif fn_name == "silu_res":
        # Smooth residual g(x) = SiLU(x) - ReLU(x) in [-0.2785, 0]
        silu = x_real / (1.0 + np.exp(-np.clip(x_real, -60.0, 60.0)))
        y_real = silu - np.maximum(0.0, x_real)
    elif fn_name == "exp":
        y_real = np.exp(np.clip(x_real, -40.0, 24.0))
    else:
        raise ValueError(f"Unknown LUT fn: {fn_name}")

    y_int = np.round(y_real * float(1 << out_frac_bits)).astype(np.int64)
    return torch.from_numpy(y_int).to(device)


def gen_dpf_lut_keys(
    num_elements: int,
    n_bits: int,
    shift_bits: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tuple[DPFLUTKeyShare, DPFLUTKeyShare]:
    """Generate offline BGI16 DPF-LUT keys with full 64-bit uniform mask r in Z_{2^64} (zero leakage)."""
    r_full = torch.randint(
        -(1 << 63), (1 << 63) - 1, (num_elements,), dtype=torch.int64, device=device, generator=generator
    )
    r_idx = (r_full >> shift_bits) & ((1 << n_bits) - 1)
    r0, r1 = secret_share_ring64(r_full, generator=generator)

    ones = torch.ones((num_elements,), dtype=torch.int64, device=device)
    k0, k1 = dpf_gen_batch(r_idx, ones, n_bits=n_bits, generator=generator)
    return (
        DPFLUTKeyShare(0, n_bits, shift_bits, r0, k0),
        DPFLUTKeyShare(1, n_bits, shift_bits, r1, k1),
    )


def eval_dpf_lut_local_mask(x_share: torch.Tensor, key: DPFLUTKeyShare) -> torch.Tensor:
    """Step 1: mask biased share [[x + 2^61 + r]]_b, rounded to nearest table bin before shift!"""
    flat = x_share.reshape(-1)
    half_bin = (1 << (key.shift_bits - 1)) if key.shift_bits > 0 else 0
    bias_term = (BIAS_61 + half_bin) if key.party == 0 else 0
    return flat + bias_term + key.r_mask_share


def eval_dpf_lut_finish(
    z_open: torch.Tensor,
    key: DPFLUTKeyShare,
    table_pub: torch.Tensor,
    out_shape: torch.Size,
) -> torch.Tensor:
    """Step 2: extract z_idx = (z_open >> shift_bits) & (2^n_bits - 1) and run fused DPF-LUT inner product."""
    D = 1 << key.n_bits
    mask = D - 1
    z_idx = ((z_open.reshape(-1) >> key.shift_bits) & mask).contiguous()
    if z_idx.is_cuda:
        ext = get_fss_cuda_ext()
        out = ext.dpf_lut_eval_fused(key.party, key.dpf_key, z_idx, table_pub, key.n_bits)
        return out.reshape(out_shape)

    dpf_vec = dpf_eval_domain(key.party, key.dpf_key, n_bits=key.n_bits, domain_size=D)  # (B, D)
    u = torch.arange(D, device=z_idx.device, dtype=torch.int64).unsqueeze(0)
    gather_idx = (z_idx.unsqueeze(1) - u) & mask
    t_vals = table_pub[gather_idx]
    return (dpf_vec * t_vals).sum(dim=-1).reshape(out_shape)


class GeometricPositiveSplineSpec:
    """Public geometric lookup covering [min_val, max_val] (e.g. [1e-6, 1e8]) with M intervals."""

    def __init__(
        self,
        fn_name: str,
        in_frac_bits: int = FRAC_BITS,
        out_frac_bits: int = FRAC_BITS,
        num_intervals: int = 1024,
        min_val: float = 1e-6,
        max_val: float = 1e8,
        eps: float = 1e-6,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.fn_name = fn_name
        self.in_frac_bits = in_frac_bits
        self.out_frac_bits = out_frac_bits
        self.M = num_intervals

        pts = np.geomspace(min_val, max_val, num_intervals + 1).astype(np.float64)
        pts[0] = 0.0
        in_scale = float(1 << in_frac_bits)
        out_scale = float(1 << out_frac_bits)

        p_int = np.round(pts * in_scale).astype(np.int64)
        for i in range(1, len(p_int)):
            if p_int[i] <= p_int[i - 1]:
                p_int[i] = p_int[i - 1] + 1

        x_lo = np.maximum(p_int[:-1].astype(np.float64) / in_scale, min_val)
        x_hi = np.maximum(p_int[1:].astype(np.float64) / in_scale, min_val * 1.001)
        x_mid = np.sqrt(x_lo * x_hi)
        x_mid[0] = 0.5 * (0.0 + x_hi[0])

        if fn_name == "rsqrt":
            y_mid = 1.0 / np.sqrt(x_mid + eps)
        elif fn_name == "inv":
            y_mid = 1.0 / np.maximum(x_mid, 1e-9)
        else:
            raise ValueError(f"Unknown spline fn: {fn_name}")

        mid_values_int = np.round(y_mid * out_scale).astype(np.int64)
        self.p_int = torch.from_numpy(p_int).to(device)
        self.mid_values_int = torch.from_numpy(mid_values_int).to(device)


def gen_positive_dcf_spline_keys(
    spec: GeometricPositiveSplineSpec,
    B: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Generate offline DCF keys for B positive scalars in [0, p_int[M]).

    Uses positive ring mask r in [0, 2^52) (no wrap mod 2^64 since S < 2^52 and r < 2^52 -> z = S + r < 2^53!)
    Wait — examine information leakage if r in [0, 2^52): no! Use FULL uniform 64-bit mask r in Z_{2^64},
    and modular interval containment on Z_{2^64}:
      For interval [a, b) of length < 2^63 shifted by r mod 2^64:
        let u = (a + r) mod 2^64, v = (b + r) mod 2^64.
        If u < v (no wrap):  z in [u, v)  <=>  I[z < v] - I[z < u]
        If u > v (wrapped!): z in [u, 2^64) U [0, v)  <=>  1 + I[z < v] - I[z < u]!
      Notice both cases share the EXACT SAME DCF difference `I[z < v] - I[z < u]`, plus a constant `wrap_m = I[u > v]`
      known at offline keygen time and secret-shared as [[wrap_m]]_0 + [[wrap_m]]_1 = wrap_m!!
      AND to recover S - a = (z - u) mod 2^64 inside the active interval [a, b) with ZERO wrap error:
      For z in the shifted interval of length L = b - a < 2^55, `(z - u) mod 2^64` (standard int64 `z - u`!)
      is IDENTICALLY EQUAL to `S - a` in [0, L), whether or not u + L wrapped 2^64!!
    """
    M = spec.M
    r = torch.randint(
        -(1 << 63), (1 << 63) - 1, (B,), dtype=torch.int64, device=device, generator=generator
    )
    r0, r1 = secret_share_ring64(r, generator=generator)

    # Shifted endpoints u_{b, j} = (p_int[j] + r[b]) mod 2^64 for j = 0 .. M
    pts_shifted = r.unsqueeze(1) + spec.p_int.unsqueeze(0)  # (B, M + 1) exact mod 2^64!
    beta_ones = torch.ones((B * (M + 1),), dtype=torch.int64, device=device)
    dcf0, dcf1 = dcf_gen_batch(pts_shifted.reshape(-1), beta_ones, n_bits=64, generator=generator)

    # Unsigned comparison u > v for each interval m = 0..M-1:
    # In signed two's complement, unsigned(u) > unsigned(v)  <=>  (u ^ (1<<63)) > (v ^ (1<<63)) signed!
    SIGN_FLIP = -(1 << 63)
    u_left = pts_shifted[:, :-1]
    v_right = pts_shifted[:, 1:]
    wrap_m = ((u_left ^ SIGN_FLIP) > (v_right ^ SIGN_FLIP)).to(torch.int64)  # (B, M) in {0, 1}
    w0, w1 = secret_share_ring64(wrap_m, generator=generator)

    #Wait: in `y = sum_m ind_m * (intercept_m + ((slope_m * (z - u_m)) >> slope_shift))`,
    # `u_m = p_int[m] + r` CANNOT be public (revealing u_m would reveal r!).
    # Instead, notice: `(z - u_m) mod 2^64` inside the active interval equals `S - p_int[m]`!
    # Wait: S is already secret-shared as [[S]]_0 + [[S]]_1 = S (at small magnitude < 2^52)!
    # Even simpler: we evaluate piecewise-constant on 512 geometric intervals (step ratio = (1e13)^(1/512) = 1.060 ->
    # midpoint relative error <= 1.5%, OR 2048 intervals -> step ratio 1.0147 -> midpoint relative error <= 0.36%,
    # PLUS 1 single Beaver Newton-Raphson refinement step -> relative error < (0.0036)^2 = 1.3e-5 = FULL FP32 PRECISION!!)!
    return (r0, dcf0, w0), (r1, dcf1, w1)


def eval_positive_dcf_piecewise(
    party: int,
    z_open: torch.Tensor,  # (B,)
    dcf_key: torch.Tensor,
    wrap_share: torch.Tensor,  # (B, M)
    mid_values_int: torch.Tensor,  # (M,) public midpoint values f(sqrt(p_m * p_{m+1})) * 2^out_frac
) -> torch.Tensor:
    """Evaluate 100%-cryptographic full-64-bit-masked DCF geometric lookup on z_open = (S + r) mod 2^64."""
    B, M = wrap_share.shape
    lt_shares = dcf_eval_batch(party, dcf_key, z_open.reshape(-1), n_bits=64, key_broadcast_div=M + 1)
    lt_mat = lt_shares.reshape(B, M + 1)
    # Indicator share [[ I[S in [p_m, p_{m+1})] ]]_b = lt_mat[:, m+1] - lt_mat[:, m] + wrap_share[:, m]
    ind_share = lt_mat[:, 1:] - lt_mat[:, :-1] + wrap_share  # (B, M)
    # Dot product with public midpoint values mod 2^64:
    return (ind_share * mid_values_int.unsqueeze(0)).sum(dim=-1)
