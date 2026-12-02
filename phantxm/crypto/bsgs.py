"""Diagonal packing & Hoisted Baby-Step Giant-Step (BSGS) PTxCT MatMul for RNS-BGV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .bgv import BGVContext, Ciphertext, GaloisKeySet
from .params import BGVParams, DEFAULT_PARAMS


def quantize_weights_int8(W: np.ndarray, bits: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row quantization of FP32/FP16 weight matrix (M, K) -> int8 (levels +/- (2^(bits-1)-1))."""
    qmax = float((1 << (bits - 1)) - 1)
    W_f = np.asarray(W, dtype=np.float32)
    max_abs = np.max(np.abs(W_f), axis=1, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / qmax, 1.0).astype(np.float32)
    W_q = np.clip(np.rint(W_f / scales), -qmax, qmax).astype(np.int8)
    return W_q, scales.squeeze(-1)


def get_half_mode(M: int, K: int, half_N: int = 2048) -> int:
    """Select Half-Ring Zero-Swap mode:
      1 (dup_in):   K <= half_N -> client sends [x, x]; zero cross_diags, 2x faster!
      2 (fold_out): M <= half_N (and K > half_N) -> output [top, bot], client folds top+bot; 2x faster!
      0 (full):     standard N=4096 BSGS with same + cross.
    """
    if K <= half_N:
        return 1
    if M <= half_N:
        return 2
    return 0


def quantize_activation_int(x: np.ndarray, bits: int = 10) -> Tuple[np.ndarray, float]:
    """Symmetric per-token integer quantization of activation vector (K,) -> int32, scale."""
    qmax = (1 << (bits - 1)) - 1  # e.g. 511 for 10-bit
    x_f = np.asarray(x, dtype=np.float32)
    max_abs = float(np.max(np.abs(x_f)))
    scale = max_abs / qmax if max_abs > 0 else 1.0
    x_q = np.clip(np.rint(x_f / scale), -qmax, qmax).astype(np.int32)
    return x_q, scale


def _extract_shifted_diagonals(block: np.ndarray, g: int, b: int) -> np.ndarray:
    """Extract BSGS shifted diagonals for an (H, H) matrix where H = g * b.

    Returns array of shape (b, g, H) where entry [j, k, i] = block[(i - j*g) % H, (i + k) % H].
    Wait: check exact BSGS formula:
      d_r[u] = block[u, (u + r) % H],  r = j*g + k.
      d_tilde_{j,k}[i] = Rot(d_{j*g+k}, -j*g)[i] = d_{j*g+k}[(i - j*g) % H]
                       = block[(i - j*g) % H, (i + k) % H].
    """
    H = g * b
    assert block.shape == (H, H)
    i_idx = np.arange(H, dtype=np.int64)
    out = np.empty((b, g, H), dtype=block.dtype)
    for j in range(b):
        rows = (i_idx - j * g) % H
        for k in range(g):
            cols = (i_idx + k) % H
            out[j, k] = block[rows, cols]
    return out


@dataclass
class BSGSPackedMatrix:
    """A linear weight matrix W (M, K) packed into 2-row BSGS diagonals for RNS-BGV.

    Block grid:
      n_out_ct = ceil(M / N)   (each output CT holds 2*H = N outputs)
      n_in_ct  = ceil(K / N)   (each input CT holds 2*H = N inputs)

    Raw INT8 diagonals have shape:
      same_diags:  (n_out_ct, n_in_ct, b, g, N) int8   # [diag(W00), diag(W11)]
      cross_diags: (n_out_ct, n_in_ct, b, g, N) int8   # [diag(W01), diag(W10)]

    Optionally pre-encoded to NTT domain (num_q limbs) for instant matmul, OR kept
    compact in INT8 for on-the-fly lifting on GPU/CPU.
    """

    M: int
    K: int
    w_scales: np.ndarray            # (M,) float32 per-row scales (kept on client!)
    same_diags: np.ndarray          # (n_out_ct, n_in_ct, b, g, N) int8
    cross_diags: np.ndarray         # (n_out_ct, n_in_ct, b, g, N) int8
    same_ntt: np.ndarray | None = None   # optional pre-encoded uint32/uint64
    cross_ntt: np.ndarray | None = None
    half_mode: int = 0              # 0=full, 1=dup_in (K<=2048), 2=fold_out (M<=2048)

    @property
    def n_out_ct(self) -> int:
        return self.same_diags.shape[0]

    @property
    def n_in_ct(self) -> int:
        return self.same_diags.shape[1]


def pack_linear_matrix(
    W_int8: np.ndarray,
    w_scales: np.ndarray,
    params: BGVParams = DEFAULT_PARAMS,
    pre_encode_ctx: BGVContext | None = None,
    use_half_ring: bool = False,
) -> BSGSPackedMatrix:
    """Pack an INT8 matrix (M, K) into 2-row BSGS diagonals (optionally pre-NTT'd)."""
    M, K = W_int8.shape
    N = params.N
    H = params.half_N
    g, b = params.baby_steps, params.giant_steps

    half_mode = get_half_mode(M, K, H) if use_half_ring else 0
    n_out_ct = (M + N - 1) // N
    n_in_ct = (K + N - 1) // N

    # Zero-pad W_int8 to (n_out_ct * N, n_in_ct * N)
    W_pad = np.zeros((n_out_ct * N, n_in_ct * N), dtype=np.int8)
    W_pad[:M, :K] = W_int8

    same_diags = np.empty((n_out_ct, n_in_ct, b, g, N), dtype=np.int8)
    cross_diags = np.zeros((n_out_ct, n_in_ct, b, g, N), dtype=np.int8)

    for om in range(n_out_ct):
        r0 = om * N
        r1 = r0 + H
        for ik in range(n_in_ct):
            c0 = ik * N
            c1 = c0 + H
            if half_mode == 1:
                # K <= H: input is [x, x]; top computes W_top@x, bot computes W_bot@x
                W_top = W_pad[r0 : r0 + H, :H]
                W_bot = W_pad[r1 : r1 + H, :H]
                same_diags[om, ik, :, :, :H] = _extract_shifted_diagonals(W_top, g, b)
                same_diags[om, ik, :, :, H:] = _extract_shifted_diagonals(W_bot, g, b)
            elif half_mode == 2:
                # M <= H: input is [h_left, h_right]; top computes W_left@h_left, bot computes W_right@h_right
                W_left = W_pad[:H, c0 : c0 + H]
                W_right = W_pad[:H, c1 : c1 + H]
                same_diags[om, ik, :, :, :H] = _extract_shifted_diagonals(W_left, g, b)
                same_diags[om, ik, :, :, H:] = _extract_shifted_diagonals(W_right, g, b)
            else:
                W00 = W_pad[r0 : r0 + H, c0 : c0 + H]
                W01 = W_pad[r0 : r0 + H, c1 : c1 + H]
                W10 = W_pad[r1 : r1 + H, c0 : c0 + H]
                W11 = W_pad[r1 : r1 + H, c1 : c1 + H]
                same_diags[om, ik, :, :, :H] = _extract_shifted_diagonals(W00, g, b)
                same_diags[om, ik, :, :, H:] = _extract_shifted_diagonals(W11, g, b)
                cross_diags[om, ik, :, :, :H] = _extract_shifted_diagonals(W01, g, b)
                cross_diags[om, ik, :, :, H:] = _extract_shifted_diagonals(W10, g, b)

    same_ntt = None
    cross_ntt = None
    if pre_encode_ctx is not None:
        same_ntt = pre_encode_ctx.encode_plaintext_ntt(same_diags).astype(np.uint32)
        if half_mode == 0:
            cross_ntt = pre_encode_ctx.encode_plaintext_ntt(cross_diags).astype(np.uint32)

    return BSGSPackedMatrix(
        M=M,
        K=K,
        w_scales=w_scales.astype(np.float32),
        same_diags=same_diags,
        cross_diags=cross_diags,
        same_ntt=same_ntt,
        cross_ntt=cross_ntt,
        half_mode=half_mode,
    )


def compute_baby_steps(
    ctx: BGVContext,
    ct_x: Ciphertext,
    gks: GaloisKeySet,
    need_swap: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute hoisted baby-step rotations for ct_x (and optionally Swap(ct_x))."""
    p = ctx.params
    g = p.baby_steps

    d_ntt = ctx.hoist_decompose(ct_x.c1)
    baby_c0 = np.empty((g, p.num_q, p.N), dtype=np.uint64)
    baby_c1 = np.empty((g, p.num_q, p.N), dtype=np.uint64)
    baby_c0[0], baby_c1[0] = ct_x.c0, ct_x.c1

    swap_c0 = None
    swap_c1 = None
    if need_swap:
        ct_swap = ctx.rotate_from_hoisted(ct_x, d_ntt, -1, gks.keys[-1])
        d_swap_ntt = ctx.hoist_decompose(ct_swap.c1)
        swap_c0 = np.empty((g, p.num_q, p.N), dtype=np.uint64)
        swap_c1 = np.empty((g, p.num_q, p.N), dtype=np.uint64)
        swap_c0[0], swap_c1[0] = ct_swap.c0, ct_swap.c1

    for k in range(1, g):
        gk = gks.keys[k]
        r = ctx.rotate_from_hoisted(ct_x, d_ntt, k, gk)
        baby_c0[k], baby_c1[k] = r.c0, r.c1
        if need_swap:
            rs = ctx.rotate_from_hoisted(ct_swap, d_swap_ntt, k, gk)
            swap_c0[k], swap_c1[k] = rs.c0, rs.c1

    return baby_c0, baby_c1, swap_c0, swap_c1


def _safe_mod_mac(acc0: np.ndarray, acc1: np.ndarray, w: np.ndarray, b0: np.ndarray, b1: np.ndarray, q_primes: Tuple[int, ...]) -> None:
    """Overflow-safe chunked uint64 MAC (handles up to 30-bit primes with zero overflow)."""
    n = w.shape[0]
    for s0 in range(0, n, 4):
        s1 = min(s0 + 4, n)
        acc0 += np.sum(w[s0:s1] * b0[s0:s1], axis=0)
        acc1 += np.sum(w[s0:s1] * b1[s0:s1], axis=0)
        for l, ql in enumerate(q_primes):
            acc0[l] %= ql
            acc1[l] %= ql


def bsgs_matmul(
    ctx: BGVContext,
    packed: BSGSPackedMatrix,
    ct_inputs: List[Ciphertext],
    gks: GaloisKeySet,
    precomputed_babies: List[Tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]] | None = None,
) -> List[Ciphertext]:
    """Compute encrypted Y = W_int8 @ X via Hoisted BSGS in RNS-BGV (supports full & half-ring)."""
    p = ctx.params
    g, b = p.baby_steps, p.giant_steps
    assert len(ct_inputs) == packed.n_in_ct
    need_swap = packed.half_mode == 0

    if precomputed_babies is None:
        babies = [compute_baby_steps(ctx, ct, gks, need_swap=need_swap) for ct in ct_inputs]
    else:
        babies = precomputed_babies

    outputs: List[Ciphertext] = []
    for om in range(packed.n_out_ct):
        y_c0 = np.zeros((p.num_q, p.N), dtype=np.uint64)
        y_c1 = np.zeros((p.num_q, p.N), dtype=np.uint64)

        for j in range(b):
            acc_c0 = np.zeros((p.num_q, p.N), dtype=np.uint64)
            acc_c1 = np.zeros((p.num_q, p.N), dtype=np.uint64)

            for ik in range(packed.n_in_ct):
                bc0, bc1, sc0, sc1 = babies[ik]
                if packed.same_ntt is not None:
                    w_same = packed.same_ntt[om, ik, j].astype(np.uint64)
                    _safe_mod_mac(acc_c0, acc_c1, w_same, bc0, bc1, p.q_primes)
                    if need_swap and packed.cross_ntt is not None:
                        w_cross = packed.cross_ntt[om, ik, j].astype(np.uint64)
                        _safe_mod_mac(acc_c0, acc_c1, w_cross, sc0, sc1, p.q_primes)
                else:
                    s_diags = packed.same_diags[om, ik, j]
                    nz_s = np.flatnonzero(np.any(s_diags, axis=1))
                    if nz_s.size > 0:
                        w_same = ctx.encode_plaintext_ntt(s_diags[nz_s])
                        _safe_mod_mac(acc_c0, acc_c1, w_same, bc0[nz_s], bc1[nz_s], p.q_primes)
                    if need_swap:
                        c_diags = packed.cross_diags[om, ik, j]
                        nz_c = np.flatnonzero(np.any(c_diags, axis=1))
                        if nz_c.size > 0:
                            w_cross = ctx.encode_plaintext_ntt(c_diags[nz_c])
                            _safe_mod_mac(acc_c0, acc_c1, w_cross, sc0[nz_c], sc1[nz_c], p.q_primes)

            if not np.any(acc_c0) and not np.any(acc_c1):
                continue
            step_ct = Ciphertext(c0=acc_c0, c1=acc_c1)
            if j > 0:
                step_ct = ctx.rotate(step_ct, j * g, gks.keys[j * g])

            for l, ql in enumerate(p.q_primes):
                y_c0[l] = (y_c0[l] + step_ct.c0[l]) % ql
                y_c1[l] = (y_c1[l] + step_ct.c1[l]) % ql

        outputs.append(Ciphertext(c0=y_c0, c1=y_c1))

    return outputs
