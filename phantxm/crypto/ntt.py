"""Vectorized negacyclic NTT/iNTT and BGV SIMD slot encoding for X^N + 1."""

from __future__ import annotations

import numpy as np


def _bit_reverse_indices(n: int) -> np.ndarray:
    bits = n.bit_length() - 1
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for _ in range(bits):
        rev = (rev << 1) | (idx & 1)
        idx >>= 1
    return rev


class NTTPlan:
    """Negacyclic NTT plan modulo p where p = 1 (mod 2N).

    Computes evaluations at primitive 2N-th roots of unity psi^(2k+1) in
    bit-reversed order (standard Harvey / Cooley-Tukey forward, Gentleman-Sande inverse).
    Works on batched arrays of shape (..., N) with uint64 arithmetic.
    """

    def __init__(self, N: int, p: int, psi: int) -> None:
        assert N & (N - 1) == 0
        assert (p - 1) % (2 * N) == 0
        assert pow(psi, N, p) == p - 1, f"psi={psi} is not a primitive 2N-th root mod {p}"

        self.N = N
        self.p = p
        self.psi = psi
        self.psi_inv = pow(psi, -1, p)
        self.n_inv = pow(N, -1, p)

        rev = _bit_reverse_indices(N)
        self.rev = rev

        # Precompute psi^rev[i] and psi_inv^rev[i] for Cooley-Tukey / Gentleman-Sande
        psi_pows = np.empty(N, dtype=np.uint64)
        psi_inv_pows = np.empty(N, dtype=np.uint64)
        cur = 1
        cur_inv = 1
        for i in range(N):
            psi_pows[i] = cur
            psi_inv_pows[i] = cur_inv
            cur = (cur * psi) % p
            cur_inv = (cur_inv * self.psi_inv) % p

        self.psi_br = psi_pows[rev]
        self.psi_inv_br = psi_inv_pows[rev]

        # Precompute stage twiddles for fast vectorized NumPy butterfly stages
        self.fwd_twiddles = []
        m = 1
        while m < N:
            # At stage m, there are m blocks of size 2*t where t = N // (2*m)
            # Twiddle for block i is psi_br[m + i]
            self.fwd_twiddles.append(self.psi_br[m : 2 * m].copy())
            m <<= 1

        self.inv_twiddles = []
        m = N >> 1
        while m >= 1:
            self.inv_twiddles.append(self.psi_inv_br[m : 2 * m].copy())
            m >>= 1

    def forward(self, a: np.ndarray) -> np.ndarray:
        """Negacyclic forward NTT: input standard-order coeffs -> bit-reversed NTT evals."""
        p = self.p
        N = self.N
        orig_shape = a.shape
        assert orig_shape[-1] == N
        x = (np.asarray(a, dtype=np.uint64) % p).reshape(-1, N).copy()
        B = x.shape[0]

        t = N >> 1
        m = 1
        for tw in self.fwd_twiddles:
            # Reshape to (B, m, 2, t)
            v = x.reshape(B, m, 2, t)
            u = v[:, :, 0, :]
            w = (v[:, :, 1, :] * tw[None, :, None]) % p
            s = u + w
            s = np.where(s >= p, s - p, s)
            d = np.where(u >= w, u - w, u + p - w)
            v[:, :, 0, :] = s
            v[:, :, 1, :] = d
            m <<= 1
            t >>= 1

        return x.reshape(orig_shape)

    def inverse(self, a: np.ndarray) -> np.ndarray:
        """Negacyclic inverse NTT: bit-reversed NTT evals -> standard-order coeffs."""
        p = self.p
        N = self.N
        orig_shape = a.shape
        assert orig_shape[-1] == N
        x = (np.asarray(a, dtype=np.uint64) % p).reshape(-1, N).copy()
        B = x.shape[0]

        t = 1
        m = N >> 1
        for tw in self.inv_twiddles:
            v = x.reshape(B, m, 2, t)
            u = v[:, :, 0, :]
            w = v[:, :, 1, :]
            s = u + w
            s = np.where(s >= p, s - p, s)
            d = np.where(u >= w, u - w, u + p - w)
            d = (d * tw[None, :, None]) % p
            v[:, :, 0, :] = s
            v[:, :, 1, :] = d
            t <<= 1
            m >>= 1

        x = (x * self.n_inv) % p
        return x.reshape(orig_shape)


class SlotEncoder:
    """Canonical 2 x (N/2) BGV SIMD slot encoder/decoder modulo t.

    Maps a vector of N slots arranged as [row0 (0..N/2-1), row1 (N/2..N-1)]
    into R_t = Z_t[X]/(X^N + 1) such that:
      - Galois automorphism X -> X^{5^k} cyclically left-shifts BOTH rows by k
      - Galois automorphism X -> X^{-1} swaps row0 and row1
    """

    def __init__(self, N: int, t: int, psi_t: int) -> None:
        self.N = N
        self.half_N = N // 2
        self.t = t
        self.ntt_t = NTTPlan(N, t, psi_t)

        # In our Cooley-Tukey NTT, output index j holds evaluation at psi^(2*rev[j] + 1).
        # Build inverse lookup: odd exponent e in {1,3,...,2N-1} -> NTT index j.
        exp_to_ntt = np.empty(2 * N, dtype=np.int64)
        for j in range(N):
            e = (2 * int(self.ntt_t.rev[j]) + 1) % (2 * N)
            exp_to_ntt[e] = j

        # Slot layout:
        #   slot k         (0 <= k < N/2) corresponds to root psi^(5^k mod 2N)
        #   slot N/2 + k   (0 <= k < N/2) corresponds to root psi^(-5^k mod 2N)
        # Check action of psi_g (X -> X^g) on slot k:
        #   f(X^g) evaluated at psi^(5^k) = f(psi^(g * 5^k)).
        #   For g = 5^r: f(psi^(5^(k+r))) = slot (k + r) mod (N/2) -> LEFT SHIFT by r!
        #   For g = 2N - 1 = -1: f(psi^(-5^k)) = slot (N/2 + k) -> ROW SWAP!
        slot_to_ntt = np.empty(N, dtype=np.int64)
        p5 = 1
        mod2n = 2 * N
        for k in range(self.half_N):
            slot_to_ntt[k] = exp_to_ntt[p5]
            slot_to_ntt[self.half_N + k] = exp_to_ntt[(mod2n - p5) % mod2n]
            p5 = (p5 * 5) % mod2n

        self.slot_to_ntt = slot_to_ntt
        # Inverse permutation: ntt_idx -> slot_idx
        self.ntt_to_slot = np.argsort(slot_to_ntt)

    def encode(self, slots: np.ndarray) -> np.ndarray:
        """Encode signed or unsigned integer slots (..., N) mod t -> polynomial coeffs in [0, t)."""
        arr = np.asarray(slots, dtype=np.int64)
        assert arr.shape[-1] == self.N
        mod_slots = np.mod(arr, self.t).astype(np.uint64)
        # Place slot values into their corresponding NTT evaluation positions
        ntt_evals = mod_slots[..., self.ntt_to_slot]
        return self.ntt_t.inverse(ntt_evals)

    def decode(self, poly: np.ndarray, signed: bool = True) -> np.ndarray:
        """Decode polynomial coeffs (..., N) mod t -> SIMD slot values."""
        ntt_evals = self.ntt_t.forward(poly)
        slots = ntt_evals[..., self.slot_to_ntt]
        if not signed:
            return slots
        half_t = self.t // 2
        signed_slots = slots.astype(np.int64)
        signed_slots = np.where(signed_slots > half_t, signed_slots - self.t, signed_slots)
        return signed_slots


def galois_element_for_step(N: int, step: int) -> int:
    """Return Galois element g mod 2N:
      - step >= 0: g =  5^step mod 2N          (cyclic left shift by `step`)
      - step <  0: g = -5^(-step - 1) mod 2N   (row swap composed with left shift by `-step - 1`)
    So step == -1 is pure row swap (2N - 1), step == -2 is swap + shift 1, etc.
    """
    mod2n = 2 * N
    if step < 0:
        shift = (-step - 1) % (N // 2)
        return (mod2n - pow(5, shift, mod2n)) % mod2n
    return pow(5, step % (N // 2), mod2n)


def build_ntt_automorphism_perm(ntt_plan: NTTPlan, g: int) -> np.ndarray:
    """Return permutation idx such that apply_automorphism_ntt(a_ntt) = a_ntt[..., idx].

    For f(X) with f_ntt[j] = f(psi^{e_j}), (psi_g(f))(psi^{e_j}) = f(psi^{g * e_j mod 2N}).
    Because NTT domain is isomorphic to evaluations at primitive 2N-th roots,
    automorphism in NTT domain is a PURE INDEX PERMUTATION (no sign flips!).
    """
    N = ntt_plan.N
    mod2n = 2 * N
    exp_to_ntt = np.empty(mod2n, dtype=np.int64)
    for j in range(N):
        e = (2 * int(ntt_plan.rev[j]) + 1) % mod2n
        exp_to_ntt[e] = j

    perm = np.empty(N, dtype=np.int64)
    for j in range(N):
        e = (2 * int(ntt_plan.rev[j]) + 1) % mod2n
        perm[j] = exp_to_ntt[(g * e) % mod2n]
    return perm


def apply_automorphism_coeff(poly: np.ndarray, g: int, p: int) -> np.ndarray:
    """Apply X -> X^g mod (X^N + 1) directly in coefficient domain modulo p."""
    N = poly.shape[-1]
    mod2n = 2 * N
    idx = (np.arange(N, dtype=np.int64) * g) % mod2n
    neg = idx >= N
    dst = np.where(neg, idx - N, idx)
    out = np.zeros_like(poly, dtype=np.uint64)
    vals = np.asarray(poly, dtype=np.uint64) % p
    neg_vals = np.where(vals == 0, 0, p - vals)
    out[..., dst] = np.where(neg, neg_vals, vals)
    return out
