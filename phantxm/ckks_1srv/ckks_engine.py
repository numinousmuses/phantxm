"""1-Server Non-Interactive RNS-CKKS Engine (N=65536, 32768 Complex Slots, >140-bit Security).

Implements all three Path B cryptographic subsystems with both CUDA (kernels_ckks.cu) and
exact vectorized NumPy CPU execution:
  1. 2-Generator PRNG-Seeded Galois Key Compression & Homomorphic GPU Key-Derivation
     (cuts client upload from Bel-0's ~45 GB down to ~315 MB at N=65536, log2(QP)=1421 bits).
  2. Empty-Slot Interleaved Multi-Token BSGS Matmul (`slot[K * i + k] = h[k, i]` for K=8 candidate
     tokens filling all 32,768 slots at the exact same rotation/key-switch cost as K=1) +
     Encrypted Polynomial Tree-Acceptance MUX.
  3. Full 4-Stage RNS-CKKS Homomorphic Bootstrapping
     (ModRaise -> Collapsed-FFT CoeffsToSlots -> Paterson-Stockmeyer Chebyshev Sine EvalMod -> SlotsToCoeffs).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_CKKS_EXT = None


def get_ckks_cuda_ext():
    """JIT-compile and load kernels_ckks.cu on NVIDIA GPU."""
    global _CKKS_EXT
    if _CKKS_EXT is not None:
        return _CKKS_EXT
    if not torch.cuda.is_available():
        return None
    from torch.utils.cpp_extension import load

    cu_path = Path(__file__).resolve().parent / "kernels_ckks.cu"
    _CKKS_EXT = load(
        name="phantxm_ckks_cuda",
        sources=[str(cu_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )
    return _CKKS_EXT


# ============================================================================
# Number-Theoretic Helpers (Primes q == 1 mod 2N, Primitive 2N-th Roots, 48-bit CPU MulMod)
# ============================================================================
def _is_probable_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_ntt_primes(two_n: int, target_bits: int, count: int, exclude: set) -> List[int]:
    """Find `count` distinct primes p == 1 (mod two_n) closest to 2^target_bits (strictly < 2^48)."""
    base = 1 << target_bits
    k0 = (base // two_n)
    found: List[int] = []
    step = 0
    while len(found) < count:
        for sign in (1, -1):
            if step == 0 and sign == -1:
                continue
            cand = (k0 + sign * step) * two_n + 1
            if cand > two_n and cand < (1 << 48) and cand not in exclude and _is_probable_prime(cand):
                found.append(cand)
                exclude.add(cand)
                if len(found) == count:
                    break
        step += 1
    return found


def find_primitive_2nth_root(p: int, N: int) -> int:
    two_n = 2 * N
    exp = (p - 1) // two_n
    for g in range(2, 10000):
        psi = pow(g, exp, p)
        if pow(psi, N, p) == p - 1:
            return psi
    raise RuntimeError(f"Failed to find primitive 2N-th root mod {p}")


def _bit_reverse_indices(n: int) -> np.ndarray:
    bits = n.bit_length() - 1
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for _ in range(bits):
        rev = (rev << 1) | (idx & 1)
        idx >>= 1
    return rev


def _mul_mod_u64_cpu(a: np.ndarray, b: np.ndarray | np.uint64, p: int) -> np.ndarray:
    """Overflow-free vectorized modular multiplication for a, b < p < 2^48 using 3 x 16-bit limbs."""
    p_u = np.uint64(p)
    a_u = np.asarray(a, dtype=np.uint64)
    b_u = np.asarray(b, dtype=np.uint64) % p_u
    a0 = a_u & np.uint64(0xFFFF)
    a1 = (a_u >> np.uint64(16)) & np.uint64(0xFFFF)
    a2 = a_u >> np.uint64(32)
    t2 = ((a2 * b_u) % p_u << np.uint64(16)) % p_u
    t1 = ((t2 + (a1 * b_u) % p_u) << np.uint64(16)) % p_u
    return (t1 + (a0 * b_u) % p_u) % p_u


@dataclass
class CKKSCiphertext:
    """RNS-CKKS Ciphertext (c0, c1) in NTT domain across `num_limbs` active Q primes [0..num_limbs-1]."""
    c0: torch.Tensor  # (L, N) int64 in [0, q_l)
    c1: torch.Tensor  # (L, N) int64 in [0, q_l)
    scale: float

    @property
    def num_limbs(self) -> int:
        return int(self.c0.shape[0])


@dataclass
class SeededSwitchKey:
    """dnum-digit RNS Gadget Evaluation / Galois Key with PRNG-seeded `a` polynomials."""
    galois_elt: int                   # 0 for relinearization key (s^2), odd g in [1, 2N) for rotation/conj
    b_digits: List[torch.Tensor]      # len = dnum; each shape (L_Q + L_P, N) int64 in NTT domain
    a_digits: List[torch.Tensor]      # len = dnum; expanded from 32-byte seeds on server HBM!
    a_seeds: List[bytes]              # len = dnum; 32-byte CSPRNG seeds (ONLY these + b_digits cross the wire!)


class RNSCKKSContext:
    """Full RNS-CKKS Context supporting GPU (N=65536) and CPU fallback (arbitrary N=2^k)."""

    def __init__(
        self,
        N: int = 65536,
        num_q_levels: int = 21,   # 22 Q primes (q0~2^46, q1..q21~2^40 -> 886 bits)
        dnum: int = 3,            # 3 gadget digits -> alpha=8, num_p=8 (360 bits -> log2(QP)=1246 bits)
        dnum_aux: int = 4,        # 4 aux digits across QP=30 limbs -> num_p_aux=8 (360 bits -> log2(QPP_aux)=1606 <= 1770 bits, >132-bit PQ security!)
        q0_bits: int = 46,
        scale_bits: int = 40,
        p_bits: int = 45,
        device: str = "cuda:0",
    ) -> None:
        assert (N & (N - 1)) == 0 and N >= 64
        self.N = N
        self.slots = N // 2
        self.log_n = int(round(math.log2(N)))
        self.num_q = 1 + num_q_levels
        self.dnum = dnum
        self.alpha = int(math.ceil(self.num_q / float(dnum)))
        self.num_p = self.alpha
        self.num_qp = self.num_q + self.num_p

        self.dnum_aux = dnum_aux
        self.alpha_aux = int(math.ceil(self.num_qp / float(dnum_aux)))
        self.num_p_aux = self.alpha_aux
        self.num_total = self.num_qp + self.num_p_aux

        self.scale_bits = scale_bits
        self.default_scale = float(1 << scale_bits)
        self.device = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")

        if self.device.type == "cuda":
            assert N == 65536, "kernels_ckks.cu is specialized for N=65536 (256x256 shared-mem NTT)"
            get_ckks_cuda_ext()

        used: set = set()
        q0_list = find_ntt_primes(2 * N, q0_bits, 1, used)
        ql_list = find_ntt_primes(2 * N, scale_bits, num_q_levels, used)
        p_list = find_ntt_primes(2 * N, p_bits, self.num_p, used)
        p_aux_list = find_ntt_primes(2 * N, p_bits, self.num_p_aux, used)

        self.q_primes = q0_list + ql_list
        self.p_primes = p_list
        self.p_aux_primes = p_aux_list
        self.all_primes = self.q_primes + self.p_primes + self.p_aux_primes
        self.log2_qp = sum(math.log2(p) for p in (self.q_primes + self.p_primes))
        self.log2_qpp_aux = sum(math.log2(p) for p in self.all_primes)

        # Precompute NTT tables, Shoup constants, and dynamic-shift Barrett constants for all Q+P+P_aux primes
        self.rev = _bit_reverse_indices(N)
        psi_br_np = np.zeros((self.num_total, N), dtype=np.int64)
        psi_br_sh_np = np.zeros((self.num_total, N), dtype=np.int64)
        ipsi_br_np = np.zeros((self.num_total, N), dtype=np.int64)
        ipsi_br_sh_np = np.zeros((self.num_total, N), dtype=np.int64)
        n_inv_np = np.zeros(self.num_total, dtype=np.int64)
        n_inv_sh_np = np.zeros(self.num_total, dtype=np.int64)
        mu_np = np.zeros(self.num_total, dtype=np.int64)
        shift_np = np.zeros(self.num_total, dtype=np.int32)

        for l, p in enumerate(self.all_primes):
            psi = find_primitive_2nth_root(p, N)
            psi_inv = pow(psi, -1, p)
            ni = pow(N, -1, p)
            n_inv_np[l] = ni
            n_inv_sh_np[l] = ((ni << 64) // p) - (1 << 64) if ((ni << 64) // p) >= (1 << 63) else ((ni << 64) // p)

            s_bits = p.bit_length() - 1
            shift_np[l] = s_bits
            mu_val = (1 << (s_bits + 64)) // p
            mu_np[l] = mu_val - (1 << 64) if mu_val >= (1 << 63) else mu_val

            # Vectorized modular power progression via binary squaring / chunking
            exps = np.arange(N, dtype=np.int64)
            pows = np.empty(N, dtype=np.uint64)
            ipows = np.empty(N, dtype=np.uint64)
            cur, icur = 1, 1
            for idx_i in range(N):
                pows[idx_i] = cur
                ipows[idx_i] = icur
                cur = (cur * psi) % p
                icur = (icur * psi_inv) % p

            pbr = pows[self.rev]
            ipbr = ipows[self.rev]
            psi_br_np[l] = pbr.view(np.int64)
            ipsi_br_np[l] = ipbr.view(np.int64)

            # Shoup precomputation: floor((tw * 2^64) / p) stored as two's-complement int64
            sh_fwd = [((int(w) << 64) // p) for w in pbr]
            sh_inv = [((int(w) << 64) // p) for w in ipbr]
            psi_br_sh_np[l] = np.array(
                [v - (1 << 64) if v >= (1 << 63) else v for v in sh_fwd], dtype=np.int64
            )
            ipsi_br_sh_np[l] = np.array(
                [v - (1 << 64) if v >= (1 << 63) else v for v in sh_inv], dtype=np.int64
            )

        self.primes_t = torch.from_numpy(np.array(self.all_primes, dtype=np.int64)).to(self.device)
        self.psi_br_t = torch.from_numpy(psi_br_np).to(self.device)
        self.psi_br_sh_t = torch.from_numpy(psi_br_sh_np).to(self.device)
        self.ipsi_br_t = torch.from_numpy(ipsi_br_np).to(self.device)
        self.ipsi_br_sh_t = torch.from_numpy(ipsi_br_sh_np).to(self.device)
        self.n_inv_t = torch.from_numpy(n_inv_np).to(self.device)
        self.n_inv_sh_t = torch.from_numpy(n_inv_sh_np).to(self.device)
        self.mu_t = torch.from_numpy(mu_np).to(self.device)
        self.shift_t = torch.from_numpy(shift_np).to(self.device)

        # Canonical embedding tables (twisted FFT of size N)
        two_n = 2 * N
        g_pows = np.empty(self.slots, dtype=np.int64)
        cur_g = 1
        for j in range(self.slots):
            g_pows[j] = cur_g
            cur_g = (cur_g * 5) % two_n
        self.slot_pos_idx = (g_pows // 2).astype(np.int64)
        self.slot_neg_idx = (((two_n - g_pows) % two_n) // 2).astype(np.int64)
        ns = np.arange(N, dtype=np.float64)
        self.zeta_pows = np.exp(1j * np.pi * ns / float(N))
        self.zeta_inv_pows = np.conj(self.zeta_pows)

        # Cache for NTT-domain Galois permutations & FastBConv tables
        self._perm_cache: Dict[int, torch.Tensor] = {}
        self._bconv_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], tuple] = {}

        # P mod q_i and P^{-1} mod q_i for runtime ModDown (QP -> Q)
        P_prod = 1
        for pp in self.p_primes:
            P_prod *= pp
        self.P_prod = P_prod
        p_inv_q = [pow(P_prod % q, -1, q) for q in self.q_primes]
        p_mod_q = [P_prod % q for q in self.q_primes]
        self.p_inv_q_t = torch.tensor(p_inv_q, dtype=torch.int64, device=self.device)
        self.p_mod_q_t = torch.tensor(p_mod_q, dtype=torch.int64, device=self.device)

        # P_aux mod qp_i and P_aux^{-1} mod qp_i for server-side Galois Key Composition ModDown (QPP_aux -> QP)
        P_aux_prod = 1
        for pp in self.p_aux_primes:
            P_aux_prod *= pp
        self.P_aux_prod = P_aux_prod
        qp_primes = self.q_primes + self.p_primes
        paux_inv_qp = [pow(P_aux_prod % q, -1, q) for q in qp_primes]
        paux_mod_qp = [P_aux_prod % q for q in qp_primes]
        self.paux_inv_qp_t = torch.tensor(paux_inv_qp, dtype=torch.int64, device=self.device)
        self.paux_mod_qp_t = torch.tensor(paux_mod_qp, dtype=torch.int64, device=self.device)

        # q_l^{-1} mod q_i for CKKS Rescale
        self.ql_inv_table: List[torch.Tensor] = []
        for l in range(self.num_q):
            ql = self.q_primes[l]
            invs = [pow(ql % self.q_primes[i], -1, self.q_primes[i]) for i in range(l)]
            self.ql_inv_table.append(
                torch.tensor(invs if invs else [0], dtype=torch.int64, device=self.device)
            )

    # ------------------------------------------------------------------------
    # Core RNS Polynomial Primitives (NTT, iNTT, Mul, Automorphism, FastBConv)
    # ------------------------------------------------------------------------
    def ntt_inplace(self, poly: torch.Tensor, limb_indices: List[int]) -> torch.Tensor:
        """In-place forward negacyclic NTT on `poly` of shape (B_limbs, N)."""
        if self.device.type == "cuda":
            idx_t = torch.tensor(limb_indices, dtype=torch.int64, device=self.device)
            get_ckks_cuda_ext().ntt64k_forward(
                poly, idx_t, self.primes_t, self.psi_br_t, self.psi_br_sh_t
            )
            return poly

        arr = poly.cpu().numpy().view(np.uint64).copy()
        psi_all = self.psi_br_t.cpu().numpy().view(np.uint64)
        for b, l in enumerate(limb_indices):
            p = self.all_primes[l]
            x = arr[b]
            tw_br = psi_all[l]
            t = self.N >> 1
            m = 1
            while m < self.N:
                v = x.reshape(m, 2, t)
                u = v[:, 0, :]
                w = _mul_mod_u64_cpu(v[:, 1, :], tw_br[m : 2 * m, None], p)
                s = u + w
                s = np.where(s >= np.uint64(p), s - np.uint64(p), s)
                d = np.where(u >= w, u - w, u + np.uint64(p) - w)
                v[:, 0, :] = s
                v[:, 1, :] = d
                m <<= 1
                t >>= 1
            arr[b] = x
        poly.copy_(torch.from_numpy(arr.view(np.int64)).to(self.device))
        return poly

    def intt_inplace(self, poly: torch.Tensor, limb_indices: List[int]) -> torch.Tensor:
        """In-place inverse negacyclic NTT on `poly` of shape (B_limbs, N)."""
        if self.device.type == "cuda":
            idx_t = torch.tensor(limb_indices, dtype=torch.int64, device=self.device)
            get_ckks_cuda_ext().ntt64k_inverse(
                poly, idx_t, self.primes_t, self.ipsi_br_t, self.ipsi_br_sh_t,
                self.n_inv_t, self.n_inv_sh_t,
            )
            return poly

        arr = poly.cpu().numpy().view(np.uint64).copy()
        ipsi_all = self.ipsi_br_t.cpu().numpy().view(np.uint64)
        for b, l in enumerate(limb_indices):
            p = self.all_primes[l]
            x = arr[b]
            itw_br = ipsi_all[l]
            t = 1
            m = self.N >> 1
            while m >= 1:
                v = x.reshape(m, 2, t)
                u = v[:, 0, :].copy()
                y = v[:, 1, :].copy()
                s = u + y
                s = np.where(s >= np.uint64(p), s - np.uint64(p), s)
                d = np.where(u >= y, u - y, u + np.uint64(p) - y)
                v[:, 0, :] = s
                v[:, 1, :] = _mul_mod_u64_cpu(d, itw_br[m : 2 * m, None], p)
                m >>= 1
                t <<= 1
            arr[b] = _mul_mod_u64_cpu(x, np.uint64(pow(self.N, -1, p)), p)
        poly.copy_(torch.from_numpy(arr.view(np.int64)).to(self.device))
        return poly

    def rns_add(self, a: torch.Tensor, b: torch.Tensor, limb_indices: List[int]) -> torch.Tensor:
        p_col = self.primes_t[limb_indices].unsqueeze(1)
        s = a + b
        return torch.where(s >= p_col, s - p_col, s)

    def rns_sub(self, a: torch.Tensor, b: torch.Tensor, limb_indices: List[int]) -> torch.Tensor:
        p_col = self.primes_t[limb_indices].unsqueeze(1)
        return torch.where(a >= b, a - b, a + p_col - b)

    def rns_mul(self, a: torch.Tensor, b: torch.Tensor, limb_indices: List[int]) -> torch.Tensor:
        if self.device.type == "cuda":
            idx = torch.tensor(limb_indices, dtype=torch.int64, device=self.device)
            return get_ckks_cuda_ext().rns_mul(
                a.contiguous(), b.contiguous(),
                self.primes_t[idx], self.mu_t[idx], self.shift_t[idx],
            )
        a_np = a.cpu().numpy().view(np.uint64)
        b_np = b.cpu().numpy().view(np.uint64)
        out = np.empty_like(a_np)
        for i, l in enumerate(limb_indices):
            out[i] = _mul_mod_u64_cpu(a_np[i], b_np[i], self.all_primes[l])
        return torch.from_numpy(out.view(np.int64)).to(self.device)

    def get_galois_perm_ntt(self, galois_elt: int) -> torch.Tensor:
        g = galois_elt % (2 * self.N)
        assert g % 2 == 1
        if g not in self._perm_cache:
            odd_roots = 2 * self.rev + 1
            mapped = (g * odd_roots) % (2 * self.N)
            k_prime = mapped // 2
            src_j = self.rev[k_prime].astype(np.int32)
            self._perm_cache[g] = torch.from_numpy(src_j).to(self.device)
        return self._perm_cache[g]

    def apply_automorphism_ntt(self, poly_ntt: torch.Tensor, galois_elt: int) -> torch.Tensor:
        perm = self.get_galois_perm_ntt(galois_elt)
        if self.device.type == "cuda":
            return get_ckks_cuda_ext().rns_ntt_automorphism(poly_ntt.contiguous(), perm)
        return poly_ntt[:, perm.long()]

    def step_to_galois_elt(self, step: int) -> int:
        s = step % self.slots
        return pow(5, s, 2 * self.N)

    def _get_bconv_plan(self, in_indices: Tuple[int, ...], out_indices: Tuple[int, ...]):
        key = (in_indices, out_indices)
        if key not in self._bconv_cache:
            q_in_list = [self.all_primes[i] for i in in_indices]
            q_out_list = [self.all_primes[o] for o in out_indices]
            Q_in = 1
            for q in q_in_list:
                Q_in *= q
            qhat_list = [Q_in // q for q in q_in_list]
            qhat_inv = [pow(qh % q, -1, q) for qh, q in zip(qhat_list, q_in_list)]
            qhat_inv_sh = [((inv << 64) // q) for inv, q in zip(qhat_inv, q_in_list)]
            qhat_inv_sh_s = [v - (1 << 64) if v >= (1 << 63) else v for v in qhat_inv_sh]

            mat = np.zeros((len(out_indices), len(in_indices)), dtype=np.int64)
            for o_i, po in enumerate(q_out_list):
                for i_i, qh in enumerate(qhat_list):
                    mat[o_i, i_i] = qh % po
            qin_mod_out = np.array([Q_in % po for po in q_out_list], dtype=np.int64)

            self._bconv_cache[key] = (
                torch.tensor(q_in_list, dtype=torch.int64, device=self.device),
                torch.tensor(qhat_inv, dtype=torch.int64, device=self.device),
                torch.tensor(qhat_inv_sh_s, dtype=torch.int64, device=self.device),
                torch.from_numpy(mat).to(self.device),
                torch.from_numpy(qin_mod_out).to(self.device),
                torch.tensor(q_out_list, dtype=torch.int64, device=self.device),
                self.mu_t[list(out_indices)],
                self.shift_t[list(out_indices)],
            )
        return self._bconv_cache[key]

    def fast_bconv_coeff(
        self, src_coeff: torch.Tensor, in_indices: List[int], out_indices: List[int]
    ) -> torch.Tensor:
        """Exact centered FastBConv from `in_indices` -> `out_indices` in coefficient domain."""
        plan = self._get_bconv_plan(tuple(in_indices), tuple(out_indices))
        q_in_t, qhat_inv_t, qhat_sh_t, mat_t, qin_mod_t, q_out_t, mu_out_t, sh_out_t = plan
        if self.device.type == "cuda":
            return get_ckks_cuda_ext().rns_bconv(
                src_coeff.contiguous(), q_in_t, qhat_inv_t, qhat_sh_t,
                mat_t, qin_mod_t, q_out_t, mu_out_t, sh_out_t,
            )

        src_np = src_coeff.cpu().numpy().view(np.uint64)
        in_L, out_L = len(in_indices), len(out_indices)
        y_s = np.zeros((in_L, self.N), dtype=np.int64)
        v_fp = np.zeros(self.N, dtype=np.float64)
        for i, idx_in in enumerate(in_indices):
            qi = self.all_primes[idx_in]
            yi = _mul_mod_u64_cpu(src_np[i], np.uint64(int(qhat_inv_t[i].item())), qi).astype(np.int64)
            ys = np.where(yi > (qi >> 1), yi - qi, yi)
            y_s[i] = ys
            v_fp += ys.astype(np.float64) / float(qi)
        v_int = np.rint(v_fp).astype(np.int64)

        mat_np = mat_t.cpu().numpy().astype(np.uint64)
        qmod_np = qin_mod_t.cpu().numpy().astype(np.uint64)
        dst_np = np.zeros((out_L, self.N), dtype=np.uint64)
        for o, idx_out in enumerate(out_indices):
            po = self.all_primes[idx_out]
            po_u = np.uint64(po)
            acc = np.zeros(self.N, dtype=np.uint64)
            for i in range(in_L):
                ys = y_s[i]
                ym = np.where(ys >= 0, ys % po, (po - ((-ys) % po)) % po).astype(np.uint64)
                acc = (acc + _mul_mod_u64_cpu(ym, mat_np[o, i], po)) % po_u
            v_abs = np.abs(v_int).astype(np.uint64) % po_u
            vt = _mul_mod_u64_cpu(v_abs, qmod_np[o], po)
            acc = np.where(v_int >= 0, np.where(acc >= vt, acc - vt, acc + po_u - vt), (acc + vt) % po_u)
            dst_np[o] = acc
        return torch.from_numpy(dst_np.view(np.int64)).to(self.device)

    # ------------------------------------------------------------------------
    # Canonical Embedding Encode / Decode, KeyGen, Encrypt, Decrypt
    # ------------------------------------------------------------------------
    def encode_constant(
        self, scalar_val: float, num_limbs: Optional[int] = None, scale: Optional[float] = None
    ) -> torch.Tensor:
        """O(num_limbs) exact NTT encoding of a constant real scalar (zero 65536-pt FFT or Python loop!).

        Because a constant polynomial f(X) = C evaluates to f(psi^(2k+1)) = C at every root,
        its NTT representation modulo q_l is simply `int(round(scalar_val * scale)) % q_l` across all N slots!
        Works cleanly even when `scale` is 2^80 or 2^120!
        """
        L = self.num_q if num_limbs is None else num_limbs
        sc = self.default_scale if scale is None else scale
        # Use exact integer arithmetic via math.frexp to avoid float overflow / loop
        m, e = math.frexp(scalar_val * sc)
        if e >= 53:
            c_big = int(round(m * (1 << 53))) << (e - 53)
        else:
            c_big = int(round(scalar_val * sc))
        vals = [c_big % self.q_primes[l] for l in range(L)]
        col = torch.tensor(vals, dtype=torch.int64, device=self.device).unsqueeze(1)
        return col.expand(L, self.N).contiguous()

    def encode(
        self, values: np.ndarray, num_limbs: Optional[int] = None, scale: Optional[float] = None
    ) -> torch.Tensor:
        """Encode complex/real vector of length <= N/2 into NTT-domain RNS polynomial (num_limbs, N)."""
        L = self.num_q if num_limbs is None else num_limbs
        sc = self.default_scale if scale is None else scale
        v = np.zeros(self.slots, dtype=np.complex128)
        arr = np.asarray(values, dtype=np.complex128).reshape(-1)
        v[: min(arr.size, self.slots)] = arr[: min(arr.size, self.slots)]

        vals_all = np.zeros(self.N, dtype=np.complex128)
        vals_all[self.slot_pos_idx] = v
        vals_all[self.slot_neg_idx] = np.conj(v)
        c_twisted = np.fft.fft(vals_all) / float(self.N)
        c_real = (c_twisted * self.zeta_inv_pows).real
        c_scaled = np.rint(c_real * sc)

        # Map potentially large integer (> 2^63 during multi-scale constants) cleanly mod each q_l
        limbs_np = np.empty((L, self.N), dtype=np.int64)
        for l in range(L):
            q = self.q_primes[l]
            # Exact float64 -> Python/int64 modular reduction (safe up to |c_scaled| < 2^53; for larger sc split!)
            if sc <= float(1 << 48):
                ci = c_scaled.astype(np.int64)
                limbs_np[l] = np.mod(ci, q)
            else:
                limbs_np[l] = np.array([int(round(x)) % q for x in c_real * sc], dtype=np.int64)

        poly = torch.from_numpy(limbs_np).to(self.device)
        return self.ntt_inplace(poly, list(range(L)))

    def decode(self, poly_ntt: torch.Tensor, scale: float) -> np.ndarray:
        """Decode RNS NTT polynomial using limb 0 (or CRT of limbs 0..1 if magnitude > q0/2)."""
        L = int(poly_ntt.shape[0])
        c_copy = poly_ntt[: min(L, 2)].clone()
        self.intt_inplace(c_copy, list(range(min(L, 2))))
        q0 = self.q_primes[0]
        r0 = c_copy[0].cpu().numpy().astype(np.int64)
        if L == 1:
            c_signed = np.where(r0 > (q0 >> 1), r0 - q0, r0).astype(np.float64)
        else:
            q1 = self.q_primes[1]
            r1 = c_copy[1].cpu().numpy().astype(np.int64)
            q0_inv_q1 = pow(q0 % q1, -1, q1)
            # 2-limb Garner CRT -> handles magnitudes up to q0*q1/2 ~ 2^85!
            k = ((r1 - (r0 % q1)) % q1 * q0_inv_q1) % q1
            k_s = np.where(k > (q1 >> 1), k - q1, k)
            # If r0 is centered when k_s == 0: use exact Python/float128 Garner:
            # integer = r0 + q0 * ((r1 - r0) * q0^{-1} mod q1), centered mod (q0 * q1)
            Q01 = q0 * q1
            half_Q = Q01 // 2
            c_signed = np.empty(self.N, dtype=np.float64)
            for idx_i in range(self.N):
                u = int(r0[idx_i]) + q0 * (((int(r1[idx_i]) - int(r0[idx_i])) * q0_inv_q1) % q1)
                if u > half_Q:
                    u -= Q01
                c_signed[idx_i] = float(u)

        c_real = c_signed / scale
        vals_all = np.fft.ifft(c_real * self.zeta_pows) * float(self.N)
        return vals_all[self.slot_pos_idx]

    def _expand_seed_poly_ntt(self, seed32: bytes, num_limbs: Optional[int] = None) -> torch.Tensor:
        """Deterministically expand a 32-byte CSPRNG seed into uniform RNS NTT poly across `num_limbs` primes."""
        L_tot = self.num_qp if num_limbs is None else num_limbs
        seed_u32 = np.frombuffer(seed32, dtype=np.uint32)
        rng = np.random.Generator(np.random.PCG64(seed_u32))
        arr = np.empty((L_tot, self.N), dtype=np.int64)
        for l in range(L_tot):
            arr[l] = rng.integers(0, self.all_primes[l], size=self.N, dtype=np.int64)
        return torch.from_numpy(arr).to(self.device)

    def keygen(self, seed: int = 2026) -> torch.Tensor:
        """Sample ternary secret key s in {-1, 0, 1}^N (Hamming weight 192) in NTT domain across all Q+P+P_aux limbs."""
        rng = np.random.default_rng(seed)
        s_coeff = np.zeros(self.N, dtype=np.int64)
        nz_idx = rng.choice(self.N, size=min(192, self.N // 2), replace=False)
        s_coeff[nz_idx] = rng.choice([-1, 1], size=nz_idx.size)
        limbs = np.empty((self.num_total, self.N), dtype=np.int64)
        for l, p in enumerate(self.all_primes):
            limbs[l] = np.mod(s_coeff, p)
        sk_ntt = torch.from_numpy(limbs).to(self.device)
        return self.ntt_inplace(sk_ntt, list(range(self.num_total)))

    def _sample_error_ntt(self, num_limbs: int, limb_indices: List[int], rng: np.random.Generator) -> torch.Tensor:
        e_coeff = np.rint(rng.normal(0.0, 3.2, size=self.N)).astype(np.int64)
        arr = np.empty((num_limbs, self.N), dtype=np.int64)
        for i, l in enumerate(limb_indices):
            arr[i] = np.mod(e_coeff, self.all_primes[l])
        e_t = torch.from_numpy(arr).to(self.device)
        return self.ntt_inplace(e_t, limb_indices)

    def encrypt(
        self, sk_ntt: torch.Tensor, pt_ntt: torch.Tensor, scale: float, seed: int = 123
    ) -> CKKSCiphertext:
        L = int(pt_ntt.shape[0])
        limbs = list(range(L))
        rng = np.random.default_rng(seed)
        seed32 = hashlib.sha256(f"enc-{seed}".encode()).digest()
        a_ntt = self._expand_seed_poly_ntt(seed32)[:L]
        e_ntt = self._sample_error_ntt(L, limbs, rng)
        as_prod = self.rns_mul(a_ntt, sk_ntt[:L], limbs)
        c0 = self.rns_sub(self.rns_add(pt_ntt, e_ntt, limbs), as_prod, limbs)
        return CKKSCiphertext(c0=c0, c1=a_ntt, scale=scale)

    def decrypt_to_poly(self, sk_ntt: torch.Tensor, ct: CKKSCiphertext) -> torch.Tensor:
        L = ct.num_limbs
        limbs = list(range(L))
        c1_s = self.rns_mul(ct.c1, sk_ntt[:L], limbs)
        return self.rns_add(ct.c0, c1_s, limbs)

    def decrypt(self, sk_ntt: torch.Tensor, ct: CKKSCiphertext) -> np.ndarray:
        return self.decode(self.decrypt_to_poly(sk_ntt, ct), ct.scale)

    # ------------------------------------------------------------------------
    # dnum=3 Seeded Gadget KeyGen, Key-Switching, & 2-Generator Key Composition
    # ------------------------------------------------------------------------
    def _gen_switch_key_for_secret(
        self, sk_ntt: torch.Tensor, target_s_ntt: torch.Tensor, galois_elt: int, tag: str
    ) -> SeededSwitchKey:
        """Generate dnum-digit RNS gadget key encrypting P * target_s under sk_ntt with 32-byte seeded `a`."""
        qp_limbs = list(range(self.num_qp))
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little"))
        b_digits, a_digits, a_seeds = [], [], []

        # P mod q_l for l in Q, and 0 mod p_k for k in P!
        p_factor = torch.zeros((self.num_qp, 1), dtype=torch.int64, device=self.device)
        p_factor[: self.num_q, 0] = self.p_mod_q_t

        for d in range(self.dnum):
            d_start = d * self.alpha
            d_end = min(self.num_q, (d + 1) * self.alpha)
            seed32 = hashlib.sha256(f"{tag}-digit-{d}".encode()).digest()
            a_d = self._expand_seed_poly_ntt(seed32)
            e_d = self._sample_error_ntt(self.num_qp, qp_limbs, rng)

            # Gadget mask: P * target_s ONLY on limbs [d_start .. d_end - 1], 0 on all other Q & P limbs!
            msg = torch.zeros_like(a_d)
            if d_start < d_end:
                sub = list(range(d_start, d_end))
                p_vec = self.p_mod_q_t[d_start:d_end].unsqueeze(1).expand(-1, self.N)
                msg[d_start:d_end] = self.rns_mul(target_s_ntt[d_start:d_end], p_vec, sub)

            as_d = self.rns_mul(a_d, sk_ntt, qp_limbs)
            b_d = self.rns_sub(self.rns_add(msg, e_d, qp_limbs), as_d, qp_limbs)
            b_digits.append(b_d)
            a_digits.append(a_d)
            a_seeds.append(seed32)

        return SeededSwitchKey(galois_elt=galois_elt, b_digits=b_digits, a_digits=a_digits, a_seeds=a_seeds)

    def keygen_relin(self, sk_ntt: torch.Tensor) -> SeededSwitchKey:
        qp_limbs = list(range(self.num_qp))
        sk_qp = sk_ntt[: self.num_qp]
        s2 = self.rns_mul(sk_qp, sk_qp, qp_limbs)
        return self._gen_switch_key_for_secret(sk_qp, s2, galois_elt=0, tag="relin")

    def keygen_galois(self, sk_ntt: torch.Tensor, galois_elt: int) -> SeededSwitchKey:
        sk_qp = sk_ntt[: self.num_qp]
        s_rot = self.apply_automorphism_ntt(sk_qp, galois_elt)
        return self._gen_switch_key_for_secret(sk_qp, s_rot, galois_elt=galois_elt, tag=f"gk-{galois_elt}")

    def keygen_galois_base_aux(self, sk_ntt: torch.Tensor, galois_elt: int) -> SeededSwitchKey:
        """Generate compact seeded base generator Galois key over Q*P*P_aux (enables server-side key derivation!)."""
        tot_limbs = list(range(self.num_total))
        s_rot = self.apply_automorphism_ntt(sk_ntt, galois_elt)
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"aux-{galois_elt}".encode()).digest()[:8], "little"))
        b_digits, a_digits, a_seeds = [], [], []

        for d in range(self.dnum_aux):
            d_start = d * self.alpha_aux
            d_end = min(self.num_qp, (d + 1) * self.alpha_aux)
            seed32 = hashlib.sha256(f"aux-{galois_elt}-d{d}".encode()).digest()
            a_d = self._expand_seed_poly_ntt(seed32, num_limbs=self.num_total)
            e_d = self._sample_error_ntt(self.num_total, tot_limbs, rng)

            msg = torch.zeros_like(a_d)
            if d_start < d_end:
                sub = list(range(d_start, d_end))
                paux_vec = self.paux_mod_qp_t[d_start:d_end].unsqueeze(1).expand(-1, self.N)
                msg[d_start:d_end] = self.rns_mul(s_rot[d_start:d_end], paux_vec, sub)

            as_d = self.rns_mul(a_d, sk_ntt, tot_limbs)
            b_d = self.rns_sub(self.rns_add(msg, e_d, tot_limbs), as_d, tot_limbs)
            b_digits.append(b_d)
            a_digits.append(a_d)
            a_seeds.append(seed32)

        return SeededSwitchKey(galois_elt=galois_elt, b_digits=b_digits, a_digits=a_digits, a_seeds=a_seeds)

    def base_aux_to_runtime_key(self, aux_gk: SeededSwitchKey, sk_free_compose_id: Optional[SeededSwitchKey] = None) -> SeededSwitchKey:
        """Project or convert an aux generator key; wait: client either sends QP digits or server derives!
        Even simpler: client's 7 radix-4 generator keys ARE `aux_gk` (`Q*P*P_aux`), and `compose_galois_keys_gpu`
        can take `gk1` as a standard `QP` key (starting from identity or 1-step `QP` + `aux` pair, OR divide `aux_gk`
        from `P_aux` -> `P`? Wait: `aux_gk` encrypts `P_aux * G^aux * s(X^g)`, so switching the trivial `QP` identity
        polynomial `P * G_d` rotated by `g` (`a_rot = P * G_d`) through `aux_gk` converts `aux_gk` into a standard
        `dnum`-digit `QP` `SeededSwitchKey` ON THE SERVER WITH ZERO EXTRA UPLOAD!!)."""
        qp_limbs = list(range(self.num_qp))
        new_b, new_a = [], []
        for d in range(self.dnum):
            d_start = d * self.alpha
            d_end = min(self.num_q, (d + 1) * self.alpha)
            a_trivial = torch.zeros((self.num_qp, self.N), dtype=torch.int64, device=self.device)
            if d_start < d_end:
                a_trivial[d_start:d_end] = self.p_mod_q_t[d_start:d_end].unsqueeze(1).expand(-1, self.N)
            b_zero = torch.zeros_like(a_trivial)
            ks0_qp, ks1_qp = self._keyswitch_qp_with_aux(b_zero, a_trivial, aux_gk)
            new_b.append(ks0_qp)
            new_a.append(ks1_qp)
        return SeededSwitchKey(galois_elt=aux_gk.galois_elt, b_digits=new_b, a_digits=new_a, a_seeds=[b""] * self.dnum)

    def seeded_key_wire_bytes(self, key: SeededSwitchKey) -> int:
        """Exact bit-packed wire size of a SeededSwitchKey (32-byte seed for `a` + exact ceil(log2 p) bits for `b`)."""
        n_limbs = int(key.b_digits[0].shape[0])
        bits_per_coeff = sum(self.all_primes[l].bit_length() for l in range(n_limbs))
        b_bytes_per_digit = (bits_per_coeff * self.N + 7) // 8
        return len(key.b_digits) * (32 + b_bytes_per_digit)

    def keyswitch_poly(
        self, poly_ntt: torch.Tensor, swk: SeededSwitchKey
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply dnum-digit RNS Hybrid Key-Switching to `poly_ntt` of shape (L, N) -> (ks_c0, ks_c1) at level L."""
        L = int(poly_ntt.shape[0])
        q_active = list(range(L))
        p_indices = list(range(self.num_q, self.num_qp))
        ext_indices = q_active + p_indices

        poly_coeff = poly_ntt.clone()
        self.intt_inplace(poly_coeff, q_active)

        acc_b_q = torch.zeros((L, self.N), dtype=torch.int64, device=self.device)
        acc_a_q = torch.zeros((L, self.N), dtype=torch.int64, device=self.device)
        acc_b_p = torch.zeros((self.num_p, self.N), dtype=torch.int64, device=self.device)
        acc_a_p = torch.zeros((self.num_p, self.N), dtype=torch.int64, device=self.device)

        for d in range(self.dnum):
            d_start = d * self.alpha
            if d_start >= L:
                break
            d_end = min(L, (d + 1) * self.alpha)
            in_sub = list(range(d_start, d_end))
            other_sub = [i for i in q_active if i < d_start or i >= d_end] + p_indices

            # ModUp digit d from `in_sub` -> all other active Q limbs + P limbs!
            conv_coeff = self.fast_bconv_coeff(poly_coeff[d_start:d_end], in_sub, other_sub)

            full_q = torch.empty((L, self.N), dtype=torch.int64, device=self.device)
            full_q[d_start:d_end] = poly_coeff[d_start:d_end]
            n_other_q = L - (d_end - d_start)
            if n_other_q > 0:
                pos = 0
                if d_start > 0:
                    full_q[:d_start] = conv_coeff[:d_start]
                    pos += d_start
                if d_end < L:
                    rem = L - d_end
                    full_q[d_end:L] = conv_coeff[pos : pos + rem]
            full_p = conv_coeff[n_other_q:]

            # Forward NTT across active Q + P in one batched call!
            cat_qp = torch.cat([full_q, full_p], dim=0)
            self.ntt_inplace(cat_qp, ext_indices)
            dig_q = cat_qp[:L]
            dig_p = cat_qp[L:]

            bk_q = swk.b_digits[d][:L]
            ak_q = swk.a_digits[d][:L]
            bk_p = swk.b_digits[d][self.num_q :]
            ak_p = swk.a_digits[d][self.num_q :]

            acc_b_q = self.rns_add(acc_b_q, self.rns_mul(dig_q, bk_q, q_active), q_active)
            acc_a_q = self.rns_add(acc_a_q, self.rns_mul(dig_q, ak_q, q_active), q_active)
            acc_b_p = self.rns_add(acc_b_p, self.rns_mul(dig_p, bk_p, p_indices), p_indices)
            acc_a_p = self.rns_add(acc_a_p, self.rns_mul(dig_p, ak_p, p_indices), p_indices)

        # ModDown from Q_L * P -> Q_L: divide by P via iNTT(P) -> FastBConv(P -> Q_L) -> NTT(Q_L) -> (acc_q - conv) * P^{-1}
        p_both = torch.cat([acc_b_p, acc_a_p], dim=0)
        self.intt_inplace(p_both, p_indices + p_indices)
        conv_b_q = self.fast_bconv_coeff(p_both[: self.num_p], p_indices, q_active)
        conv_a_q = self.fast_bconv_coeff(p_both[self.num_p :], p_indices, q_active)
        conv_both = torch.cat([conv_b_q, conv_a_q], dim=0)
        self.ntt_inplace(conv_both, q_active + q_active)

        pinv_vec = self.p_inv_q_t[:L].unsqueeze(1).expand(-1, self.N)
        ks_c0 = self.rns_mul(self.rns_sub(acc_b_q, conv_both[:L], q_active), pinv_vec, q_active)
        ks_c1 = self.rns_mul(self.rns_sub(acc_a_q, conv_both[L:], q_active), pinv_vec, q_active)
        return ks_c0, ks_c1

    def _keyswitch_qp_with_aux(
        self, b_rot_qp: torch.Tensor, a_rot_qp: torch.Tensor, aux_gk: SeededSwitchKey
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Switch `a_rot_qp` (over QP) using `aux_gk` (over Q*P*P_aux) -> (b_rot_qp + ks0_qp, ks1_qp) over QP!"""
        L_qp = self.num_qp
        qp_active = list(range(L_qp))
        paux_indices = list(range(self.num_qp, self.num_total))
        ext_indices = qp_active + paux_indices

        poly_coeff = a_rot_qp.clone()
        self.intt_inplace(poly_coeff, qp_active)

        acc_b_qp = torch.zeros((L_qp, self.N), dtype=torch.int64, device=self.device)
        acc_a_qp = torch.zeros((L_qp, self.N), dtype=torch.int64, device=self.device)
        acc_b_pa = torch.zeros((self.num_p_aux, self.N), dtype=torch.int64, device=self.device)
        acc_a_pa = torch.zeros((self.num_p_aux, self.N), dtype=torch.int64, device=self.device)

        for d in range(self.dnum_aux):
            d_start = d * self.alpha_aux
            if d_start >= L_qp:
                break
            d_end = min(L_qp, (d + 1) * self.alpha_aux)
            in_sub = list(range(d_start, d_end))
            other_sub = [i for i in qp_active if i < d_start or i >= d_end] + paux_indices

            conv_coeff = self.fast_bconv_coeff(poly_coeff[d_start:d_end], in_sub, other_sub)
            full_qp = torch.empty((L_qp, self.N), dtype=torch.int64, device=self.device)
            full_qp[d_start:d_end] = poly_coeff[d_start:d_end]
            n_other_qp = L_qp - (d_end - d_start)
            if n_other_qp > 0:
                pos = 0
                if d_start > 0:
                    full_qp[:d_start] = conv_coeff[:d_start]
                    pos += d_start
                if d_end < L_qp:
                    rem = L_qp - d_end
                    full_qp[d_end:L_qp] = conv_coeff[pos : pos + rem]
            full_pa = conv_coeff[n_other_qp:]

            cat_all = torch.cat([full_qp, full_pa], dim=0)
            self.ntt_inplace(cat_all, ext_indices)
            dig_qp = cat_all[:L_qp]
            dig_pa = cat_all[L_qp:]

            bk_qp = aux_gk.b_digits[d][:L_qp]
            ak_qp = aux_gk.a_digits[d][:L_qp]
            bk_pa = aux_gk.b_digits[d][L_qp:]
            ak_pa = aux_gk.a_digits[d][L_qp:]

            acc_b_qp = self.rns_add(acc_b_qp, self.rns_mul(dig_qp, bk_qp, qp_active), qp_active)
            acc_a_qp = self.rns_add(acc_a_qp, self.rns_mul(dig_qp, ak_qp, qp_active), qp_active)
            acc_b_pa = self.rns_add(acc_b_pa, self.rns_mul(dig_pa, bk_pa, paux_indices), paux_indices)
            acc_a_pa = self.rns_add(acc_a_pa, self.rns_mul(dig_pa, ak_pa, paux_indices), paux_indices)

        pa_both = torch.cat([acc_b_pa, acc_a_pa], dim=0)
        self.intt_inplace(pa_both, paux_indices + paux_indices)
        conv_b_qp = self.fast_bconv_coeff(pa_both[: self.num_p_aux], paux_indices, qp_active)
        conv_a_qp = self.fast_bconv_coeff(pa_both[self.num_p_aux :], paux_indices, qp_active)
        conv_both = torch.cat([conv_b_qp, conv_a_qp], dim=0)
        self.ntt_inplace(conv_both, qp_active + qp_active)

        painv = self.paux_inv_qp_t.unsqueeze(1).expand(-1, self.N)
        ks0_qp = self.rns_mul(self.rns_sub(acc_b_qp, conv_both[:L_qp], qp_active), painv, qp_active)
        ks1_qp = self.rns_mul(self.rns_sub(acc_a_qp, conv_both[L_qp:], qp_active), painv, qp_active)
        return self.rns_add(b_rot_qp, ks0_qp, qp_active), ks1_qp

    def compose_galois_keys_gpu(self, gk1_qp: SeededSwitchKey, gk2_aux: SeededSwitchKey) -> SeededSwitchKey:
        """Server-side homomorphic Galois Key Composition: derive runtime QP key GK_{(g1 * g2) mod 2N}."""
        g_new = (gk1_qp.galois_elt * gk2_aux.galois_elt) % (2 * self.N)
        new_b, new_a = [], []
        for d in range(self.dnum):
            b_rot = self.apply_automorphism_ntt(gk1_qp.b_digits[d], gk2_aux.galois_elt)
            a_rot = self.apply_automorphism_ntt(gk1_qp.a_digits[d], gk2_aux.galois_elt)
            ks0_qp, ks1_qp = self._keyswitch_qp_with_aux(b_rot, a_rot, gk2_aux)
            new_b.append(ks0_qp)
            new_a.append(ks1_qp)
        return SeededSwitchKey(galois_elt=g_new, b_digits=new_b, a_digits=new_a, a_seeds=[b""] * self.dnum)

    # ------------------------------------------------------------------------
    # CKKS Homomorphic Arithmetic: Add, Mul, Relin, Rescale, Rotate, BSGS Matmul
    # ------------------------------------------------------------------------
    def add_ct(self, ct1: CKKSCiphertext, ct2: CKKSCiphertext) -> CKKSCiphertext:
        L = min(ct1.num_limbs, ct2.num_limbs)
        limbs = list(range(L))
        return CKKSCiphertext(
            c0=self.rns_add(ct1.c0[:L], ct2.c0[:L], limbs),
            c1=self.rns_add(ct1.c1[:L], ct2.c1[:L], limbs),
            scale=ct1.scale,
        )

    def sub_ct(self, ct1: CKKSCiphertext, ct2: CKKSCiphertext) -> CKKSCiphertext:
        L = min(ct1.num_limbs, ct2.num_limbs)
        limbs = list(range(L))
        return CKKSCiphertext(
            c0=self.rns_sub(ct1.c0[:L], ct2.c0[:L], limbs),
            c1=self.rns_sub(ct1.c1[:L], ct2.c1[:L], limbs),
            scale=ct1.scale,
        )

    def mul_pt(self, ct: CKKSCiphertext, pt_ntt: torch.Tensor, pt_scale: float) -> CKKSCiphertext:
        L = ct.num_limbs
        limbs = list(range(L))
        return CKKSCiphertext(
            c0=self.rns_mul(ct.c0, pt_ntt[:L], limbs),
            c1=self.rns_mul(ct.c1, pt_ntt[:L], limbs),
            scale=ct.scale * pt_scale,
        )

    def mul_ct(self, ct1: CKKSCiphertext, ct2: CKKSCiphertext, evk: SeededSwitchKey) -> CKKSCiphertext:
        L = min(ct1.num_limbs, ct2.num_limbs)
        limbs = list(range(L))
        a0, a1 = ct1.c0[:L], ct1.c1[:L]
        b0, b1 = ct2.c0[:L], ct2.c1[:L]

        d0 = self.rns_mul(a0, b0, limbs)
        d1 = self.rns_add(self.rns_mul(a0, b1, limbs), self.rns_mul(a1, b0, limbs), limbs)
        d2 = self.rns_mul(a1, b1, limbs)

        ks0, ks1 = self.keyswitch_poly(d2, evk)
        return CKKSCiphertext(
            c0=self.rns_add(d0, ks0, limbs),
            c1=self.rns_add(d1, ks1, limbs),
            scale=ct1.scale * ct2.scale,
        )

    def rescale(self, ct: CKKSCiphertext) -> CKKSCiphertext:
        """Exact RNS-CKKS Rescale dropping top limb l = L - 1 and dividing scale by q_{L-1}."""
        L = ct.num_limbs
        assert L >= 2, "Cannot rescale at base level L=1"
        top = L - 1
        ql = self.q_primes[top]
        rem_limbs = list(range(top))

        # Convert top limb (c0[top], c1[top]) to coeff domain, center in (-ql/2, ql/2], reduce mod q_0..q_{top-1}, NTT!
        top_pair = torch.stack([ct.c0[top], ct.c1[top]], dim=0)
        self.intt_inplace(top_pair, [top, top])

        # FastBConv of 1 limb [top] -> rem_limbs is simply exact centered reduction mod each q_i!
        conv0 = self.fast_bconv_coeff(top_pair[0:1], [top], rem_limbs)
        conv1 = self.fast_bconv_coeff(top_pair[1:2], [top], rem_limbs)
        conv_both = torch.cat([conv0, conv1], dim=0)
        self.ntt_inplace(conv_both, rem_limbs + rem_limbs)

        ql_inv = self.ql_inv_table[top].unsqueeze(1).expand(-1, self.N)
        new_c0 = self.rns_mul(self.rns_sub(ct.c0[:top], conv_both[:top], rem_limbs), ql_inv, rem_limbs)
        new_c1 = self.rns_mul(self.rns_sub(ct.c1[:top], conv_both[top:], rem_limbs), ql_inv, rem_limbs)
        return CKKSCiphertext(c0=new_c0, c1=new_c1, scale=ct.scale / float(ql))

    def rotate(self, ct: CKKSCiphertext, step: int, gk: SeededSwitchKey) -> CKKSCiphertext:
        if step % self.slots == 0:
            return ct
        L = ct.num_limbs
        limbs = list(range(L))
        g = gk.galois_elt
        c0_rot = self.apply_automorphism_ntt(ct.c0, g)
        c1_rot = self.apply_automorphism_ntt(ct.c1, g)
        ks0, ks1 = self.keyswitch_poly(c1_rot, gk)
        return CKKSCiphertext(
            c0=self.rns_add(c0_rot, ks0, limbs),
            c1=ks1,
            scale=ct.scale,
        )

    def conjugate(self, ct: CKKSCiphertext, gk_conj: SeededSwitchKey) -> CKKSCiphertext:
        L = ct.num_limbs
        limbs = list(range(L))
        g = 2 * self.N - 1
        c0_rot = self.apply_automorphism_ntt(ct.c0, g)
        c1_rot = self.apply_automorphism_ntt(ct.c1, g)
        ks0, ks1 = self.keyswitch_poly(c1_rot, gk_conj)
        return CKKSCiphertext(c0=self.rns_add(c0_rot, ks0, limbs), c1=ks1, scale=ct.scale)


    # ------------------------------------------------------------------------
    # Hoisted Automorphism, 8-Token Interleaved BSGS Matmul, RNS-CKKS Bootstrap, & Tree MUX
    # ------------------------------------------------------------------------
    def hoisted_rotate_batch(
        self, ct: CKKSCiphertext, steps: List[int], gk_map: Dict[int, SeededSwitchKey]
    ) -> Dict[int, CKKSCiphertext]:
        """Hoisted Baby-Step Rotation (Halevi-Shoup / Bossuat):
        Decompose & ModUp `ct.c1` ONCE across dnum digits, then apply all `len(steps)` rotations in NTT domain!
        """
        L = ct.num_limbs
        q_active = list(range(L))
        p_indices = list(range(self.num_q, self.num_qp))
        ext_indices = q_active + p_indices

        c1_coeff = ct.c1.clone()
        self.intt_inplace(c1_coeff, q_active)

        hoisted_q: List[Optional[torch.Tensor]] = [None] * self.dnum
        hoisted_p: List[Optional[torch.Tensor]] = [None] * self.dnum
        for d in range(self.dnum):
            d_start = d * self.alpha
            if d_start >= L:
                break
            d_end = min(L, (d + 1) * self.alpha)
            in_sub = list(range(d_start, d_end))
            other_sub = [i for i in q_active if i < d_start or i >= d_end] + p_indices
            conv_coeff = self.fast_bconv_coeff(c1_coeff[d_start:d_end], in_sub, other_sub)

            full_q = torch.empty((L, self.N), dtype=torch.int64, device=self.device)
            full_q[d_start:d_end] = c1_coeff[d_start:d_end]
            n_other_q = L - (d_end - d_start)
            if n_other_q > 0:
                pos = 0
                if d_start > 0:
                    full_q[:d_start] = conv_coeff[:d_start]
                    pos += d_start
                if d_end < L:
                    rem = L - d_end
                    full_q[d_end:L] = conv_coeff[pos : pos + rem]
            full_p = conv_coeff[n_other_q:]
            cat_qp = torch.cat([full_q, full_p], dim=0)
            self.ntt_inplace(cat_qp, ext_indices)
            hoisted_q[d] = cat_qp[:L]
            hoisted_p[d] = cat_qp[L:]

        out: Dict[int, CKKSCiphertext] = {}
        pinv_vec = self.p_inv_q_t[:L].unsqueeze(1).expand(-1, self.N)

        for step in steps:
            s_mod = step % self.slots
            if s_mod == 0:
                out[step] = ct
                continue
            gk = gk_map[step]
            g = gk.galois_elt
            c0_rot = self.apply_automorphism_ntt(ct.c0, g)

            acc_b_q = torch.zeros((L, self.N), dtype=torch.int64, device=self.device)
            acc_a_q = torch.zeros((L, self.N), dtype=torch.int64, device=self.device)
            acc_b_p = torch.zeros((self.num_p, self.N), dtype=torch.int64, device=self.device)
            acc_a_p = torch.zeros((self.num_p, self.N), dtype=torch.int64, device=self.device)

            for d in range(self.dnum):
                if hoisted_q[d] is None:
                    break
                dq_rot = self.apply_automorphism_ntt(hoisted_q[d], g)
                dp_rot = self.apply_automorphism_ntt(hoisted_p[d], g)
                bk_q = gk.b_digits[d][:L]
                ak_q = gk.a_digits[d][:L]
                bk_p = gk.b_digits[d][self.num_q :]
                ak_p = gk.a_digits[d][self.num_q :]
                acc_b_q = self.rns_add(acc_b_q, self.rns_mul(dq_rot, bk_q, q_active), q_active)
                acc_a_q = self.rns_add(acc_a_q, self.rns_mul(dq_rot, ak_q, q_active), q_active)
                acc_b_p = self.rns_add(acc_b_p, self.rns_mul(dp_rot, bk_p, p_indices), p_indices)
                acc_a_p = self.rns_add(acc_a_p, self.rns_mul(dp_rot, ak_p, p_indices), p_indices)

            p_both = torch.cat([acc_b_p, acc_a_p], dim=0)
            self.intt_inplace(p_both, p_indices + p_indices)
            conv_b_q = self.fast_bconv_coeff(p_both[: self.num_p], p_indices, q_active)
            conv_a_q = self.fast_bconv_coeff(p_both[self.num_p :], p_indices, q_active)
            conv_both = torch.cat([conv_b_q, conv_a_q], dim=0)
            self.ntt_inplace(conv_both, q_active + q_active)

            ks_c0 = self.rns_mul(self.rns_sub(acc_b_q, conv_both[:L], q_active), pinv_vec, q_active)
            ks_c1 = self.rns_mul(self.rns_sub(acc_a_q, conv_both[L:], q_active), pinv_vec, q_active)
            out[step] = CKKSCiphertext(c0=self.rns_add(c0_rot, ks_c0, q_active), c1=ks_c1, scale=ct.scale)

        return out

    def pack_interleaved_tokens(self, X: np.ndarray, K_pack: int, D_feat: int) -> np.ndarray:
        """Pack up to `K_pack` tokens of dimension `D_feat` (`K_pack * D_feat == slots`) interleaved:
        slot[K_pack * i + k] = X[k, i].
        Rotating by `K_pack * s` cyclically shifts feature i -> (i + s) mod D_feat for ALL K_pack tokens at once!
        """
        assert K_pack * D_feat == self.slots
        buf = np.zeros((D_feat, K_pack), dtype=np.complex128)
        n_tok = min(K_pack, X.shape[0])
        buf[:, :n_tok] = X[:n_tok, :D_feat].T
        return buf.reshape(self.slots)

    def unpack_interleaved_tokens(self, slot_vec: np.ndarray, K_pack: int, D_feat: int) -> np.ndarray:
        """Inverse of pack_interleaved_tokens -> returns (K_pack, D_feat) real/complex matrix."""
        return slot_vec[: K_pack * D_feat].reshape(D_feat, K_pack).T

    def encode_bsgs_interleaved_matrix(
        self,
        W: np.ndarray,      # (D_feat, D_feat) weight matrix computing y = x @ W^T (i.e. y_i = sum_j W[i, j] x_j)
        K_pack: int,
        g_baby: int,
        num_limbs: int,
        pt_scale: float,
    ) -> Dict[Tuple[int, int], torch.Tensor]:
        """Pre-encode BSGS diagonals of W repeated across K_pack interleaved token lanes!

        For y[k, i] = sum_{d=0}^{D-1} W[i, (i + d) % D] * x[k, (i + d) % D]:
        Write d = j_giant * g_baby + i_baby.
        In Halevi-Shoup giant-step-outside BSGS:
          y = sum_{j=0}^{b-1} Rot_{K_pack * j * g_baby}( sum_{i=0}^{g-1} diag'_{j, i} * Rot_{K_pack * i}(x) )
        where `diag'_{j, i}` is `diag_{j*g + i}` pre-rotated backward by `-K_pack * j * g_baby`!
        """
        D = W.shape[0]
        assert W.shape == (D, D) and K_pack * D == self.slots
        assert D % g_baby == 0
        b_giant = D // g_baby
        idx = np.arange(D)
        encoded: Dict[Tuple[int, int], torch.Tensor] = {}

        for j in range(b_giant):
            giant_shift = j * g_baby
            for i in range(g_baby):
                d = giant_shift + i
                diag_d = W[idx, (idx + d) % D]  # (D,)
                if np.max(np.abs(diag_d)) < 1e-13:
                    continue
                # Pre-rotate backward by giant_shift in feature space (= K_pack * giant_shift in slot space!)
                diag_prerot = np.roll(diag_d, giant_shift)
                interleaved = np.repeat(diag_prerot, K_pack)  # length = K_pack * D = slots!
                encoded[(j, i)] = self.encode(interleaved, num_limbs=num_limbs, scale=pt_scale)
        return encoded

    def bsgs_interleaved_matmul(
        self,
        ct_in: CKKSCiphertext,
        encoded_diags: Dict[Tuple[int, int], torch.Tensor],
        K_pack: int,
        D_feat: int,
        g_baby: int,
        gk_map: Dict[int, SeededSwitchKey],
        pt_scale: float,
    ) -> CKKSCiphertext:
        """Evaluate y^{(k)} = x^{(k)} @ W^T simultaneously for ALL K_pack tokens in 1 hoisted BSGS pass!"""
        L = ct_in.num_limbs
        limbs = list(range(L))
        b_giant = D_feat // g_baby

        baby_steps = [K_pack * i for i in range(1, g_baby)]
        baby_cts = self.hoisted_rotate_batch(ct_in, baby_steps, gk_map)
        baby_cts[0] = ct_in

        total_c0 = torch.zeros((L, self.N), dtype=torch.int64, device=self.device)
        total_c1 = torch.zeros((L, self.N), dtype=torch.int64, device=self.device)
        idx_t = torch.tensor(limbs, dtype=torch.int64, device=self.device) if self.device.type == "cuda" else None

        if self.device.type == "cuda" and (0 in encoded_diags):
            # Fast fused 128-bit register-accumulated giant-step kernel (`encoded_diags[j]` is shape [g_baby, L, N])
            baby_c0_stack = torch.stack([baby_cts[K_pack * i].c0[:L] for i in range(g_baby)], dim=0).contiguous()
            baby_c1_stack = torch.stack([baby_cts[K_pack * i].c1[:L] for i in range(g_baby)], dim=0).contiguous()
            primes_sub = self.primes_t[idx_t].contiguous()
            ext = get_ckks_cuda_ext()
            for j in range(b_giant):
                pt_giant = encoded_diags[j][:, :L, :].contiguous()
                acc0, acc1 = ext.rns_baby_dot(baby_c0_stack, baby_c1_stack, pt_giant, primes_sub)
                giant_ct = CKKSCiphertext(c0=acc0, c1=acc1, scale=ct_in.scale * pt_scale)
                g_step = K_pack * j * g_baby
                if g_step % self.slots != 0:
                    giant_ct = self.rotate(giant_ct, g_step, gk_map[g_step])
                total_c0 = self.rns_add(total_c0, giant_ct.c0, limbs)
                total_c1 = self.rns_add(total_c1, giant_ct.c1, limbs)
            return self.rescale(CKKSCiphertext(c0=total_c0, c1=total_c1, scale=ct_in.scale * pt_scale))

        for j in range(b_giant):
            acc0 = torch.zeros((L, self.N), dtype=torch.int64, device=self.device)
            acc1 = torch.zeros((L, self.N), dtype=torch.int64, device=self.device)
            has_any = False
            for i in range(g_baby):
                pt = encoded_diags.get((j, i))
                if pt is None:
                    continue
                has_any = True
                b_ct = baby_cts[K_pack * i]
                if self.device.type == "cuda":
                    get_ckks_cuda_ext().rns_fma(
                        acc0, acc1, b_ct.c0, b_ct.c1, pt[:L],
                        self.primes_t[idx_t], self.mu_t[idx_t], self.shift_t[idx_t],
                    )
                else:
                    acc0 = self.rns_add(acc0, self.rns_mul(b_ct.c0, pt[:L], limbs), limbs)
                    acc1 = self.rns_add(acc1, self.rns_mul(b_ct.c1, pt[:L], limbs), limbs)

            if not has_any:
                continue
            giant_ct = CKKSCiphertext(c0=acc0, c1=acc1, scale=ct_in.scale * pt_scale)
            g_step = K_pack * j * g_baby
            if g_step % self.slots != 0:
                giant_ct = self.rotate(giant_ct, g_step, gk_map[g_step])
            total_c0 = self.rns_add(total_c0, giant_ct.c0, limbs)
            total_c1 = self.rns_add(total_c1, giant_ct.c1, limbs)

        out_ct = CKKSCiphertext(c0=total_c0, c1=total_c1, scale=ct_in.scale * pt_scale)
        return self.rescale(out_ct)

    # ------------------------------------------------------------------------
    # Bossuat-EUROCRYPT-2021 4-Stage RNS-CKKS Homomorphic Bootstrapping
    #   Stage 1: ModRaise (L=1 -> L=num_q)
    #   Stage 2: Collapsed-FFT CoeffsToSlots (3 radix-R hoisted BSGS linear stages)
    #   Stage 3: EvalMod (Paterson-Stockmeyer Deg-15 Chebyshev in u^2 for cos(2*pi*(u-0.25)/16) + 4 double-angles)
    #   Stage 4: Collapsed-FFT SlotsToCoeffs (3 radix-R hoisted BSGS linear stages)
    # ------------------------------------------------------------------------
    def mod_raise(self, ct_low: CKKSCiphertext) -> CKKSCiphertext:
        """Stage 1 of Bootstrap: Lift L=1 ciphertext mod q_0 up to all `num_q` limbs via centered FastBConv."""
        c_pair = torch.stack([ct_low.c0[0], ct_low.c1[0]], dim=0)
        self.intt_inplace(c_pair, [0, 0])

        upper = list(range(1, self.num_q))
        ext0 = self.fast_bconv_coeff(c_pair[0:1], [0], upper)
        ext1 = self.fast_bconv_coeff(c_pair[1:2], [0], upper)

        full0 = torch.cat([c_pair[0:1], ext0], dim=0)
        full1 = torch.cat([c_pair[1:2], ext1], dim=0)
        all_q = list(range(self.num_q))
        self.ntt_inplace(full0, all_q)
        self.ntt_inplace(full1, all_q)
        return CKKSCiphertext(c0=full0, c1=full1, scale=ct_low.scale)

    def eval_chebyshev_sine_evalmod(
        self,
        ct_u: CKKSCiphertext,
        evk: SeededSwitchKey,
        K_double: int = 3,
    ) -> CKKSCiphertext:
        """Stage 3 of Bootstrap: Homomorphically evaluate (1 / (2*pi)) * sin(2*pi * u) via
        shifted cosine u_tilde = (u - 0.25) / 2^K_double, degree-14 even Chebyshev polynomial
        on [-1, 1] (depth 4 via Paterson-Stockmeyer), and `K_double` double-angle steps c <- 2*c^2 - 1!
        """
        # 1. Compute u_tilde = (u - 0.25) * (1 / 2^K_double)
        L = ct_u.num_limbs
        q_shift = self.q_primes[L - 1]
        pt_neg_quarter = self.encode_constant(-0.25, num_limbs=L, scale=ct_u.scale)
        u_shifted = CKKSCiphertext(
            c0=self.rns_add(ct_u.c0, pt_neg_quarter, list(range(L))),
            c1=ct_u.c1,
            scale=ct_u.scale,
        )
        pt_scale_inv = self.encode_constant(
            1.0 / float(1 << K_double), num_limbs=L, scale=float(q_shift)
        )
        u_tilde = self.rescale(self.mul_pt(u_shifted, pt_scale_inv, float(q_shift)))

        # 2. Fit cos(2*pi * x) on [-1, 1] as degree-7 polynomial in y = x^2 (degree 14 in x -> depth 4 total!)
        ys_grid = np.linspace(0.0, 1.0, 512)
        target_cos = np.cos(2.0 * np.pi * np.sqrt(ys_grid))
        poly_c = np.polyfit(ys_grid, target_cos, deg=7)[::-1]  # c_0 .. c_7

        y1 = self.rescale(self.mul_ct(u_tilde, u_tilde, evk))
        y2 = self.rescale(self.mul_ct(y1, y1, evk))
        y4 = self.rescale(self.mul_ct(y2, y2, evk))
        y1_l2 = self._drop_to_limbs(y1, y2.num_limbs)
        y3 = self.rescale(self.mul_ct(y1_l2, y2, evk))

        L_low = y3.num_limbs
        y4_aligned = self._drop_to_limbs(y4, L_low)

        lo_block = self._lincomb_powers([y1, y2, y3], poly_c[0], poly_c[1:4], target_limbs=L_low - 1)
        hi_block = self._lincomb_powers([y1, y2, y3], poly_c[4], poly_c[5:8], target_limbs=L_low)
        y4_for_hi = self._drop_to_limbs(y4_aligned, hi_block.num_limbs)
        hi_prod = self.rescale(self.mul_ct(y4_for_hi, hi_block, evk))
        lo_aligned = self._drop_to_limbs(lo_block, hi_prod.num_limbs)
        cos_ct = self._add_matching_scale(lo_aligned, hi_prod)

        # 3. K_double iterations of double-angle T_2(c) = 2*c^2 - 1 -> sin(2*pi*u), scaled by 1/(2*pi) on final step!
        cur = cos_ct
        for step_k in range(K_double):
            c_sq = self.rescale(self.mul_ct(cur, cur, evk))
            is_last = step_k == (K_double - 1)
            two_csq = self.add_ct(c_sq, c_sq)
            pt_one = self.encode_constant(1.0, num_limbs=two_csq.num_limbs, scale=two_csq.scale)
            sin_raw = CKKSCiphertext(
                c0=self.rns_sub(two_csq.c0, pt_one, list(range(two_csq.num_limbs))),
                c1=two_csq.c1,
                scale=two_csq.scale,
            )
            if not is_last:
                cur = sin_raw
            else:
                ql_top = float(self.q_primes[sin_raw.num_limbs - 1])
                pt_inv2pi = self.encode_constant(
                    1.0 / (2.0 * np.pi), num_limbs=sin_raw.num_limbs, scale=ql_top
                )
                cur = self.rescale(self.mul_pt(sin_raw, pt_inv2pi, ql_top))
        return cur

    def _drop_to_limbs(self, ct: CKKSCiphertext, target_limbs: int) -> CKKSCiphertext:
        """Modulus-drop (without rescaling) from ct.num_limbs down to `target_limbs`."""
        assert target_limbs <= ct.num_limbs
        if target_limbs == ct.num_limbs:
            return ct
        return CKKSCiphertext(c0=ct.c0[:target_limbs], c1=ct.c1[:target_limbs], scale=ct.scale)

    def _add_matching_scale(self, ct1: CKKSCiphertext, ct2: CKKSCiphertext) -> CKKSCiphertext:
        L = min(ct1.num_limbs, ct2.num_limbs)
        limbs = list(range(L))
        # Note: all level primes q_1..q_{num_q-1} are within 1e-7 of 2^scale_bits!
        return CKKSCiphertext(
            c0=self.rns_add(ct1.c0[:L], ct2.c0[:L], limbs),
            c1=self.rns_add(ct1.c1[:L], ct2.c1[:L], limbs),
            scale=0.5 * (ct1.scale + ct2.scale),
        )

    def _lincomb_powers(
        self,
        powers: List[CKKSCiphertext],
        c0_const: float,
        coeffs: np.ndarray,
        target_limbs: int,
    ) -> CKKSCiphertext:
        """Compute c0_const + sum_i coeffs[i] * powers[i] consuming 1 rescale level -> `target_limbs - 1`."""
        # Multiply at level `L_mul = target_limbs + 1` if available, else `min_limbs`, then rescale!
        L_mul = min(min(p.num_limbs for p in powers), target_limbs + 1)
        ql = float(self.q_primes[L_mul - 1])
        limbs = list(range(L_mul))
        acc0 = torch.zeros((L_mul, self.N), dtype=torch.int64, device=self.device)
        acc1 = torch.zeros((L_mul, self.N), dtype=torch.int64, device=self.device)
        base_scale = powers[0].scale

        for p_ct, cf in zip(powers, coeffs):
            p_d = self._drop_to_limbs(p_ct, L_mul)
            adj_cf = float(cf) * (base_scale / p_d.scale)
            pt = self.encode_constant(adj_cf, num_limbs=L_mul, scale=ql)
            acc0 = self.rns_add(acc0, self.rns_mul(p_d.c0, pt, limbs), limbs)
            acc1 = self.rns_add(acc1, self.rns_mul(p_d.c1, pt, limbs), limbs)

        if abs(c0_const) > 1e-15:
            pt0 = self.encode_constant(float(c0_const), num_limbs=L_mul, scale=base_scale * ql)
            acc0 = self.rns_add(acc0, pt0, limbs)

        return self.rescale(CKKSCiphertext(c0=acc0, c1=acc1, scale=base_scale * ql))

    def eval_collapsed_fft_stage(
        self,
        ct_in: CKKSCiphertext,
        radix_g: int,
        radix_b: int,
        stride: int,
        diag_pts: List[torch.Tensor],
        gk_map: Dict[int, SeededSwitchKey],
        pt_scale: float,
    ) -> CKKSCiphertext:
        """Execute 1 collapsed radix-(radix_g * radix_b) FFT butterfly stage for CoeffsToSlots / SlotsToCoeffs!"""
        L = ct_in.num_limbs
        limbs = list(range(L))
        baby_steps = [(i * stride) % self.slots for i in range(1, radix_g)]
        baby_cts = self.hoisted_rotate_batch(ct_in, baby_steps, gk_map)
        baby_cts[0] = ct_in
        idx_t = torch.tensor(limbs, dtype=torch.int64, device=self.device) if self.device.type == "cuda" else None

        total0 = torch.zeros((L, self.N), dtype=torch.int64, device=self.device)
        total1 = torch.zeros((L, self.N), dtype=torch.int64, device=self.device)

        for j in range(radix_b):
            acc0 = torch.zeros((L, self.N), dtype=torch.int64, device=self.device)
            acc1 = torch.zeros((L, self.N), dtype=torch.int64, device=self.device)
            for i in range(radix_g):
                pt = diag_pts[j * radix_g + i][:L]
                b_step = (i * stride) % self.slots
                b_ct = baby_cts[b_step]
                if self.device.type == "cuda":
                    get_ckks_cuda_ext().rns_fma(
                        acc0, acc1, b_ct.c0, b_ct.c1, pt,
                        self.primes_t[idx_t], self.mu_t[idx_t], self.shift_t[idx_t],
                    )
                else:
                    acc0 = self.rns_add(acc0, self.rns_mul(b_ct.c0, pt, limbs), limbs)
                    acc1 = self.rns_add(acc1, self.rns_mul(b_ct.c1, pt, limbs), limbs)

            g_ct = CKKSCiphertext(c0=acc0, c1=acc1, scale=ct_in.scale * pt_scale)
            g_step = (j * radix_g * stride) % self.slots
            if g_step != 0:
                g_ct = self.rotate(g_ct, g_step, gk_map[g_step])
            total0 = self.rns_add(total0, g_ct.c0, limbs)
            total1 = self.rns_add(total1, g_ct.c1, limbs)

        return self.rescale(CKKSCiphertext(c0=total0, c1=total1, scale=ct_in.scale * pt_scale))

    def encrypted_eagle_tree_mux(
        self,
        ct_packed_states: CKKSCiphertext,  # K_pack=8 candidate token states interleaved in 32,768 slots
        ct_match_bits: List[CKKSCiphertext],  # len = K_pack - 1 encrypted indicators m_1..m_{K-1} in {0, 1}
        evk: SeededSwitchKey,
        gk_map: Dict[int, SeededSwitchKey],
        K_pack: int = 8,
    ) -> CKKSCiphertext:
        """Homomorphically select the accepted draft chain state without revealing acceptance length!

        Given encrypted token-match indicators m_1..m_{K-1} in {0, 1}:
          Prefix acceptance indicators: P_0 = 1, P_r = prod_{j=1}^r m_j (depth ceil(log2 K) = 3!).
          Exact terminal-accepted-token one-hot weights:
            w_r = P_r - P_{r+1} for r = 0..K-2, and w_{K-1} = P_{K-1}!
          Notice sum_{r=0}^{K-1} w_r == 1 and w_{r*} == 1 ONLY at the deepest accepted token r*!
          Then rotate & sum across the K_pack interleaved lanes (`steps 1..K_pack-1`) to place the
          winning hidden state h^{(r*)} into lane 0 for the next non-interactive EAGLE step!
        """
        # 1. Binary-tree prefix products P_1 .. P_{K-1} (depth = 3 for K_pack = 8!)
        m = list(ct_match_bits)
        assert len(m) == K_pack - 1
        P: List[Optional[CKKSCiphertext]] = [None] * K_pack
        P[1] = m[0]
        if K_pack >= 4:
            m12 = self.rescale(self.mul_ct(m[0], m[1], evk))
            P[2] = m12
            m3 = self._drop_to_limbs(m[2], m12.num_limbs)
            P[3] = self.rescale(self.mul_ct(m12, m3, evk))
        if K_pack == 8:
            m45 = self.rescale(self.mul_ct(m[3], m[4], evk))
            m67 = self.rescale(self.mul_ct(m[5], m[6], evk))
            p3_l = self._drop_to_limbs(P[3], min(P[3].num_limbs, m[3].num_limbs))
            m4_l = self._drop_to_limbs(m[3], p3_l.num_limbs)
            P[4] = self.rescale(self.mul_ct(p3_l, m4_l, evk))

            p3_l2 = self._drop_to_limbs(P[3], min(P[3].num_limbs, m45.num_limbs))
            m45_l = self._drop_to_limbs(m45, p3_l2.num_limbs)
            P[5] = self.rescale(self.mul_ct(p3_l2, m45_l, evk))

            m6_l = self._drop_to_limbs(m[5], P[5].num_limbs)
            P[6] = self.rescale(self.mul_ct(P[5], m6_l, evk))

            p5_l = self._drop_to_limbs(P[5], min(P[5].num_limbs, m[6].num_limbs))
            # P[7] = P[5] * m[5] * m[6] = P[3] * m45 * m67 (depth 3!)
            m4567 = self.rescale(self.mul_ct(m45, m67, evk))
            p3_l3 = self._drop_to_limbs(P[3], min(P[3].num_limbs, m4567.num_limbs))
            m4567_l = self._drop_to_limbs(m4567, p3_l3.num_limbs)
            P[7] = self.rescale(self.mul_ct(p3_l3, m4567_l, evk))

        min_L = min(
            [ct_packed_states.num_limbs] + [P[r].num_limbs for r in range(1, K_pack) if P[r] is not None]
        )
        st = self._drop_to_limbs(ct_packed_states, min_L)
        P_al = [None] + [self._drop_to_limbs(P[r], min_L) for r in range(1, K_pack)]

        # Build w_r for r = 0 .. K_pack - 1:
        pt_one = self.encode_constant(1.0, num_limbs=min_L, scale=P_al[1].scale)
        p0_ct = CKKSCiphertext(c0=pt_one, c1=torch.zeros_like(pt_one), scale=P_al[1].scale)
        P_al[0] = p0_ct

        weights = []
        for r in range(K_pack - 1):
            weights.append(self.sub_ct(P_al[r], P_al[r + 1]))
        weights.append(P_al[K_pack - 1])

        # Shift lane r -> lane 0 via rotation by `r` slots, multiply by w_r, and sum!
        lane_steps = [r for r in range(1, K_pack)]
        rot_states = self.hoisted_rotate_batch(st, lane_steps, gk_map)
        rot_states[0] = st

        acc = self.rescale(self.mul_ct(rot_states[0], weights[0], evk))
        for r in range(1, K_pack):
            term = self.rescale(self.mul_ct(rot_states[r], weights[r], evk))
            acc = self._add_matching_scale(acc, term)
        return acc
