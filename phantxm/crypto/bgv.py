"""128-bit post-quantum RNS-BGV implementation with seeded encryption & hoisted rotations."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .ntt import (
    NTTPlan,
    SlotEncoder,
    build_ntt_automorphism_perm,
    galois_element_for_step,
)
from .params import BGVParams, DEFAULT_PARAMS, PARAMS_2LIMB

try:
    import phantxm_native as _native
except ImportError:
    _native = None


def _chacha20_expand_python(seed: bytes, primes: Tuple[int, ...], N: int) -> np.ndarray:
    """Exact RFC-8439 ChaCha20 uniform expansion in pure NumPy (matches Rust & CUDA bit-for-bit)."""
    key = np.frombuffer(seed, dtype=np.uint32)
    num_limbs = len(primes)
    blocks_per_limb = N // 8
    total_blocks = num_limbs * blocks_per_limb
    ctr = np.arange(total_blocks, dtype=np.uint32)

    s = np.zeros((16, total_blocks), dtype=np.uint32)
    s[0] = np.uint32(0x61707865)
    s[1] = np.uint32(0x3320646E)
    s[2] = np.uint32(0x79622D32)
    s[3] = np.uint32(0x6B206574)
    for i in range(8):
        s[4 + i] = key[i]
    s[12] = ctr
    init = s.copy()

    def _rotl(x: np.ndarray, n: int) -> np.ndarray:
        return (x << np.uint32(n)) | (x >> np.uint32(32 - n))

    def _qr(a: int, b: int, c: int, d: int) -> None:
        s[a] = s[a] + s[b]; s[d] ^= s[a]; s[d] = _rotl(s[d], 16)
        s[c] = s[c] + s[d]; s[b] ^= s[c]; s[b] = _rotl(s[b], 12)
        s[a] = s[a] + s[b]; s[d] ^= s[a]; s[d] = _rotl(s[d], 8)
        s[c] = s[c] + s[d]; s[b] ^= s[c]; s[b] = _rotl(s[b], 7)

    with np.errstate(over="ignore"):
        for _ in range(10):
            _qr(0, 4, 8, 12); _qr(1, 5, 9, 13); _qr(2, 6, 10, 14); _qr(3, 7, 11, 15)
            _qr(0, 5, 10, 15); _qr(1, 6, 11, 12); _qr(2, 7, 8, 13); _qr(3, 4, 9, 14)
        s = s + init

    # Reinterpret 16 uint32 per block -> 8 uint64 per block (little-endian)
    words = s.T.reshape(num_limbs, blocks_per_limb, 8, 2)
    v64 = words[..., 0].astype(np.uint64) | (words[..., 1].astype(np.uint64) << np.uint64(32))
    v64 = v64.reshape(num_limbs, N)
    out = np.empty((num_limbs, N), dtype=np.uint64)
    for l, p in enumerate(primes):
        out[l] = v64[l] % np.uint64(p)
    return out


def _expand_uniform_ntt(seed: bytes, primes: Tuple[int, ...], N: int) -> np.ndarray:
    """Deterministically expand a 32-byte seed into uniform polynomials in NTT domain (ChaCha20)."""
    return _chacha20_expand_python(seed, primes, N)


def _sample_discrete_gaussian(rng: np.random.Generator, shape: Tuple[int, ...], sigma: float) -> np.ndarray:
    """Sample rounded Gaussian noise clipped to [-6*sigma, 6*sigma] as int64."""
    bound = int(round(6.0 * sigma))
    e = np.rint(rng.normal(0.0, sigma, size=shape)).astype(np.int64)
    return np.clip(e, -bound, bound)


def _sample_ternary(rng: np.random.Generator, N: int) -> np.ndarray:
    """Sample ternary secret polynomial in {-1, 0, 1}^N."""
    return rng.integers(-1, 2, size=N, dtype=np.int64)


def _signed_to_mod(arr: np.ndarray, p: int) -> np.ndarray:
    return np.mod(arr, p).astype(np.uint64)


def _center_mod(arr: np.ndarray, p: int) -> np.ndarray:
    half = p // 2
    s = arr.astype(np.int64)
    return np.where(s > half, s - p, s)


@dataclass
class SecretKey:
    """BGV ternary secret key stored in NTT domain for all RNS primes (q0, q1, q2, p0)."""

    s_coeff: np.ndarray    # (N,) int64 in {-1, 0, 1}
    s_ntt_qp: np.ndarray   # (num_qp, N) uint64


@dataclass
class Ciphertext:
    """RNS-BGV ciphertext in NTT domain: c0, c1 each shape (..., num_q, N) uint64.

    Optional `seed` is set on freshly encrypted client->server uploads so the
    wire layer only transmits `c0` + 32-byte `seed` (2x upload compression).
    """

    c0: np.ndarray              # (..., num_q, N) uint64 in NTT domain
    c1: np.ndarray              # (..., num_q, N) uint64 in NTT domain
    seed: Optional[bytes] = None


@dataclass
class GaloisKey:
    """3-digit RNS key-switching key for a single Galois automorphism X -> X^g.

    Each digit j in {0, 1, 2} has (a_j, b_j) in R_{QP} (NTT domain),
    where a_j is generated from a 32-byte seed for 2x key-upload compression.
    """

    step: int
    galois_elt: int
    b_ntt: np.ndarray          # (num_q, num_qp, N) uint64
    a_seeds: Tuple[bytes, ...] # length num_q, each 32 bytes
    a_ntt: Optional[np.ndarray] = None  # expanded (num_q, num_qp, N) uint64

    def expand(self, params: BGVParams) -> np.ndarray:
        if self.a_ntt is None:
            a = np.empty((params.num_q, params.num_qp, params.N), dtype=np.uint64)
            for j, sd in enumerate(self.a_seeds):
                a[j] = _expand_uniform_ntt(sd, params.all_primes, params.N)
            self.a_ntt = a
        return self.a_ntt


@dataclass
class GaloisKeySet:
    """Collection of Galois keys required for Hoisted BSGS (baby steps + giant steps + swap)."""

    keys: Dict[int, GaloisKey]

    def expand_all(self, params: BGVParams) -> None:
        for gk in self.keys.values():
            gk.expand(params)

    def wire_bytes(self) -> int:
        """Exact compressed upload size in bytes (seeded `a`, uint32 `b_ntt`)."""
        total = 0
        for gk in self.keys.values():
            total += gk.b_ntt.size * 4 + sum(len(s) for s in gk.a_seeds)
        return total


class BGVContext:
    """Complete RNS-BGV cryptographic context (encode, encrypt, decrypt, rotate, hoist)."""

    def __init__(self, params: BGVParams = DEFAULT_PARAMS) -> None:
        self.params = params
        self.encoder = SlotEncoder(params.N, params.t, params.psi_t)
        self.ntt_q = [NTTPlan(params.N, qi, psi) for qi, psi in zip(params.q_primes, params.q_psis)]
        self.ntt_p = NTTPlan(params.N, params.p_prime, params.psi_p)
        self.ntt_qp = self.ntt_q + [self.ntt_p]
        self._perm_cache: Dict[int, np.ndarray] = {}

        # Precompute float64 scaled reciprocals for exact fast CRT decryption
        self._q_inv_f64 = np.array([1.0 / qi for qi in params.q_primes], dtype=np.float64)
        if _native is not None and params == DEFAULT_PARAMS:
            self._fast = _native.FastBGV("3limb")
        elif _native is not None and params == PARAMS_2LIMB:
            self._fast = _native.FastBGV("2limb")
        else:
            self._fast = None

    def get_perm(self, step: int) -> np.ndarray:
        """NTT-domain permutation for Galois rotation `step` (or -1 for row swap)."""
        if step not in self._perm_cache:
            g = galois_element_for_step(self.params.N, step)
            self._perm_cache[step] = build_ntt_automorphism_perm(self.ntt_q[0], g)
        return self._perm_cache[step]

    def keygen(self, rng: Optional[np.random.Generator] = None) -> SecretKey:
        if rng is None and self._fast is not None:
            seed_u64 = int.from_bytes(os.urandom(8), "little")
            s, s_ntt = self._fast.keygen_secret(seed_u64)
            return SecretKey(s_coeff=s, s_ntt_qp=s_ntt)
        if rng is None:
            seed = int.from_bytes(os.urandom(16), "little")
            rng = np.random.default_rng(seed)
        s = _sample_ternary(rng, self.params.N)
        s_ntt = np.empty((self.params.num_qp, self.params.N), dtype=np.uint64)
        for l, (plan, p) in enumerate(zip(self.ntt_qp, self.params.all_primes)):
            s_ntt[l] = plan.forward(_signed_to_mod(s, p))
        return SecretKey(s_coeff=s, s_ntt_qp=s_ntt)

    def keygen_galois(
        self,
        sk: SecretKey,
        steps: Optional[Iterable[int]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> GaloisKeySet:
        """Generate seeded RNS Galois keys for all BSGS steps + row swap (-1)."""
        p = self.params
        if steps is None:
            steps = tuple(p.galois_steps)
        if rng is None:
            seed = int.from_bytes(os.urandom(16), "little")
            rng = np.random.default_rng(seed)

        steps_list = list(steps)
        if self._fast is not None:
            perms_arr = np.stack([self.get_perm(st) for st in steps_list], axis=0).astype(np.int64)
            seeds_arr = rng.integers(0, 256, size=(len(steps_list), p.num_q, 32), dtype=np.uint8)
            noise_seed = int(rng.integers(0, (1 << 63) - 1, dtype=np.int64))
            b_all = self._fast.keygen_galois_batch(
                sk.s_ntt_qp, perms_arr, seeds_arr, noise_seed
            ).reshape(len(steps_list), p.num_q, p.num_qp, p.N)
            keys: Dict[int, GaloisKey] = {}
            for idx, step in enumerate(steps_list):
                keys[step] = GaloisKey(
                    step=step,
                    galois_elt=galois_element_for_step(p.N, step),
                    b_ntt=b_all[idx].astype(np.uint64),
                    a_seeds=tuple(bytes(seeds_arr[idx, j].tobytes()) for j in range(p.num_q)),
                    a_ntt=None,
                )
            return GaloisKeySet(keys=keys)

        keys = {}
        for step in steps_list:
            g = galois_element_for_step(p.N, step)
            perm = self.get_perm(step)
            s_rot_ntt = sk.s_ntt_qp[:, perm]  # (num_qp, N)

            b_ntt = np.empty((p.num_q, p.num_qp, p.N), dtype=np.uint64)
            a_seeds: List[bytes] = []
            a_ntt = np.empty((p.num_q, p.num_qp, p.N), dtype=np.uint64)

            for j in range(p.num_q):
                sd = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tobytes())
                a_seeds.append(sd)
                a_j = _expand_uniform_ntt(sd, p.all_primes, p.N)
                a_ntt[j] = a_j
                e_j = _sample_discrete_gaussian(rng, (p.N,), p.sigma)

                for l, (plan, mod_l) in enumerate(zip(self.ntt_qp, p.all_primes)):
                    e_ntt = plan.forward(_signed_to_mod(e_j, mod_l))
                    # b = (-a * s + t * e + delta_{l,j} * p_mod_q[j] * psi_g(s)) mod mod_l
                    as_prod = (a_j[l] * sk.s_ntt_qp[l]) % mod_l
                    neg_as = np.where(as_prod == 0, 0, mod_l - as_prod)
                    te = ((p.t % mod_l) * e_ntt) % mod_l
                    val = (neg_as + te) % mod_l
                    if l == j:
                        val = (val + p.p_mod_q[j] * s_rot_ntt[l]) % mod_l
                    b_ntt[j, l] = val

            keys[step] = GaloisKey(
                step=step,
                galois_elt=g,
                b_ntt=b_ntt,
                a_seeds=tuple(a_seeds),
                a_ntt=a_ntt,
            )

        return GaloisKeySet(keys=keys)

    def encode_plaintext_ntt(self, slots: np.ndarray) -> np.ndarray:
        """Encode SIMD integer slots (..., N) -> centered R_Q NTT polynomials (..., num_q, N)."""
        p = self.params
        poly_t = self.encoder.encode(slots)  # (..., N) in [0, t)
        poly_centered = _center_mod(poly_t, p.t)
        out = np.empty(slots.shape[:-1] + (p.num_q, p.N), dtype=np.uint64)
        for l, (plan, ql) in enumerate(zip(self.ntt_q, p.q_primes)):
            out[..., l, :] = plan.forward(_signed_to_mod(poly_centered, ql))
        return out

    def encrypt(
        self,
        sk: SecretKey,
        slots: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        seeded: bool = True,
    ) -> Ciphertext:
        """Encrypt integer SIMD slots (N,) -> RNS-BGV Ciphertext in NTT domain."""
        p = self.params
        assert slots.shape == (p.N,)
        if rng is None:
            seed_int = int.from_bytes(os.urandom(16), "little")
            rng = np.random.default_rng(seed_int)

        poly_t = self.encoder.encode(slots)
        m_centered = _center_mod(poly_t, p.t)
        e = _sample_discrete_gaussian(rng, (p.N,), p.sigma)

        seed_bytes = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tobytes())
        c1 = _expand_uniform_ntt(seed_bytes, p.q_primes, p.N)
        c0 = np.empty((p.num_q, p.N), dtype=np.uint64)

        for l, (plan, ql) in enumerate(zip(self.ntt_q, p.q_primes)):
            m_ntt = plan.forward(_signed_to_mod(m_centered, ql))
            e_ntt = plan.forward(_signed_to_mod(e, ql))
            as_prod = (c1[l] * sk.s_ntt_qp[l]) % ql
            neg_as = np.where(as_prod == 0, 0, ql - as_prod)
            c0[l] = (neg_as + m_ntt + p.t_mod_q[l] * e_ntt) % ql

        return Ciphertext(c0=c0, c1=c1, seed=seed_bytes if seeded else None)

    def encrypt_batch_arrays(
        self,
        sk: SecretKey,
        slots_batch: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Zero-copy fast encrypt: (B, N) int64 -> (seeds (B, 32) uint8, c0 (B, 3, N) uint32)."""
        slots_arr = np.ascontiguousarray(slots_batch, dtype=np.int64)
        B = slots_arr.shape[0]
        if rng is None:
            rng = np.random.default_rng(int.from_bytes(os.urandom(16), "little"))
        if self._fast is not None:
            seeds = rng.integers(0, 256, size=(B, 32), dtype=np.uint8)
            noise_seed = int(rng.integers(0, (1 << 63) - 1, dtype=np.int64))
            c0_all, _ = self._fast.encrypt_batch(sk.s_ntt_qp, slots_arr, seeds, noise_seed)
            return seeds, c0_all
        cts = [self.encrypt(sk, slots_arr[i], rng=rng, seeded=True) for i in range(B)]
        seeds = np.stack([np.frombuffer(ct.seed, dtype=np.uint8) for ct in cts], axis=0)
        c0_all = np.stack([ct.c0.astype(np.uint32) for ct in cts], axis=0)
        return seeds, c0_all

    def quantize_encrypt_wire_seeded(
        self,
        sk: SecretKey,
        x_f32: np.ndarray,
        act_bits: int,
        half_mode: int,
    ) -> Tuple[bytes, np.ndarray]:
        """Fused zero-copy float32 quantize + slot-pack + encrypt + seeded wire pack."""
        x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
        if self._fast is not None:
            seed_u64 = int.from_bytes(os.urandom(8), "little")
            return self._fast.quantize_encrypt_wire_seeded(
                sk.s_ntt_qp, x_c, int(act_bits), int(half_mode), seed_u64
            )
        from .wire import serialize_seeded_arrays

        p = self.params
        n_tokens, K = x_c.shape
        n_in_ct = (K + p.N - 1) // p.N
        qmax = (1 << (act_bits - 1)) - 1
        max_abs = np.max(np.abs(x_c), axis=1)
        x_scales = np.where(max_abs > 0, max_abs / qmax, 1.0).astype(np.float32)
        x_q = np.clip(np.rint(x_c / x_scales[:, None]), -qmax, qmax).astype(np.int64)
        slots_batch = np.zeros((n_tokens, n_in_ct * p.N), dtype=np.int64)
        slots_batch[:, :K] = x_q
        if half_mode == 1 and n_in_ct == 1:
            slots_batch[:, p.half_N : p.half_N + K] = x_q
        slots_batch = slots_batch.reshape(n_tokens * n_in_ct, p.N)
        seeds, c0_in = self.encrypt_batch_arrays(sk, slots_batch)
        return serialize_seeded_arrays(seeds, c0_in), x_scales

    def decrypt_rescale_modswitched_1limb(
        self,
        sk: SecretKey,
        buf: bytes,
        x_scales: np.ndarray,
        w_scales: np.ndarray,
        n_tokens: int,
        out_features: int,
        half_mode: int,
    ) -> np.ndarray:
        """Fused 1-limb modswitched unpack + decrypt + Half-Ring fold + float32 rescale."""
        xs_c = np.ascontiguousarray(x_scales, dtype=np.float32)
        ws_c = np.ascontiguousarray(w_scales, dtype=np.float32)
        if self._fast is not None:
            return self._fast.unpack_decrypt_rescale_1limb(
                sk.s_ntt_qp, buf, xs_c, ws_c, int(n_tokens), int(out_features), int(half_mode)
            )
        from .wire import deserialize_and_decrypt_modswitched_1limb

        p = self.params
        n_out_ct = (out_features + p.N - 1) // p.N
        dec_slots = deserialize_and_decrypt_modswitched_1limb(self, sk, buf)
        dec_2d = dec_slots.reshape(n_tokens, n_out_ct * p.N)
        dec_out = (
            dec_2d[:, :out_features] + dec_2d[:, p.half_N : p.half_N + out_features]
            if half_mode == 2
            else dec_2d[:, :out_features]
        )
        return dec_out.astype(np.float32) * (xs_c[:, None] * ws_c[None, :])

    def decrypt_batch_arrays(
        self, sk: SecretKey, c0_all: np.ndarray, c1_all: np.ndarray
    ) -> np.ndarray:
        """Zero-copy fast decrypt: c0, c1 (B, 3, N) uint32 -> (B, N) int64."""
        if c0_all.shape[0] == 0:
            return np.empty((0, self.params.N), dtype=np.int64)
        if self._fast is not None:
            return self._fast.decrypt_batch(
                sk.s_ntt_qp,
                np.ascontiguousarray(c0_all, dtype=np.uint32),
                np.ascontiguousarray(c1_all, dtype=np.uint32),
            )
        cts = [
            Ciphertext(c0=c0_all[i].astype(np.uint64), c1=c1_all[i].astype(np.uint64))
            for i in range(c0_all.shape[0])
        ]
        return np.stack([self.decrypt(sk, ct, signed=True) for ct in cts], axis=0)

    def expand_seeds_fast(self, seeds: np.ndarray, primes: Tuple[int, ...]) -> np.ndarray:
        """Parallel Rust SHAKE-256 seed expansion: (B, 32) uint8 -> (B, len(primes), N) uint32."""
        seeds_c = np.ascontiguousarray(seeds, dtype=np.uint8)
        if self._fast is not None:
            return self._fast.expand_seeds_batch(
                seeds_c, np.array(primes, dtype=np.uint64)
            )
        B = seeds_c.shape[0]
        out = np.empty((B, len(primes), self.params.N), dtype=np.uint32)
        for i in range(B):
            out[i] = _expand_uniform_ntt(seeds_c[i].tobytes(), primes, self.params.N).astype(np.uint32)
        return out

    def encrypt_batch(
        self,
        sk: SecretKey,
        slots_batch: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        seeded: bool = True,
    ) -> List[Ciphertext]:
        """Batch-encrypt (B, N) int64 slots using Rust Rayon acceleration when available."""
        slots_arr = np.ascontiguousarray(slots_batch, dtype=np.int64)
        B = slots_arr.shape[0]
        if rng is None:
            rng = np.random.default_rng(int.from_bytes(os.urandom(16), "little"))

        if self._fast is not None:
            seeds = rng.integers(0, 256, size=(B, 32), dtype=np.uint8)
            noise_seed = int(rng.integers(0, (1 << 63) - 1, dtype=np.int64))
            c0_all, c1_all = self._fast.encrypt_batch(sk.s_ntt_qp, slots_arr, seeds, noise_seed)
            return [
                Ciphertext(
                    c0=c0_all[i].astype(np.uint64),
                    c1=c1_all[i].astype(np.uint64),
                    seed=bytes(seeds[i].tobytes()) if seeded else None,
                )
                for i in range(B)
            ]

        return [self.encrypt(sk, slots_arr[i], rng=rng, seeded=seeded) for i in range(B)]

    def decrypt_batch(self, sk: SecretKey, cts: List[Ciphertext], signed: bool = True) -> np.ndarray:
        """Batch-decrypt list of Ciphertexts -> (B, N) int64 slots using Rust Rayon."""
        if not cts:
            return np.empty((0, self.params.N), dtype=np.int64)
        if self._fast is not None and signed:
            c0_all = np.ascontiguousarray(np.stack([ct.c0 for ct in cts], axis=0), dtype=np.uint32)
            c1_all = np.ascontiguousarray(np.stack([ct.c1 for ct in cts], axis=0), dtype=np.uint32)
            return self._fast.decrypt_batch(sk.s_ntt_qp, c0_all, c1_all)
        return np.stack([self.decrypt(sk, ct, signed=signed) for ct in cts], axis=0)

    def decrypt(self, sk: SecretKey, ct: Ciphertext, signed: bool = True) -> np.ndarray:
        """Decrypt RNS-BGV Ciphertext -> exact signed SIMD slots (N,)."""
        p = self.params
        # Compute v_l = iNTT_{q_l}(c0[l] + c1[l] * s[l]) for l in 0..num_q-1
        v_limbs = np.empty((p.num_q, p.N), dtype=np.uint64)
        for l, (plan, ql) in enumerate(zip(self.ntt_q, p.q_primes)):
            v_ntt = (ct.c0[l] + ct.c1[l] * sk.s_ntt_qp[l]) % ql
            v_limbs[l] = plan.inverse(v_ntt)

        # Fast exact RNS CRT reduction mod t with centered Q:
        # Let y_l = (v_l * q_hat_inv[l]) mod q_l.
        # Then V = sum_l y_l * q_hat[l] = v_centered + k * Q,
        # where k = round(sum_l y_l / q_l).
        # Thus v_centered mod t = (sum_l y_l * (q_hat[l] mod t) - k * (Q mod t)) mod t.
        # Because |v_centered| < Q/2 and sum_l y_l/q_l is bounded by num_q = 3,
        # float64 gives exact integer k with >40 bits of precision margin!
        y = np.empty((p.num_q, p.N), dtype=np.uint64)
        k_float = np.zeros(p.N, dtype=np.float64)
        acc_t = np.zeros(p.N, dtype=np.int64)
        for l, ql in enumerate(p.q_primes):
            y[l] = (v_limbs[l] * p.q_hat_inv_mod_q[l]) % ql
            k_float += y[l].astype(np.float64) * self._q_inv_f64[l]
            term = ((y[l] % p.t) * p.q_hat_mod_t[l]) % p.t
            acc_t += term.astype(np.int64)

        k = np.rint(k_float).astype(np.int64)
        poly_t = np.mod(acc_t - k * p.Q_mod_t, p.t).astype(np.uint64)
        return self.encoder.decode(poly_t, signed=signed)

    def measure_noise_bits(self, sk: SecretKey, ct: Ciphertext) -> float:
        """Exact diagnostic: compute log2(||c0 + c1*s mod_centered Q||_inf)."""
        p = self.params
        v_limbs = []
        for l, (plan, ql) in enumerate(zip(self.ntt_q, p.q_primes)):
            v_ntt = (ct.c0[l] + ct.c1[l] * sk.s_ntt_qp[l]) % ql
            v_limbs.append(plan.inverse(v_ntt))

        max_abs = 0
        Q = p.Q
        half_Q = Q // 2
        for i in range(p.N):
            val = 0
            for l, ql in enumerate(p.q_primes):
                yl = (int(v_limbs[l][i]) * p.q_hat_inv_mod_q[l]) % ql
                val += yl * p.q_hat[l]
            val %= Q
            if val > half_Q:
                val -= Q
            if abs(val) > max_abs:
                max_abs = abs(val)
        return math.log2(max_abs) if max_abs > 0 else 0.0

    def hoist_decompose(self, c1_ntt: np.ndarray) -> np.ndarray:
        """Hoisted RNS digit lift of c1: (num_q, N) -> (num_q, num_qp, N) in NTT domain.

        Done ONCE per ciphertext before applying any number of baby-step rotations!
        """
        p = self.params
        d_ntt = np.empty((p.num_q, p.num_qp, p.N), dtype=np.uint64)
        for j in range(p.num_q):
            dj_coeff = self.ntt_q[j].inverse(c1_ntt[j])
            dj_centered = _center_mod(dj_coeff, p.q_primes[j])
            for l, (plan, mod_l) in enumerate(zip(self.ntt_qp, p.all_primes)):
                if l == j:
                    # Wait: dj_centered mod q_j == dj_coeff mod q_j, so NTT is just c1_ntt[j]!
                    d_ntt[j, l] = c1_ntt[j]
                else:
                    d_ntt[j, l] = plan.forward(_signed_to_mod(dj_centered, mod_l))
        return d_ntt

    def _mod_down_qp_to_q(self, u_qp: np.ndarray) -> np.ndarray:
        """Exact BGV ModDown from R_{QP} -> R_Q dividing by p0 while preserving mod t."""
        p = self.params
        u_p_coeff = self.ntt_p.inverse(u_qp[p.num_q])  # (N,) in [0, p0)
        # delta = (-u_p * t^{-1}) mod p0, centered in [-p0/2, p0/2]
        neg_up = np.where(u_p_coeff == 0, 0, p.p_prime - u_p_coeff)
        delta_mod_p = (neg_up * p.t_inv_mod_p) % p.p_prime
        delta_centered = _center_mod(delta_mod_p, p.p_prime)

        out = np.empty((p.num_q, p.N), dtype=np.uint64)
        for l, (plan, ql) in enumerate(zip(self.ntt_q, p.q_primes)):
            delta_ntt = plan.forward(_signed_to_mod(delta_centered, ql))
            num = (u_qp[l] + p.t_mod_q[l] * delta_ntt) % ql
            out[l] = (num * p.p_inv_mod_q[l]) % ql
        return out

    def rotate_from_hoisted(
        self,
        ct: Ciphertext,
        d_ntt: np.ndarray,
        step: int,
        gk: GaloisKey,
    ) -> Ciphertext:
        """Apply Galois rotation `step` using pre-hoisted RNS digits `d_ntt`."""
        p = self.params
        if step == 0:
            return ct
        perm = self.get_perm(step)
        a_ntt = gk.expand(p)

        # Permute hoisted digits in NTT domain and inner-product with key-switch key
        d_rot = d_ntt[:, :, perm]  # (num_q, num_qp, N)
        t0 = np.zeros((p.num_qp, p.N), dtype=np.uint64)
        t1 = np.zeros((p.num_qp, p.N), dtype=np.uint64)
        for l, mod_l in enumerate(p.all_primes):
            # Sum across 3 digits without intermediate reduction (3 * 2^56 < 2^58 < 2^64)
            acc0 = np.sum(d_rot[:, l, :] * gk.b_ntt[:, l, :], axis=0)
            acc1 = np.sum(d_rot[:, l, :] * a_ntt[:, l, :], axis=0)
            t0[l] = acc0 % mod_l
            t1[l] = acc1 % mod_l

        ks0 = self._mod_down_qp_to_q(t0)
        ks1 = self._mod_down_qp_to_q(t1)

        c0_rot = ct.c0[:, perm]
        out_c0 = np.empty((p.num_q, p.N), dtype=np.uint64)
        for l, ql in enumerate(p.q_primes):
            out_c0[l] = (c0_rot[l] + ks0[l]) % ql
        return Ciphertext(c0=out_c0, c1=ks1)

    def rotate(self, ct: Ciphertext, step: int, gk: GaloisKey) -> Ciphertext:
        """Single Galois rotation (decomposes c1 and key-switches)."""
        if step == 0:
            return ct
        d_ntt = self.hoist_decompose(ct.c1)
        return self.rotate_from_hoisted(ct, d_ntt, step, gk)
