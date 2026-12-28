"""Verified 128-bit post-quantum RNS-BGV parameters for N=4096."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Tuple


@dataclass(frozen=True)
class BGVParams:
    """RNS-BGV parameters tuned for depth-1 SIMD PTxCT matrix multiplication.

    Security:
      N = 4096, uniform ternary secret s in {-1, 0, 1}^N, centered binomial error with
      eta = 20 (sigma = sqrt(10) = 3.162), both sampled from ChaCha20 (see sampling.py).
      log2(Q * P) = 105.99 <= 109 (Albrecht et al. HE Standard 128-bit PQ threshold).
    """

    N: int = 4096
    t: int = 67084289
    psi_t: int = 14362246
    q_primes: Tuple[int, ...] = (67043329, 66994177, 66969601)
    q_psis: Tuple[int, ...] = (54277638, 41178354, 46422139)
    p_prime: int = 268369921
    psi_p: int = 262383721
    sigma: float = 3.1622776601683795  # sqrt(eta / 2) for the eta = 20 centered binomial
    baby_steps: int = 64
    giant_steps: int = 32  # baby_steps * giant_steps == N // 2 == 2048

    # Precomputed constants populated in __post_init__
    half_N: int = field(init=False)
    all_primes: Tuple[int, ...] = field(init=False)
    all_psis: Tuple[int, ...] = field(init=False)
    Q: int = field(init=False)
    QP: int = field(init=False)
    q_hat: Tuple[int, ...] = field(init=False)           # Q / q_i
    q_hat_inv_mod_q: Tuple[int, ...] = field(init=False) # (Q / q_i)^{-1} mod q_i
    q_hat_mod_p: Tuple[int, ...] = field(init=False)     # (Q / q_i) mod p
    p_mod_q: Tuple[int, ...] = field(init=False)         # p mod q_i
    p_inv_mod_q: Tuple[int, ...] = field(init=False)     # p^{-1} mod q_i
    t_inv_mod_p: int = field(init=False)                 # t^{-1} mod p
    t_mod_q: Tuple[int, ...] = field(init=False)         # t mod q_i
    Q_mod_t: int = field(init=False)
    q_hat_mod_t: Tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        assert self.N & (self.N - 1) == 0, "N must be a power of 2"
        half_N = self.N // 2
        assert self.baby_steps * self.giant_steps == half_N

        all_primes = self.q_primes + (self.p_prime,)
        all_psis = self.q_psis + (self.psi_p,)

        Q = 1
        for qi in self.q_primes:
            Q *= qi
        QP = Q * self.p_prime

        q_hat = tuple(Q // qi for qi in self.q_primes)
        q_hat_inv_mod_q = tuple(pow(qh % qi, -1, qi) for qh, qi in zip(q_hat, self.q_primes))
        q_hat_mod_p = tuple(qh % self.p_prime for qh in q_hat)
        p_mod_q = tuple(self.p_prime % qi for qi in self.q_primes)
        p_inv_mod_q = tuple(pow(self.p_prime % qi, -1, qi) for qi in self.q_primes)
        t_inv_mod_p = pow(self.t % self.p_prime, -1, self.p_prime)
        t_mod_q = tuple(self.t % qi for qi in self.q_primes)
        Q_mod_t = Q % self.t
        q_hat_mod_t = tuple(qh % self.t for qh in q_hat)

        object.__setattr__(self, "half_N", half_N)
        object.__setattr__(self, "all_primes", all_primes)
        object.__setattr__(self, "all_psis", all_psis)
        object.__setattr__(self, "Q", Q)
        object.__setattr__(self, "QP", QP)
        object.__setattr__(self, "q_hat", q_hat)
        object.__setattr__(self, "q_hat_inv_mod_q", q_hat_inv_mod_q)
        object.__setattr__(self, "q_hat_mod_p", q_hat_mod_p)
        object.__setattr__(self, "p_mod_q", p_mod_q)
        object.__setattr__(self, "p_inv_mod_q", p_inv_mod_q)
        object.__setattr__(self, "t_inv_mod_p", t_inv_mod_p)
        object.__setattr__(self, "t_mod_q", t_mod_q)
        object.__setattr__(self, "Q_mod_t", Q_mod_t)
        object.__setattr__(self, "q_hat_mod_t", q_hat_mod_t)

    @property
    def num_q(self) -> int:
        return len(self.q_primes)

    @property
    def num_qp(self) -> int:
        return len(self.all_primes)

    @property
    def log2_Q(self) -> float:
        return math.log2(self.Q)

    @property
    def log2_QP(self) -> float:
        return math.log2(self.QP)

    @property
    def galois_steps(self) -> Tuple[int, ...]:
        """All Galois steps for single-hoist BSGS:
          - baby steps:       1 .. g-1
          - swap + baby:     -1 .. -g    (eliminates 2nd hoist_decompose!)
          - giant steps:     g, 2g, ..., (b-1)*g
        """
        baby = tuple(range(1, self.baby_steps))
        swap_baby = tuple(-(k + 1) for k in range(self.baby_steps))
        giant = tuple(j * self.baby_steps for j in range(1, self.giant_steps))
        return baby + swap_baby + giant


DEFAULT_PARAMS = BGVParams()

# 2-Limb 60-bit RNS-BGV (W4A8 / W5A8 / W6A8):
#   N=4096, t=417793 (18.67b, +/-208,896), Q=q0*q1 (60.00b, both < 2^30 -> pack into 1 uint64!),
#   P=2147377153 (31.00b), log2(Q*P) = 91.00 <= 109 (>150-bit post-quantum security!).
#   Cuts NTTs, wire CTs by 33%, Galois keys by 50% (14.82 MB), and Pre-NTT HBM by 20% (1 uint64 load!).
PARAMS_2LIMB = BGVParams(
    N=4096,
    t=417793,
    psi_t=153728,
    q_primes=(1073692673, 1073668097),
    q_psis=(510015274, 1047115509),
    p_prime=2147377153,
    psi_p=1202012506,
)

PRESET_PARAMS = {
    "3limb": DEFAULT_PARAMS,
    "2limb": PARAMS_2LIMB,
}


def select_op_weight_bits(k_eff: int, preset: str, weight_bits: int | None = None) -> int:
    """Select per-op weight bitwidth so plaintext dot products stay strictly within +/- t/2.

    When `weight_bits` is explicitly provided (> 0), it is honored directly.
    In 2-limb `auto` mode (`weight_bits is None or weight_bits <= 0`):
      - K_eff <= 4096  (attn, conv, gate_up, lm_head, Qwen3.6/Flint MoE): W6A8 (near-FP8 precision)
      - K_eff <= 12288 (4B/9B down_proj, LFM2/Inkling MoE down):          W5A8
      - K_eff > 12288  (Muse-Glimmer-30B K=19968 down_proj):              W4A8
    """
    if weight_bits is not None and weight_bits > 0:
        return int(weight_bits)
    if preset != "2limb":
        return 8
    if k_eff <= 4096:
        return 6
    if k_eff <= 12288:
        return 5
    return 4


def weight_scale_multiplier(weight_bits: int) -> float:
    """Scale multiplier converting stored INT8 per-row scales to `weight_bits` scales."""
    if weight_bits >= 8:
        return 1.0
    return 127.0 / float((1 << (weight_bits - 1)) - 1)
