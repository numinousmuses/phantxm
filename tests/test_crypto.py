"""Cryptographic correctness, noise budget, and BSGS exactness tests."""

import time
import numpy as np
import pytest

from phantxm.crypto.params import DEFAULT_PARAMS
from phantxm.crypto.ntt import (
    NTTPlan,
    SlotEncoder,
    apply_automorphism_coeff,
    build_ntt_automorphism_perm,
    galois_element_for_step,
)
from phantxm.crypto.bgv import BGVContext
from phantxm.crypto.bsgs import (
    bsgs_matmul,
    pack_linear_matrix,
    quantize_activation_int,
    quantize_weights_int8,
)
from phantxm.crypto.wire import (
    deserialize_full_cts,
    deserialize_galois_keys,
    deserialize_seeded_cts,
    serialize_full_cts,
    serialize_galois_keys,
    serialize_seeded_cts,
)


def test_params_security_and_primes():
    p = DEFAULT_PARAMS
    assert p.N == 4096
    assert p.log2_QP <= 109.0, f"Exceeds 128-bit PQ threshold: {p.log2_QP}"
    assert p.log2_Q > 77.0
    for mod, psi in [(p.t, p.psi_t)] + list(zip(p.all_primes, p.all_psis)):
        assert (mod - 1) % (2 * p.N) == 0
        assert pow(psi, p.N, mod) == mod - 1
        assert pow(psi, 2 * p.N, mod) == 1


def test_ntt_roundtrip_and_negacyclic_mul():
    p = DEFAULT_PARAMS
    rng = np.random.default_rng(42)
    plan = NTTPlan(p.N, p.q_primes[0], p.q_psis[0])
    a = rng.integers(0, p.q_primes[0], size=(3, p.N), dtype=np.uint64)
    rt = plan.inverse(plan.forward(a))
    np.testing.assert_array_equal(rt, a)

    # Check negacyclic multiplication X^(N-1) * X = -1 mod (X^N + 1)
    x_n1 = np.zeros(p.N, dtype=np.uint64)
    x_n1[p.N - 1] = 1
    x_1 = np.zeros(p.N, dtype=np.uint64)
    x_1[1] = 1
    prod = plan.inverse((plan.forward(x_n1) * plan.forward(x_1)) % p.q_primes[0])
    expected = np.zeros(p.N, dtype=np.uint64)
    expected[0] = p.q_primes[0] - 1
    np.testing.assert_array_equal(prod, expected)


def test_slot_encoder_and_automorphisms():
    p = DEFAULT_PARAMS
    enc = SlotEncoder(p.N, p.t, p.psi_t)
    rng = np.random.default_rng(7)
    slots = rng.integers(-100000, 100000, size=p.N, dtype=np.int64)
    poly = enc.encode(slots)
    dec = enc.decode(poly, signed=True)
    np.testing.assert_array_equal(dec, slots)

    # Verify Galois left shift by k=13 on both 2048-slot rows
    k = 13
    g = galois_element_for_step(p.N, k)
    poly_rot = apply_automorphism_coeff(poly, g, p.t)
    dec_rot = enc.decode(poly_rot, signed=True)
    exp_rot = np.concatenate([np.roll(slots[: p.half_N], -k), np.roll(slots[p.half_N :], -k)])
    np.testing.assert_array_equal(dec_rot, exp_rot)

    # Verify NTT-domain permutation matches coefficient-domain automorphism
    perm = build_ntt_automorphism_perm(enc.ntt_t, g)
    ntt_rot = enc.ntt_t.forward(poly)[perm]
    np.testing.assert_array_equal(enc.ntt_t.inverse(ntt_rot), poly_rot)

    # Verify row swap (g = -1)
    g_swap = galois_element_for_step(p.N, -1)
    poly_swap = apply_automorphism_coeff(poly, g_swap, p.t)
    dec_swap = enc.decode(poly_swap, signed=True)
    exp_swap = np.concatenate([slots[p.half_N :], slots[: p.half_N]])
    np.testing.assert_array_equal(dec_swap, exp_swap)


def test_bgv_encrypt_decrypt_and_hoisted_rotation():
    ctx = BGVContext()
    p = ctx.params
    rng = np.random.default_rng(123)
    sk = ctx.keygen(rng)
    slots = rng.integers(-500000, 500000, size=p.N, dtype=np.int64)

    ct = ctx.encrypt(sk, slots, rng=rng)
    dec = ctx.decrypt(sk, ct)
    np.testing.assert_array_equal(dec, slots)

    fresh_noise = ctx.measure_noise_bits(sk, ct)
    assert fresh_noise < 38.0, f"Unexpectedly high fresh noise: {fresh_noise:.2f} bits"

    # Test hoisted rotations for baby step, giant step, and swap
    test_steps = [1, 7, 63, 64, 192, -1]
    gks = ctx.keygen_galois(sk, steps=test_steps, rng=rng)
    d_ntt = ctx.hoist_decompose(ct.c1)

    for step in test_steps:
        ct_rot = ctx.rotate_from_hoisted(ct, d_ntt, step, gks.keys[step])
        dec_rot = ctx.decrypt(sk, ct_rot)
        if step == -1:
            exp = np.concatenate([slots[p.half_N :], slots[: p.half_N]])
        else:
            exp = np.concatenate(
                [np.roll(slots[: p.half_N], -step), np.roll(slots[p.half_N :], -step)]
            )
        np.testing.assert_array_equal(dec_rot, exp)

    # Verify wire round-trip
    buf_up = serialize_seeded_cts([ct])
    assert len(buf_up) < 50_000  # ~49 KB seeded upload
    ct_up = deserialize_seeded_cts(buf_up)[0]
    np.testing.assert_array_equal(ctx.decrypt(sk, ct_up), slots)

    buf_down = serialize_full_cts([ct])
    assert len(buf_down) < 100_000  # ~98 KB full download
    ct_down = deserialize_full_cts(buf_down)[0]
    np.testing.assert_array_equal(ctx.decrypt(sk, ct_down), slots)

    buf_gk = serialize_galois_keys(gks)
    gks_rt = deserialize_galois_keys(buf_gk)
    ct_rot_rt = ctx.rotate(ct, 7, gks_rt.keys[7])
    np.testing.assert_array_equal(
        ctx.decrypt(sk, ct_rot_rt),
        np.concatenate([np.roll(slots[: p.half_N], -7), np.roll(slots[p.half_N :], -7)]),
    )


def test_bsgs_encrypted_matmul_qwen_dimensions():
    """Verify bit-exact encrypted matmul on Qwen 3.5 4B (2560x2560) & 9B (4096x4096) shapes."""
    ctx = BGVContext()
    p = ctx.params
    rng = np.random.default_rng(999)
    sk = ctx.keygen(rng)

    t0 = time.perf_counter()
    gks = ctx.keygen_galois(sk, rng=rng)
    kg_ms = (time.perf_counter() - t0) * 1000
    gk_mb = gks.wire_bytes() / (1024 * 1024)
    print(f"\n[BGV] Full BSGS keygen ({len(gks.keys)} keys): {kg_ms:.1f} ms | Wire size: {gk_mb:.2f} MB")

    for M, K in [(2560, 2560), (4096, 4096)]:
        W_fp = rng.normal(0.0, 0.02, size=(M, K)).astype(np.float32)
        x_fp = rng.normal(0.0, 1.0, size=(K,)).astype(np.float32)

        W_q, w_scales = quantize_weights_int8(W_fp)
        x_q, x_scale = quantize_activation_int(x_fp, bits=10)

        # Pad x_q to N=4096 and encrypt
        x_pad = np.zeros(p.N, dtype=np.int64)
        x_pad[:K] = x_q
        ct_x = ctx.encrypt(sk, x_pad, rng=rng)

        packed = pack_linear_matrix(W_q, w_scales, params=p)
        t1 = time.perf_counter()
        ct_y_list = bsgs_matmul(ctx, packed, [ct_x], gks)
        mm_s = time.perf_counter() - t1

        noise_bits = ctx.measure_noise_bits(sk, ct_y_list[0])
        y_dec_int = ctx.decrypt(sk, ct_y_list[0])[:M]
        y_exact_int = (W_q.astype(np.int64) @ x_q.astype(np.int64))

        print(
            f"[BSGS {M}x{K}] Python CPU time: {mm_s:.2f}s | "
            f"Noise: {noise_bits:.2f} / {p.log2_Q - 1:.2f} bits "
            f"(margin: {p.log2_Q - 1 - noise_bits:.2f} bits)"
        )

        # 100% BIT-EXACT INTEGER PARITY!
        np.testing.assert_array_equal(y_dec_int, y_exact_int)

        # Check FP32 accuracy vs unquantized PyTorch matmul
        y_fp_enc = y_dec_int.astype(np.float32) * (w_scales * x_scale)
        y_fp_ref = W_fp @ x_fp
        rel_err = np.linalg.norm(y_fp_enc - y_fp_ref) / np.linalg.norm(y_fp_ref)
        print(f"[BSGS {M}x{K}] Relative L2 error vs FP32: {rel_err:.5f}")
        assert rel_err < 0.015, f"Relative error too high: {rel_err}"
