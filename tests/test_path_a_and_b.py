"""Local cryptographic & end-to-end transformer verification tests for Path A (2PC FSS) and Path B (1-Server CKKS)."""

from __future__ import annotations

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from phantxm.ckks_1srv.ckks_engine import RNSCKKSContext
from phantxm.ckks_1srv.poly_distill import CKKSPolyStudentModel, bench_rns_ckks_silicon
from phantxm.fss_2pc.primitives import (
    FRAC_BITS,
    GeometricPositiveSplineSpec,
    Ring64PublicLinear,
    build_public_lut_nbits,
    dcf_eval_batch,
    dcf_gen_batch,
    dpf_eval_domain,
    dpf_gen_batch,
    eval_ars_trunc_finish,
    eval_ars_trunc_local_mask,
    eval_dpf_lut_finish,
    eval_dpf_lut_local_mask,
    eval_positive_dcf_piecewise,
    float_to_ring64,
    gen_ars_trunc_keys,
    gen_dpf_lut_keys,
    gen_positive_dcf_spline_keys,
    ring64_to_float,
    secret_share_ring64,
)
from phantxm.fss_2pc.runtime import (
    ACT_SCALE,
    FSSSinglePartyEngine,
    _server_2pc_next_embedding_from_logits,
    generate_argmax_offline_keys,
    run_2party_lockstep_forward,
)


def test_path_a_dpf_dcf_ars_and_ring64_matmul():
    dev = torch.device("cpu")
    gen = torch.Generator(device=dev).manual_seed(1234)

    # 1. Test BGI16 DPF exactness
    alphas = torch.tensor([0, 7, 19, 63], dtype=torch.int64)
    betas = torch.tensor([1, 5, -9, 42], dtype=torch.int64)
    k0, k1 = dpf_gen_batch(alphas, betas, n_bits=6, generator=gen)
    y0 = dpf_eval_domain(0, k0, n_bits=6, domain_size=64)
    y1 = dpf_eval_domain(1, k1, n_bits=6, domain_size=64)
    rec = y0 + y1
    for b in range(4):
        expected = torch.zeros(64, dtype=torch.int64)
        expected[alphas[b]] = betas[b]
        assert torch.equal(rec[b], expected)

    # 2. Test BGI21 64-bit DCF exactness across boundary points (x < alpha, x == alpha, x > alpha)
    alpha64 = torch.tensor([100, 1 << 40, -500, 0], dtype=torch.int64)  # -500 is huge unsigned > 2^63!
    beta64 = torch.tensor([1, 77, -33, 9], dtype=torch.int64)
    dk0, dk1 = dcf_gen_batch(alpha64, beta64, n_bits=64, generator=gen)
    xs = torch.tensor([99, 1 << 40, 500, 5], dtype=torch.int64)
    d0 = dcf_eval_batch(0, dk0, xs, n_bits=64)
    d1 = dcf_eval_batch(1, dk1, xs, n_bits=64)
    # Unsigned < comparison: 99 < 100 (True->1), 2^40 < 2^40 (False->0), 500 < uint64(-500) (True->-33), 5 < 0 (False->0)
    assert torch.equal(d0 + d1, torch.tensor([1, 0, -33, 0], dtype=torch.int64))

    # 3. Test wrap-free ARS 64-bit fixed-point truncation across negative & positive values
    vals_fp = torch.tensor([-123.456, -0.025, 0.0, 0.375, 891.25], dtype=torch.float32)
    x_int = float_to_ring64(vals_fp, frac_bits=30)
    s0, s1 = secret_share_ring64(x_int, generator=gen)
    ak0, ak1 = gen_ars_trunc_keys(vals_fp.numel(), shift_bits=15, device=dev, generator=gen)
    z = eval_ars_trunc_local_mask(s0, ak0) + eval_ars_trunc_local_mask(s1, ak1)
    t0 = eval_ars_trunc_finish(z, ak0, vals_fp.shape)
    t1 = eval_ars_trunc_finish(z, ak1, vals_fp.shape)
    rec_fp = ring64_to_float(t0 + t1, frac_bits=15).float()
    assert torch.max(torch.abs(rec_fp - vals_fp)).item() < 2e-4

    # 4. Test Balanced-Byte INT8->INT32 Ring64PublicLinear exact mod-2^64 arithmetic
    W = torch.randn(37, 52) * 0.4
    b = torch.randn(37) * 0.1
    lin = Ring64PublicLinear(W, b)
    x_f = torch.randn(5, 52) * 2.5
    x_i = float_to_ring64(x_f, frac_bits=15)
    xs0, xs1 = secret_share_ring64(x_i, generator=gen)
    ys0 = lin.forward_share(0, xs0)
    ys1 = lin.forward_share(1, xs1)
    y_rec = ring64_to_float(ys0 + ys1, frac_bits=15 + lin.w_bits).float()
    y_ref = x_f @ W.t() + b
    assert torch.max(torch.abs(y_rec - y_ref)).item() < 2e-3

    # 5. Test DPF-LUT SiLU & Wide Geometric DCF rsqrt
    lut = build_public_lut_nbits("silu", n_bits=10, in_frac_bits=15, shift_bits=11, out_frac_bits=15)
    g_fp = torch.tensor([-8.0, -1.5, 0.0, 1.5, 9.25])
    g0, g1 = secret_share_ring64(float_to_ring64(g_fp, 15), generator=gen)
    lk0, lk1 = gen_dpf_lut_keys(g_fp.numel(), 10, 11, dev, generator=gen)
    zl = eval_dpf_lut_local_mask(g0, lk0) + eval_dpf_lut_local_mask(g1, lk1)
    sl_rec = ring64_to_float(
        eval_dpf_lut_finish(zl, lk0, lut, g_fp.shape) + eval_dpf_lut_finish(zl, lk1, lut, g_fp.shape), 15
    ).float()
    assert torch.max(torch.abs(sl_rec - torch.nn.functional.silu(g_fp))).item() < 0.04

    spec = GeometricPositiveSplineSpec("rsqrt", in_frac_bits=15, out_frac_bits=15, num_intervals=256)
    pos_fp = torch.tensor([0.01, 0.25, 1.0, 16.0, 400.0])
    p0, p1 = secret_share_ring64(float_to_ring64(pos_fp, 15), generator=gen)
    (r0, dcf0, w0), (r1, dcf1, w1) = gen_positive_dcf_spline_keys(spec, pos_fp.numel(), dev, gen)
    zs = (p0 + r0) + (p1 + r1)
    rs_rec = ring64_to_float(
        eval_positive_dcf_piecewise(0, zs, dcf0, w0, spec.mid_values_int)
        + eval_positive_dcf_piecewise(1, zs, dcf1, w1, spec.mid_values_int),
        15,
    ).float()
    rel_err = torch.abs(rs_rec - torch.rsqrt(pos_fp + 1e-6)) / torch.rsqrt(pos_fp + 1e-6)
    assert torch.max(rel_err).item() < 0.04


def test_path_a_qwen3_2party_transformer_parity():
    torch.manual_seed(99)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    ids = torch.tensor([[3, 17, 42, 91, 12]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = model(input_ids=ids, use_cache=False).logits[0].float()

    dev = torch.device("cpu")
    eng0 = FSSSinglePartyEngine(0, model, dev, spline_intervals=192)
    eng1 = FSSSinglePartyEngine(1, model, dev, spline_intervals=192)
    fss_logits, stats = run_2party_lockstep_forward(eng0, eng1, ids, use_cache=False, seed=2026)

    cos_sim = torch.nn.functional.cosine_similarity(ref_logits, fss_logits, dim=-1).mean().item()
    assert cos_sim > 0.995, f"Expected >0.995 cosine sim, got {cos_sim}"
    assert stats["wire_shannon_entropy_bits_per_byte"] > 7.5
    assert stats["server0_share_entropy_bits_per_byte"] > 7.5


def test_path_b_rns_ckks_2gen_keys_bsgs_k8_bootstrap_and_poly_student():
    # 1. Full RNS-CKKS engine test (2-gen key composition, K=8 interleaved BSGS, Tree MUX, 4-stage Bootstrap)
    res = bench_rns_ckks_silicon(N=128, device="cpu")
    assert res["seeded_2gen_keys"]["derived_3hop_rotation_max_err"] < 1e-5
    assert res["empty_slot_bsgs_matmul"]["k8_max_abs_err"] < 1e-4
    assert res["empty_slot_bsgs_matmul"]["k8_mean_cosine_sim"] > 0.99999
    assert res["encrypted_eagle_tree_mux"]["selected_token_state_max_err"] < 1e-4
    assert res["rns_ckks_bootstrap"]["evalmod_wrap_removal_max_err"] < 2e-3

    # 2. Pure-Polynomial Qwen3 Student calibration & forward pass (0 non-polynomial ops!)
    torch.manual_seed(77)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
    )
    teacher = Qwen3ForCausalLM(cfg).eval()
    student = CKKSPolyStudentModel(teacher, lora_rank=4)
    ids = torch.randint(0, 128, (1, 16))

    student.set_calibrating(True)
    with torch.no_grad():
        _ = student(ids)
    student.finalize_calibration()

    logits, hids = student(ids, return_hidden=True)
    assert logits.shape == (1, 16, 128)
    assert len(hids) == 2
    assert torch.isfinite(logits).all()
