"""Secret keys, RLWE errors and public seeds must come from a CSPRNG keyed by the OS.

What these tests pin down:

  * Key generation reads a full 256-bit seed from `os.urandom`, and every bit of it
    changes the key. Two seeds that share their low 64 bits give different keys.
  * Every error polynomial is exactly the ChaCha20 stream of a 32-byte noise key read
    from the OS. The reference here is a scalar ChaCha20 written in plain Python ints,
    checked against the RFC 8439 test vector, so it shares no code with the library.
  * No OS read that feeds a public seed (sent to the server) also feeds the errors.
    Holding the public seeds fixed and changing only the noise key changes the errors.
  * The Rust, NumPy and CUDA implementations produce the same streams.

The first and third points fail on the old code, which seeded keygen from 8 bytes and
drew public seeds and errors from one 64-bit or 128-bit seed. The CUDA tests skip on a
machine without a GPU; `modal run phantxm/modal_app.py --action test_gpu` runs them.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest

from phantxm.crypto.bgv import BGVContext
from phantxm.crypto.params import DEFAULT_PARAMS, PARAMS_2LIMB

# Restated here on purpose: changing a tag in the library changes every stream.
DOMAIN_SECRET_KEY = 0x50485801
DOMAIN_ENCRYPT_ERROR = 0x50485802
DOMAIN_GALOIS_ERROR = 0x50485803
DOMAIN_PUBLIC_SEED = 0x50485804

N = 4096
M32 = 0xFFFFFFFF
PRESETS = {"3limb": DEFAULT_PARAMS, "2limb": PARAMS_2LIMB}


# ---------------------------------------------------------------------------
# Independent scalar ChaCha20 reference (plain Python ints, no NumPy)
# ---------------------------------------------------------------------------
def _rotl(v: int, n: int) -> int:
    return ((v << n) & M32) | (v >> (32 - n))


def _ref_block(key: bytes, w12: int, w13: int, w14: int, w15: int) -> list[int]:
    """One 20-round ChaCha20 block with explicit state words 12..15 -> 16 output words."""
    assert len(key) == 32
    init = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574]
    init += [int.from_bytes(key[4 * i : 4 * i + 4], "little") for i in range(8)]
    init += [w12, w13, w14, w15]
    s = list(init)

    def qr(a: int, b: int, c: int, d: int) -> None:
        s[a] = (s[a] + s[b]) & M32; s[d] = _rotl(s[d] ^ s[a], 16)
        s[c] = (s[c] + s[d]) & M32; s[b] = _rotl(s[b] ^ s[c], 12)
        s[a] = (s[a] + s[b]) & M32; s[d] = _rotl(s[d] ^ s[a], 8)
        s[c] = (s[c] + s[d]) & M32; s[b] = _rotl(s[b] ^ s[c], 7)

    for _ in range(10):
        qr(0, 4, 8, 12); qr(1, 5, 9, 13); qr(2, 6, 10, 14); qr(3, 7, 11, 15)
        qr(0, 5, 10, 15); qr(1, 6, 11, 12); qr(2, 7, 8, 13); qr(3, 4, 9, 14)
    return [(x + y) & M32 for x, y in zip(s, init)]


def _ref_stream_block(key: bytes, counter: int, index: int, domain: int) -> list[int]:
    return _ref_block(key, counter, 0, index, domain)


def _ref_ternary(key: bytes, n: int = N) -> np.ndarray:
    out: list[int] = []
    counter = 0
    while len(out) < n:
        for w in _ref_stream_block(key, counter, 0, DOMAIN_SECRET_KEY):
            if w != M32 and len(out) < n:
                out.append(w % 3 - 1)
        counter += 1
    return np.array(out, dtype=np.int64)


def _ref_cbd(key: bytes, index: int, domain: int) -> np.ndarray:
    e = np.zeros(N, dtype=np.int64)
    mask = (1 << 20) - 1
    for c in range(N // 8):
        w = _ref_stream_block(key, c, index, domain)
        for j in range(8):
            e[c + 512 * j] = bin(w[2 * j] & mask).count("1") - bin(w[2 * j + 1] & mask).count("1")
    return e


def _ref_public_seed(seed_key: bytes, index: int) -> bytes:
    words = _ref_stream_block(seed_key, 0, index, DOMAIN_PUBLIC_SEED)[:8]
    return b"".join(w.to_bytes(4, "little") for w in words)


def _key(tag: str) -> bytes:
    return hashlib.sha256(tag.encode()).digest()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ctx(preset: str, path: str) -> BGVContext:
    ctx = BGVContext(PRESETS[preset])
    if path == "native":
        if ctx._fast is None:
            pytest.skip("phantxm_native is not built")
    else:
        ctx._fast = None
    return ctx


def _recover_error(ctx: BGVContext, sk, c0: np.ndarray, c1: np.ndarray, t: int | None = None):
    """Split c0 + c1*s = m + t*e (centered mod Q) into (e, m), exactly, with Python ints."""
    p = ctx.params
    t = p.t if t is None else t
    acc = np.zeros(p.N, dtype=object)
    for l, (plan, ql) in enumerate(zip(ctx.ntt_q, p.q_primes)):
        v_ntt = (c0[l].astype(np.uint64) + c1[l].astype(np.uint64) * sk.s_ntt_qp[l]) % np.uint64(ql)
        y = (plan.inverse(v_ntt).astype(object) * p.q_hat_inv_mod_q[l]) % ql
        acc = acc + y * p.q_hat[l]
    v = acc % p.Q
    v = np.where(v > p.Q // 2, v - p.Q, v)
    m = v % t
    m = np.where(m > t // 2, m - t, m)
    e = (v - m) // t
    return e.astype(np.int64), m.astype(np.int64)


class ScriptedUrandom:
    """Stand-in for `os.urandom`. Read number k returns bytes that depend only on k and on
    whether k is the one read this run was told to change."""

    def __init__(self, changed: int | None = None) -> None:
        self.changed = changed
        self.sizes: list[int] = []

    @staticmethod
    def bytes_for(k: int, n: int, changed: bool = False) -> bytes:
        tag = b"changed" if changed else b"base"
        return hashlib.shake_256(tag + b":" + str(k).encode()).digest(n)

    def __call__(self, n: int) -> bytes:
        k = len(self.sizes)
        self.sizes.append(n)
        return self.bytes_for(k, n, changed=(k == self.changed))


def _run_scripted(monkeypatch, op, changed: int | None = None):
    fake = ScriptedUrandom(changed)
    with monkeypatch.context() as m:
        m.setattr(os, "urandom", fake)
        public, errors = op()
    return bytes(public), np.asarray(errors), fake


def _assert_public_seeds_cannot_reproduce_errors(monkeypatch, op, stream_of_row, domain) -> None:
    """Change one OS read at a time and watch which outputs move.

    `op()` returns (public seed bytes, recovered errors (rows, N)). The checks:
      1. some OS read feeds the errors, and it is a 32-byte key;
      2. no OS read feeds both the public seeds and the errors;
      3. the errors are exactly the reference ChaCha20 stream of that 32-byte key.
    """
    public0, err0, base = _run_scripted(monkeypatch, op)
    assert base.sizes, "the operation never read os.urandom"
    assert np.abs(err0).max() <= 20 and np.abs(err0).max() > 0, "recovered errors are not CBD(20)"

    feeds_public, feeds_error = [], []
    for k in range(len(base.sizes)):
        public_k, err_k, _ = _run_scripted(monkeypatch, op, changed=k)
        if public_k != public0:
            feeds_public.append(k)
        if not np.array_equal(err_k, err0):
            feeds_error.append(k)

    assert feeds_public, "no OS read feeds the public seeds"
    assert feeds_error, "no OS read feeds the error stream"
    shared = sorted(set(feeds_public) & set(feeds_error))
    assert not shared, (
        f"OS read(s) {shared} feed both the public seeds and the errors, so seed material "
        f"the server sees is tied to the secret noise (read sizes: {base.sizes})"
    )
    assert len(feeds_error) == 1, f"expected one noise key, found reads {feeds_error}"
    k_noise = feeds_error[0]
    assert base.sizes[k_noise] == 32, (
        f"the noise key must be a 256-bit OS read, got {base.sizes[k_noise] * 8} bits"
    )

    noise_key = ScriptedUrandom.bytes_for(k_noise, 32)
    for row in range(err0.shape[0]):
        np.testing.assert_array_equal(
            err0[row], _ref_cbd(noise_key, stream_of_row(row), domain),
            err_msg=f"error row {row} is not the ChaCha20 stream of the noise key",
        )


def _slots(B: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(-100, 100, size=(B, N), dtype=np.int64)


# ---------------------------------------------------------------------------
# The reference itself
# ---------------------------------------------------------------------------
def test_reference_chacha20_matches_rfc8439_vector():
    # RFC 8439 section 2.3.2: key 00..1f, counter 1, nonce 00:00:00:09:00:00:00:4a:00:00:00:00.
    out = _ref_block(bytes(range(32)), 1, 0x09000000, 0x4A000000, 0x00000000)
    assert out == [
        0xE4E7F110, 0x15593BD1, 0x1FDD0F50, 0xC47120A3,
        0xC7F4D1C7, 0x0368C033, 0x9AAA2204, 0x4E6CD4C3,
        0x466482D2, 0x09AA9F07, 0x05D7C214, 0xA2028BD9,
        0xD19C12B5, 0xB94E16DE, 0xE883D0CB, 0x4E3C50A2,
    ]


def test_numpy_sampler_matches_scalar_reference():
    from phantxm.crypto import sampling

    assert sampling.DOMAIN_SECRET_KEY == DOMAIN_SECRET_KEY
    assert sampling.DOMAIN_ENCRYPT_ERROR == DOMAIN_ENCRYPT_ERROR
    assert sampling.DOMAIN_GALOIS_ERROR == DOMAIN_GALOIS_ERROR
    assert sampling.DOMAIN_PUBLIC_SEED == DOMAIN_PUBLIC_SEED

    key = _key("numpy-vs-scalar")
    blocks = sampling.chacha20_blocks(key, np.array([0, 1, 511, 2**32 - 1]), 7, DOMAIN_ENCRYPT_ERROR)
    for row, counter in zip(blocks, (0, 1, 511, 2**32 - 1)):
        assert row.tolist() == _ref_stream_block(key, counter, 7, DOMAIN_ENCRYPT_ERROR)

    np.testing.assert_array_equal(sampling.sample_ternary(key), _ref_ternary(key))
    for index, domain in ((0, DOMAIN_ENCRYPT_ERROR), (5, DOMAIN_ENCRYPT_ERROR), (11, DOMAIN_GALOIS_ERROR)):
        np.testing.assert_array_equal(sampling.sample_cbd(key, index, domain), _ref_cbd(key, index, domain))
    np.testing.assert_array_equal(
        sampling.sample_cbd_batch(key, [3, 4], DOMAIN_ENCRYPT_ERROR),
        np.stack([_ref_cbd(key, 3, DOMAIN_ENCRYPT_ERROR), _ref_cbd(key, 4, DOMAIN_ENCRYPT_ERROR)]),
    )
    seeds = sampling.derive_public_seeds(key, 3)
    assert [bytes(s) for s in seeds] == [_ref_public_seed(key, i) for i in range(3)]

    with pytest.raises(ValueError):
        sampling.sample_ternary(key[:8])


def test_sampled_distributions():
    from phantxm.crypto import sampling

    s = np.concatenate([sampling.sample_ternary(_key(f"dist-{i}")) for i in range(8)])
    counts = np.bincount(s + 1, minlength=3)
    assert set(np.unique(s)) == {-1, 0, 1}
    # 32,768 draws at p = 1/3: sigma = 85, so 430 is five sigma.
    assert np.all(np.abs(counts - s.size / 3) < 430), counts

    e = sampling.sample_cbd_batch(_key("dist-cbd"), np.arange(32), DOMAIN_ENCRYPT_ERROR)
    assert e.min() >= -20 and e.max() <= 20
    assert abs(e.mean()) < 0.05            # 131,072 samples, sigma of the mean = 0.0087
    assert abs(e.var() - 10.0) < 0.25      # eta / 2 = 10
    assert not np.array_equal(e[0], e[1])  # distinct indices are distinct streams


# ---------------------------------------------------------------------------
# Key generation: 256 bits from the OS, all of them used
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("path", ["native", "python"])
@pytest.mark.parametrize("preset", ["3limb", "2limb"])
def test_keygen_uses_a_full_256_bit_os_seed(monkeypatch, preset, path):
    ctx = _ctx(preset, path)
    requested: list[int] = []

    def keygen_from(seed: bytes):
        def fake_urandom(n: int) -> bytes:
            requested.append(n)
            assert n <= len(seed), f"keygen asked the OS for {n} bytes"
            return seed[:n]

        with monkeypatch.context() as m:
            m.setattr(os, "urandom", fake_urandom)
            return ctx.keygen()

    base = _key("keygen-base")
    sk = keygen_from(base)
    np.testing.assert_array_equal(keygen_from(base).s_coeff, sk.s_coeff)

    # Two seeds that agree on their low 64 bits (and on 255 of 256 bits) give different keys.
    for byte in (8, 15, 16, 24, 31):
        other = bytearray(base)
        other[byte] ^= 0x01
        assert bytes(other[:8]) == base[:8]
        sk_other = keygen_from(bytes(other))
        differing = int(np.count_nonzero(sk_other.s_coeff != sk.s_coeff))
        assert differing > 2000, (
            f"two 256-bit seeds that differ only in bit {8 * byte} gave keys differing in "
            f"{differing} of {N} coefficients: keygen ignores seed bits above bit {8 * byte - 1}"
        )
    assert max(requested) >= 32, f"keygen read only {max(requested)} bytes from the OS"

    # The key is exactly the ChaCha20 ternary stream of the 32-byte seed.
    np.testing.assert_array_equal(sk.s_coeff, _ref_ternary(base))
    for l, (plan, q) in enumerate(zip(ctx.ntt_qp, ctx.params.all_primes)):
        np.testing.assert_array_equal(sk.s_ntt_qp[l], plan.forward(np.mod(sk.s_coeff, q).astype(np.uint64)))


def test_keygen_without_a_seed_is_fresh_each_time():
    ctx = BGVContext(PARAMS_2LIMB)
    a, b = ctx.keygen(), ctx.keygen()
    assert np.count_nonzero(a.s_coeff != b.s_coeff) > 2000


def test_native_sampler_rejects_short_or_integer_seeds():
    native = pytest.importorskip("phantxm_native")
    fast = native.FastBGV("2limb")
    with pytest.raises(ValueError):
        fast.keygen_secret(b"\x01" * 8)
    with pytest.raises(TypeError):
        fast.keygen_secret(1234)
    ctx = BGVContext(PARAMS_2LIMB)
    sk = ctx.keygen()
    seeds = np.zeros((1, 32), dtype=np.uint8)
    with pytest.raises(ValueError):
        fast.encrypt_batch(sk.s_ntt_qp, _slots(1), seeds, b"\x01" * 16)


# ---------------------------------------------------------------------------
# Errors: ChaCha20 of a secret key that shares nothing with the public seeds
# ---------------------------------------------------------------------------
def _op_encrypt(ctx, sk):
    ct = ctx.encrypt(sk, _slots(1)[0])
    e, _ = _recover_error(ctx, sk, ct.c0, ct.c1)
    return ct.seed, e[None]


def _op_encrypt_batch(ctx, sk):
    cts = ctx.encrypt_batch(sk, _slots(3))
    return b"".join(ct.seed for ct in cts), np.stack([_recover_error(ctx, sk, ct.c0, ct.c1)[0] for ct in cts])


def _op_encrypt_batch_arrays(ctx, sk):
    seeds, c0 = ctx.encrypt_batch_arrays(sk, _slots(3))
    c1 = ctx.expand_seeds_fast(seeds, ctx.params.q_primes)
    return seeds.tobytes(), np.stack([_recover_error(ctx, sk, c0[b], c1[b])[0] for b in range(3)])


def _op_fused_wire(ctx, sk):
    from phantxm.crypto.wire import deserialize_seeded_arrays

    x = np.random.default_rng(3).normal(size=(2, 5000)).astype(np.float32)  # 2 tokens x 2 CTs
    buf, _ = ctx.quantize_encrypt_wire_seeded(sk, x, 8, 0)
    c0, c1 = deserialize_seeded_arrays(buf, ctx)
    B = c0.shape[0]
    assert B == 4
    return buf[4 : 4 + 32 * B], np.stack([_recover_error(ctx, sk, c0[b], c1[b])[0] for b in range(B)])


_ENCRYPT_OPS = {
    "encrypt": _op_encrypt,
    "encrypt_batch": _op_encrypt_batch,
    "encrypt_batch_arrays": _op_encrypt_batch_arrays,
    "quantize_encrypt_wire_seeded": _op_fused_wire,
}


@pytest.mark.parametrize("path", ["native", "python"])
@pytest.mark.parametrize("preset", ["3limb", "2limb"])
@pytest.mark.parametrize("op_name", list(_ENCRYPT_OPS))
def test_public_seeds_cannot_reproduce_the_error_stream(monkeypatch, op_name, preset, path):
    ctx = _ctx(preset, path)
    sk = ctx.keygen(np.random.default_rng(1))
    op = _ENCRYPT_OPS[op_name]
    _assert_public_seeds_cannot_reproduce_errors(
        monkeypatch, lambda: op(ctx, sk), stream_of_row=lambda row: row, domain=DOMAIN_ENCRYPT_ERROR
    )


@pytest.mark.parametrize("path", ["native", "python"])
@pytest.mark.parametrize("preset", ["3limb", "2limb"])
def test_galois_key_errors_are_keyed_separately_from_public_seeds(monkeypatch, preset, path):
    ctx = _ctx(preset, path)
    p = ctx.params
    sk = ctx.keygen(np.random.default_rng(2))
    steps = [1, -1]
    l = p.num_q  # the special prime: never the digit's own limb, so b = -a*s + t*e there
    q_l = p.all_primes[l]
    t_inv = pow(p.t, -1, q_l)

    def op():
        gks = ctx.keygen_galois(sk, steps=steps)
        public, errors = b"", []
        for step in steps:
            gk = gks.keys[step]
            a = gk.expand(p)
            public += b"".join(gk.a_seeds)
            for j in range(p.num_q):
                te = (gk.b_ntt[j, l].astype(np.uint64) + a[j, l] * sk.s_ntt_qp[l]) % np.uint64(q_l)
                e = (ctx.ntt_qp[l].inverse(te) * np.uint64(t_inv)) % np.uint64(q_l)
                errors.append(np.where(e > q_l // 2, e.astype(np.int64) - q_l, e.astype(np.int64)))
        return public, np.stack(errors)

    _assert_public_seeds_cannot_reproduce_errors(
        monkeypatch, op, stream_of_row=lambda row: row, domain=DOMAIN_GALOIS_ERROR
    )


def test_encryption_still_decrypts_and_fresh_calls_use_fresh_noise():
    for preset in PRESETS:
        ctx = BGVContext(PRESETS[preset])
        sk = ctx.keygen()
        slots = _slots(4, seed=9)
        seeds_a, c0_a = ctx.encrypt_batch_arrays(sk, slots)
        seeds_b, c0_b = ctx.encrypt_batch_arrays(sk, slots)
        c1_a = ctx.expand_seeds_fast(seeds_a, ctx.params.q_primes)
        np.testing.assert_array_equal(ctx.decrypt_batch_arrays(sk, c0_a, c1_a), slots)
        assert not np.array_equal(seeds_a, seeds_b)
        e_a = np.stack([_recover_error(ctx, sk, c0_a[b], c1_a[b])[0] for b in range(4)])
        c1_b = ctx.expand_seeds_fast(seeds_b, ctx.params.q_primes)
        e_b = np.stack([_recover_error(ctx, sk, c0_b[b], c1_b[b])[0] for b in range(4)])
        assert not np.array_equal(e_a, e_b)
        assert len({e_a[b].tobytes() for b in range(4)}) == 4  # one stream per ciphertext


@pytest.mark.parametrize("preset", ["3limb", "2limb"])
def test_native_and_numpy_paths_are_bit_identical(preset):
    native = _ctx(preset, "native")
    numpy_ctx = _ctx(preset, "python")

    sk_n = native.keygen(np.random.default_rng(11))
    sk_p = numpy_ctx.keygen(np.random.default_rng(11))
    np.testing.assert_array_equal(sk_n.s_coeff, sk_p.s_coeff)
    np.testing.assert_array_equal(sk_n.s_ntt_qp, sk_p.s_ntt_qp)

    slots = _slots(3, seed=4)
    seeds_n, c0_n = native.encrypt_batch_arrays(sk_n, slots, np.random.default_rng(12))
    seeds_p, c0_p = numpy_ctx.encrypt_batch_arrays(sk_p, slots, np.random.default_rng(12))
    np.testing.assert_array_equal(seeds_n, seeds_p)
    np.testing.assert_array_equal(c0_n, c0_p)

    gk_n = native.keygen_galois(sk_n, steps=[1, -1], rng=np.random.default_rng(13))
    gk_p = numpy_ctx.keygen_galois(sk_p, steps=[1, -1], rng=np.random.default_rng(13))
    for step in (1, -1):
        assert gk_n.keys[step].a_seeds == gk_p.keys[step].a_seeds
        np.testing.assert_array_equal(gk_n.keys[step].b_ntt, gk_p.keys[step].b_ntt)


# ---------------------------------------------------------------------------
# CUDA kernels (skipped without a GPU)
# ---------------------------------------------------------------------------
def _cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    return torch


def _u32(t) -> np.ndarray:
    return np.ascontiguousarray(t.cpu().numpy()).view(np.uint32)


def test_cuda_cheetah_encrypt_matches_the_reference_streams():
    torch = _cuda()
    from phantxm.cuda.cheetah_engine import CheetahClientCrypto

    ctx = BGVContext(PARAMS_2LIMB)
    sk = ctx.keygen()
    cli = CheetahClientCrypto(ctx, sk, device="cuda:0")
    K, w_w, t = 300, 128, 1 << 24
    x_int = np.random.default_rng(5).integers(-127, 128, size=(2, K)).astype(np.int32)
    x_int[:, 0] = 127  # max |x| = 127, so the per-token scale is exactly 1
    x_gpu = torch.from_numpy(x_int.astype(np.float32)).to("cuda:0")
    seed_key, noise_key = _key("gpu-seed-key"), _key("gpu-noise-key")

    def run(sk_bytes: bytes, nk_bytes: bytes):
        seeds, c0, c1, _ = cli.ext.client_encrypt(
            x_gpu, 8, w_w, cli.s_ntt_q, cli.psi_br_q, cli.psi_br_shoup_q, sk_bytes, nk_bytes, True
        )
        seeds, c0, c1 = seeds.cpu().numpy(), _u32(c0), _u32(c1)
        rec = [_recover_error(ctx, sk, c0[b], c1[b], t=t) for b in range(c0.shape[0])]
        return seeds, np.stack([r[0] for r in rec]), np.stack([r[1] for r in rec])

    seeds, e, m = run(seed_key, noise_key)
    assert seeds.shape == (6, 32)  # 2 tokens x ceil(300 / 128) column tiles
    for b in range(6):
        assert bytes(seeds[b]) == _ref_public_seed(seed_key, b)
        np.testing.assert_array_equal(e[b], _ref_cbd(noise_key, b, DOMAIN_ENCRYPT_ERROR))
        tok, c = divmod(b, 3)
        expected_m = np.zeros(N, dtype=np.int64)
        chunk = x_int[tok, c * w_w : (c + 1) * w_w]
        expected_m[: chunk.shape[0]] = chunk
        np.testing.assert_array_equal(m[b], expected_m)

    # Same public seeds, different noise key: the errors change and nothing public does.
    seeds2, e2, _ = run(seed_key, _key("gpu-noise-key-2"))
    np.testing.assert_array_equal(seeds2, seeds)
    assert not np.array_equal(e2, e)
    # Different public seeds, same noise key: the errors stay put.
    seeds3, e3, _ = run(_key("gpu-seed-key-2"), noise_key)
    assert not np.array_equal(seeds3, seeds)
    np.testing.assert_array_equal(e3, e)

    with pytest.raises(Exception):
        cli.ext.client_encrypt(
            x_gpu, 8, w_w, cli.s_ntt_q, cli.psi_br_q, cli.psi_br_shoup_q, seed_key, b"\x00" * 8, True
        )


def test_cuda_cheetah_client_keys_errors_separately_from_public_seeds(monkeypatch):
    torch = _cuda()
    from phantxm.cuda.cheetah_engine import CheetahClientCrypto

    ctx = BGVContext(PARAMS_2LIMB)
    sk = ctx.keygen()
    cli = CheetahClientCrypto(ctx, sk, device="cuda:0")
    x_gpu = torch.from_numpy(np.random.default_rng(6).normal(size=(2, 300)).astype(np.float32)).to("cuda:0")

    def op():
        seeds, c0, c1, _ = cli.encrypt_gpu(x_gpu, act_bits=8, w_w=128, return_c1=True)
        c0, c1 = _u32(c0), _u32(c1)
        errors = np.stack([_recover_error(ctx, sk, c0[b], c1[b], t=1 << 24)[0] for b in range(c0.shape[0])])
        return seeds.cpu().numpy().tobytes(), errors

    _assert_public_seeds_cannot_reproduce_errors(
        monkeypatch, op, stream_of_row=lambda row: row, domain=DOMAIN_ENCRYPT_ERROR
    )


@pytest.mark.parametrize("preset", ["2limb", "3limb"])
def test_cuda_bsgs_client_keys_errors_separately_from_public_seeds(monkeypatch, preset):
    torch = _cuda()
    from phantxm.cuda.client_crypto import CUDAClientCrypto

    ctx = BGVContext(PRESETS[preset])
    p = ctx.params
    sk = ctx.keygen()
    x_int = np.random.default_rng(7).integers(-127, 128, size=(2, 5000)).astype(np.int32)
    x_int[:, 0] = 127
    x_gpu = torch.from_numpy(x_int.astype(np.float32)).to("cuda:0")
    expected_slots = np.zeros((2, 2 * N), dtype=np.int64)
    expected_slots[:, :5000] = x_int
    expected_slots = expected_slots.reshape(4, N)

    def op():
        # Built inside the scripted region so the public seed pool is an observed OS read too.
        cli = CUDAClientCrypto(ctx, sk, device="cuda:0")
        seeds_gpu, c0_gpu, _ = cli.quantize_and_encrypt_gpu(x_gpu, act_bits=8, half_mode=0)
        c0 = _u32(c0_gpu)
        c1 = _u32(cli.ext.expand_seeds_chacha20_q(seeds_gpu))
        np.testing.assert_array_equal(ctx.decrypt_batch_arrays(sk, c0, c1), expected_slots)
        errors = np.stack([_recover_error(ctx, sk, c0[b], c1[b])[0] for b in range(c0.shape[0])])
        return seeds_gpu.cpu().numpy().tobytes(), errors

    _assert_public_seeds_cannot_reproduce_errors(
        monkeypatch, op, stream_of_row=lambda row: row, domain=DOMAIN_ENCRYPT_ERROR
    )
    assert p.num_q == (2 if preset == "2limb" else 3)
