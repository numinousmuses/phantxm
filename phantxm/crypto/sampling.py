"""ChaCha20 sampling of secret keys, RLWE errors and public seeds.

Every secret value in phantxm comes from a ChaCha20 keystream keyed by 32 bytes
drawn from the operating system (`os.urandom`). This module is the NumPy
reference. `rust_crypto/src/lib.rs` and the three CUDA kernel files implement
the same streams bit for bit, and `tests/test_secure_sampling.py` checks them
against each other.

Block function
--------------
The 20-round ChaCha20 block of RFC 8439 over this 16-word state::

    words 0..3    "expand 32-byte k"
    words 4..11   key, eight little-endian u32
    word  12      block counter
    word  13      0
    word  14      index   (which ciphertext, or which Galois digit)
    word  15      domain  (which kind of value, one of the DOMAIN_* tags)

Streams
-------
``sample_ternary(key)``
    Secret key coefficients. Read the DOMAIN_SECRET_KEY stream (index 0) one
    word at a time, block 0 first. Skip a word equal to 0xFFFFFFFF, otherwise
    emit ``word % 3 - 1``. Dropping that one value leaves 2^32 - 1 values, a
    multiple of 3, so the three outputs are exactly equally likely.

``sample_cbd(key, index, domain)``
    One error polynomial, centered binomial with eta = 20 (variance 10,
    sigma = 3.162, range [-20, 20]). Block ``c`` in 0..511 yields the eight
    coefficients ``c + 512 * j`` for j in 0..7, each as
    ``popcount(word[2j] & 0xFFFFF) - popcount(word[2j + 1] & 0xFFFFF)``.
    The stride of 512 is what lets one GPU thread produce its eight
    coefficients from a single block.

``derive_public_seeds(seed_key, count)``
    The 32-byte seed a ciphertext sends in place of ``c1``. Seed ``i`` is the
    first eight words of block 0 of the DOMAIN_PUBLIC_SEED stream at index ``i``.

Keys
----
A caller draws a fresh 32-byte noise key from the OS for every encryption call
and a separate 32-byte key (or raw OS bytes) for the public seeds. The server
sees the public seeds. It never sees a noise key, and no value it sees is
derived from one.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

KEY_BYTES = 32
POLY_N = 4096
CBD_ETA = 20

DOMAIN_SECRET_KEY = 0x50485801
DOMAIN_ENCRYPT_ERROR = 0x50485802
DOMAIN_GALOIS_ERROR = 0x50485803
DOMAIN_PUBLIC_SEED = 0x50485804

_CBD_MASK = np.uint32((1 << CBD_ETA) - 1)
_SIGMA = (0x61707865, 0x3320646E, 0x79622D32, 0x6B206574)


def os_random_bytes(n: int, rng: Optional[np.random.Generator] = None) -> bytes:
    """Return ``n`` bytes from the OS CSPRNG.

    ``rng`` exists so tests and benchmarks can be reproduced. When it is given
    the bytes come from that generator instead, and the result is only as
    unpredictable as the generator. NumPy generators are not cryptographic, so
    never pass ``rng`` for a key that protects real data.
    """
    if rng is None:
        return os.urandom(n)
    return rng.bytes(n)


def fresh_key(rng: Optional[np.random.Generator] = None) -> bytes:
    """Draw one 256-bit ChaCha20 key from the OS (see `os_random_bytes` for ``rng``)."""
    return os_random_bytes(KEY_BYTES, rng)


def _check_key(key: bytes) -> np.ndarray:
    if len(key) != KEY_BYTES:
        raise ValueError(f"ChaCha20 key must be {KEY_BYTES} bytes, got {len(key)}")
    return np.frombuffer(bytes(key), dtype="<u4")


def _rotl(x: np.ndarray, n: int) -> np.ndarray:
    return (x << np.uint32(n)) | (x >> np.uint32(32 - n))


def chacha20_blocks(key: bytes, counters: np.ndarray, index=0, domain: int = 0) -> np.ndarray:
    """ChaCha20 blocks for the given block counters -> (len(counters), 16) uint32.

    ``index`` is a scalar or an array broadcastable against ``counters``.
    """
    kw = _check_key(key)
    ctr = np.ascontiguousarray(counters, dtype=np.uint32).reshape(-1)
    idx = np.broadcast_to(np.asarray(index, dtype=np.uint32).reshape(-1), ctr.shape)
    s = np.zeros((16, ctr.shape[0]), dtype=np.uint32)
    for i, c in enumerate(_SIGMA):
        s[i] = np.uint32(c)
    for i in range(8):
        s[4 + i] = kw[i]
    s[12] = ctr
    s[14] = idx
    s[15] = np.uint32(domain)
    init = s.copy()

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
    return np.ascontiguousarray(s.T)


def sample_ternary(key: bytes, n: int = POLY_N) -> np.ndarray:
    """Uniform ternary secret in {-1, 0, 1}^n from a 32-byte key -> (n,) int64."""
    out = np.empty(n, dtype=np.int64)
    filled = 0
    next_block = 0
    while filled < n:
        n_blocks = (n - filled + 15) // 16
        words = chacha20_blocks(
            key, np.arange(next_block, next_block + n_blocks), 0, DOMAIN_SECRET_KEY
        ).reshape(-1)
        next_block += n_blocks
        words = words[words != np.uint32(0xFFFFFFFF)]
        take = min(n - filled, words.shape[0])
        out[filled : filled + take] = (words[:take] % np.uint32(3)).astype(np.int64) - 1
        filled += take
    return out


def _popcount20(x: np.ndarray) -> np.ndarray:
    x = x & _CBD_MASK
    x = x - ((x >> np.uint32(1)) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> np.uint32(2)) & np.uint32(0x33333333))
    x = (x + (x >> np.uint32(4))) & np.uint32(0x0F0F0F0F)
    return ((x * np.uint32(0x01010101)) >> np.uint32(24)).astype(np.int64)


def sample_cbd_batch(key: bytes, indices, domain: int) -> np.ndarray:
    """Centered binomial error polynomials, one per stream index -> (len(indices), 4096) int64."""
    idx = np.asarray(indices, dtype=np.uint32).reshape(-1)
    n_blocks = POLY_N // 8
    ctr = np.tile(np.arange(n_blocks, dtype=np.uint32), idx.shape[0])
    with np.errstate(over="ignore"):
        words = chacha20_blocks(key, ctr, np.repeat(idx, n_blocks), domain)
        words = words.reshape(idx.shape[0], n_blocks, 8, 2)
        e = _popcount20(words[..., 0]) - _popcount20(words[..., 1])  # (B, block c, pair j)
    # Coefficient c + 512 * j comes from block c, pair j.
    return np.ascontiguousarray(e.transpose(0, 2, 1).reshape(idx.shape[0], POLY_N))


def sample_cbd(key: bytes, index: int, domain: int) -> np.ndarray:
    """One centered binomial error polynomial -> (4096,) int64."""
    return sample_cbd_batch(key, [index], domain)[0]


def derive_public_seeds(seed_key: bytes, count: int, start: int = 0) -> np.ndarray:
    """Per-ciphertext 32-byte public seeds from a seed key -> (count, 32) uint8."""
    idx = np.arange(start, start + count, dtype=np.uint32)
    words = chacha20_blocks(seed_key, np.zeros(count, dtype=np.uint32), idx, DOMAIN_PUBLIC_SEED)
    return np.ascontiguousarray(words[:, :8].astype("<u4")).view(np.uint8).reshape(count, 32)
