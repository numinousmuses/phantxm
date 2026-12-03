"""Compact zero-copy binary serialization for Phantxm ciphertexts & Galois keys."""

from __future__ import annotations

import struct
from typing import List, Tuple

import numpy as np

from .bgv import BGVContext, Ciphertext, GaloisKey, GaloisKeySet, _expand_uniform_ntt
from .params import BGVParams, DEFAULT_PARAMS

# Wire format:
#   Seeded CT batch (client -> server): [u32 B][seeds (B, 32) u8][c0 (B, 3, N) u32]
#   Full CT batch   (server -> client): [u32 B][c0 (B, 3, N) u32][c1 (B, 3, N) u32]


def serialize_seeded_arrays(seeds: np.ndarray, c0: np.ndarray) -> bytes:
    """Zero-copy compact packing: seeds (B, 32) u8 + c0 (B, 3, N) u32."""
    B = int(seeds.shape[0])
    s_c = np.ascontiguousarray(seeds, dtype=np.uint8)
    c0_c = np.ascontiguousarray(c0, dtype=np.uint32)
    return struct.pack("<I", B) + s_c.tobytes() + c0_c.tobytes()


def deserialize_seeded_arrays(
    buf: bytes, ctx: BGVContext
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-copy unpack + parallel Rust SHAKE-256 seed expansion -> (c0, c1) (B, 3, N) u32."""
    p = ctx.params
    (B,) = struct.unpack_from("<I", buf, 0)
    seeds_bytes = B * 32
    seeds = np.frombuffer(buf, dtype=np.uint8, count=seeds_bytes, offset=4).reshape(B, 32)
    c0 = np.frombuffer(
        buf, dtype=np.uint32, count=B * p.num_q * p.N, offset=4 + seeds_bytes
    ).reshape(B, p.num_q, p.N)
    c1 = ctx.expand_seeds_fast(seeds, p.q_primes)
    return c0, c1


def serialize_full_arrays(c0: np.ndarray, c1: np.ndarray) -> bytes:
    """Zero-copy pack of (B, 3, N) u32 c0 and c1."""
    B = int(c0.shape[0])
    c0_c = np.ascontiguousarray(c0, dtype=np.uint32)
    c1_c = np.ascontiguousarray(c1, dtype=np.uint32)
    return struct.pack("<I", B) + c0_c.tobytes() + c1_c.tobytes()


def deserialize_full_arrays(
    buf: bytes, params: BGVParams = DEFAULT_PARAMS
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-copy unpack of (B, 3, N) u32 c0 and c1."""
    (B,) = struct.unpack_from("<I", buf, 0)
    n_elems = B * params.num_q * params.N
    n_bytes = n_elems * 4
    c0 = np.frombuffer(buf, dtype=np.uint32, count=n_elems, offset=4).reshape(
        B, params.num_q, params.N
    )
    c1 = np.frombuffer(buf, dtype=np.uint32, count=n_elems, offset=4 + n_bytes).reshape(
        B, params.num_q, params.N
    )
    return c0, c1


def serialize_seeded_cts(cts: List[Ciphertext]) -> bytes:
    """Pack list of seeded ciphertexts into compact binary payload."""
    parts = [struct.pack("<I", len(cts))]
    for ct in cts:
        assert ct.seed is not None and len(ct.seed) == 32
        parts.append(ct.seed)
        parts.append(ct.c0.astype(np.uint32).tobytes())
    return b"".join(parts)


def deserialize_seeded_cts(buf: bytes, params: BGVParams = DEFAULT_PARAMS) -> List[Ciphertext]:
    """Unpack seeded ciphertexts and expand `c1` from 32-byte seeds."""
    (count,) = struct.unpack_from("<I", buf, 0)
    offset = 4
    c0_bytes = params.num_q * params.N * 4
    out: List[Ciphertext] = []
    for _ in range(count):
        seed = buf[offset : offset + 32]
        offset += 32
        c0 = np.frombuffer(buf, dtype=np.uint32, count=params.num_q * params.N, offset=offset)
        c0 = c0.reshape(params.num_q, params.N).astype(np.uint64)
        offset += c0_bytes
        c1 = _expand_uniform_ntt(seed, params.q_primes, params.N)
        out.append(Ciphertext(c0=c0, c1=c1, seed=seed))
    return out


def serialize_full_cts(cts: List[Ciphertext]) -> bytes:
    """Pack list of full server->client ciphertexts into compact binary payload."""
    parts = [struct.pack("<I", len(cts))]
    for ct in cts:
        parts.append(ct.c0.astype(np.uint32).tobytes())
        parts.append(ct.c1.astype(np.uint32).tobytes())
    return b"".join(parts)


def deserialize_full_cts(buf: bytes, params: BGVParams = DEFAULT_PARAMS) -> List[Ciphertext]:
    """Unpack full server->client ciphertexts."""
    (count,) = struct.unpack_from("<I", buf, 0)
    offset = 4
    poly_count = params.num_q * params.N
    poly_bytes = poly_count * 4
    out: List[Ciphertext] = []
    for _ in range(count):
        c0 = np.frombuffer(buf, dtype=np.uint32, count=poly_count, offset=offset).reshape(
            params.num_q, params.N
        ).astype(np.uint64)
        offset += poly_bytes
        c1 = np.frombuffer(buf, dtype=np.uint32, count=poly_count, offset=offset).reshape(
            params.num_q, params.N
        ).astype(np.uint64)
        offset += poly_bytes
        out.append(Ciphertext(c0=c0, c1=c1))
    return out


def serialize_galois_keys(gks: GaloisKeySet) -> bytes:
    """Serialize seeded GaloisKeySet (~12 MB for all 95 BSGS+swap keys)."""
    items = sorted(gks.keys.items())
    parts = [struct.pack("<I", len(items))]
    for step, gk in items:
        parts.append(struct.pack("<iII", step, gk.galois_elt, len(gk.a_seeds)))
        for sd in gk.a_seeds:
            parts.append(sd)
        parts.append(gk.b_ntt.astype(np.uint32).tobytes())
    return b"".join(parts)


def deserialize_galois_keys(buf: bytes, params: BGVParams = DEFAULT_PARAMS) -> GaloisKeySet:
    """Deserialize seeded GaloisKeySet (a_ntt expanded lazily or via expand_all)."""
    (count,) = struct.unpack_from("<I", buf, 0)
    offset = 4
    b_count = params.num_q * params.num_qp * params.N
    b_bytes = b_count * 4
    keys = {}
    for _ in range(count):
        step, g_elt, n_seeds = struct.unpack_from("<iII", buf, offset)
        offset += 12
        seeds: List[bytes] = []
        for _ in range(n_seeds):
            seeds.append(buf[offset : offset + 32])
            offset += 32
        b_ntt = np.frombuffer(buf, dtype=np.uint32, count=b_count, offset=offset).reshape(
            params.num_q, params.num_qp, params.N
        ).astype(np.uint64)
        offset += b_bytes
        keys[step] = GaloisKey(step=step, galois_elt=g_elt, b_ntt=b_ntt, a_seeds=tuple(seeds))
    return GaloisKeySet(keys=keys)


MODSWITCH_1LIMB_FLAG = 0x80000000


def is_modswitched_1limb_buf(buf: bytes) -> bool:
    if len(buf) < 4:
        return False
    (hdr,) = struct.unpack_from("<I", buf, 0)
    return bool(hdr & MODSWITCH_1LIMB_FLAG)


def pack_u30_array(arr: np.ndarray) -> bytes:
    """Bit-pack uint32 values < 2^30 at 4 values per 15 bytes (30,720 bytes per 2x4096 CT!)."""
    flat = np.ascontiguousarray(arr, dtype=np.uint64).reshape(-1, 4)
    w0, w1, w2, w3 = flat[:, 0], flat[:, 1], flat[:, 2], flat[:, 3]
    lo64 = w0 | (w1 << np.uint64(30)) | ((w2 & np.uint64(0xF)) << np.uint64(60))
    hi64 = (w2 >> np.uint64(4)) | (w3 << np.uint64(26))
    pair = np.stack([lo64, hi64], axis=1).astype("<u8")
    return np.ascontiguousarray(pair.view(np.uint8).reshape(-1, 16)[:, :15]).tobytes()


def unpack_u30_array(buf: bytes, count: int, offset: int = 0) -> np.ndarray:
    """Unpack `count` (multiple of 4) 30-bit unsigned integers from 15-byte groups."""
    groups = count // 4
    raw15 = np.frombuffer(buf, dtype=np.uint8, count=groups * 15, offset=offset).reshape(groups, 15)
    padded16 = np.zeros((groups, 16), dtype=np.uint8)
    padded16[:, :15] = raw15
    pair = padded16.view("<u8").reshape(groups, 2)
    lo64, hi64 = pair[:, 0], pair[:, 1]
    mask = np.uint64(0x3FFFFFFF)
    out = np.empty((groups, 4), dtype=np.uint32)
    out[:, 0] = (lo64 & mask).astype(np.uint32)
    out[:, 1] = ((lo64 >> np.uint64(30)) & mask).astype(np.uint32)
    out[:, 2] = (((lo64 >> np.uint64(60)) | (hi64 << np.uint64(4))) & mask).astype(np.uint32)
    out[:, 3] = ((hi64 >> np.uint64(26)) & mask).astype(np.uint32)
    return out.reshape(count)


def serialize_modswitched_1limb(ctx: BGVContext, y0: np.ndarray, y1: np.ndarray) -> bytes:
    """Modulus-switch 2-limb (q0, q1) -> 1-limb (q0) & 30-bit pack (64 KB -> 30 KB per CT!)."""
    p = ctx.params
    assert p.num_q == 2, "1-limb BGV downlink modswitch requires 2-limb preset"
    if ctx._fast is not None:
        return ctx._fast.modswitch_pack_1limb(
            np.ascontiguousarray(y0, dtype=np.uint32),
            np.ascontiguousarray(y1, dtype=np.uint32),
        )
    q0, q1, t = int(p.q_primes[0]), int(p.q_primes[1]), int(p.t)
    t_inv_q1 = pow(t % q1, -1, q1)
    q1_inv_q0 = pow(q1 % q0, -1, q0)
    plan0, plan1 = ctx.ntt_qp[0], ctx.ntt_qp[1]

    B = int(y0.shape[0])
    out = np.empty((2, B, p.N), dtype=np.uint32)
    for comp_idx, comp_arr in enumerate((y0, y1)):
        for b in range(B):
            c0_coeff = plan0.inverse(comp_arr[b, 0].astype(np.uint64)).astype(np.int64)
            c1_coeff = plan1.inverse(comp_arr[b, 1].astype(np.uint64)).astype(np.int64)
            raw_d = ((-c1_coeff % q1) * t_inv_q1) % q1
            delta = np.where(raw_d > (q1 >> 1), raw_d - q1, raw_d)
            switched = (((c0_coeff + (t % q0) * delta) % q0) * q1_inv_q0) % q0
            out[comp_idx, b] = plan0.forward(switched.astype(np.uint64)).astype(np.uint32)

    return struct.pack("<I", B | MODSWITCH_1LIMB_FLAG) + pack_u30_array(out)


def deserialize_and_decrypt_modswitched_1limb(ctx: BGVContext, sk, buf: bytes) -> np.ndarray:
    """Unpack 30-bit 1-limb modswitched downlink CTs and decrypt directly mod q0 -> (B, N) int64 slots."""
    p = ctx.params
    if ctx._fast is not None:
        return ctx._fast.unpack_decrypt_1limb(sk.s_ntt_qp, buf)
    (hdr,) = struct.unpack_from("<I", buf, 0)
    B = int(hdr & ~MODSWITCH_1LIMB_FLAG)
    unpacked = unpack_u30_array(buf, 2 * B * p.N, offset=4).reshape(2, B, p.N)
    c0_1l, c1_1l = unpacked[0].astype(np.uint64), unpacked[1].astype(np.uint64)

    q0, q1, t = int(p.q_primes[0]), int(p.q_primes[1]), int(p.t)
    q1_mod_t = q1 % t
    s0 = sk.s_ntt_qp[0].astype(np.uint64)
    plan0 = ctx.ntt_qp[0]
    out_slots = np.empty((B, p.N), dtype=np.int64)
    for b in range(B):
        v_ntt = (c0_1l[b] + c1_1l[b] * s0) % q0
        v_coeff = plan0.inverse(v_ntt).astype(np.int64)
        v_cent = np.where(v_coeff > (q0 >> 1), v_coeff - q0, v_coeff)
        rem_t = (v_cent * q1_mod_t) % t
        dec = ctx.encoder.decode(rem_t.astype(np.uint64)).astype(np.int64)
        out_slots[b] = np.where(dec > (t >> 1), dec - t, dec)
    return out_slots
