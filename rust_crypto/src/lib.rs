use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadwriteArray1, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rand::RngCore;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

const N: usize = 4096;
const HALF_N: usize = 2048;
const T: u32 = 67084289;
const PSI_T: u32 = 14362246;
const Q_PRIMES: [u32; 3] = [67043329, 66994177, 66969601];
const P_PRIME: u32 = 268369921;
const ALL_PSIS: [u32; 4] = [54277638, 41178354, 46422139, 262383721];
const MODSWITCH_1LIMB_FLAG: u32 = 0x8000_0000;
const PACKED_1LIMB_POLY_BYTES: usize = (N / 4) * 15; // 15,360 bytes per 4096-coeff 30-bit poly

#[inline(always)]
fn shoup(tw: u32, p: u32) -> u32 {
    (((tw as u64) << 32) / (p as u64)) as u32
}

#[inline(always)]
fn mul_mod_shoup(a: u32, tw: u32, tw_shoup: u32, p: u32) -> u32 {
    let q = ((a as u64 * tw_shoup as u64) >> 32) as u32;
    let mut r = a.wrapping_mul(tw).wrapping_sub(q.wrapping_mul(p));
    if r >= p {
        r -= p;
    }
    r
}

#[inline]
fn mod_pow(mut base: u64, mut exp: u64, modulus: u64) -> u64 {
    let mut res = 1u64;
    base %= modulus;
    while exp > 0 {
        if exp & 1 == 1 {
            res = ((res as u128 * base as u128) % modulus as u128) as u64;
        }
        base = ((base as u128 * base as u128) % modulus as u128) as u64;
        exp >>= 1;
    }
    res
}

#[inline]
fn mod_inv(a: u32, p: u32) -> u32 {
    mod_pow(a as u64, (p - 2) as u64, p as u64) as u32
}

fn bit_reverse(n: usize) -> Vec<usize> {
    let bits = n.trailing_zeros();
    (0..n)
        .map(|i| {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..bits {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            r
        })
        .collect()
}

// Exact RFC-8439 ChaCha20 block (matches Python & CUDA bit-for-bit)
#[inline(always)]
fn qr(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(7);
}

#[inline(always)]
fn chacha20_block(key: &[u32; 8], counter: u32) -> [u32; 16] {
    let init: [u32; 16] = [
        0x61707865, 0x3320646e, 0x79622d32, 0x6b206574,
        key[0], key[1], key[2], key[3],
        key[4], key[5], key[6], key[7],
        counter, 0, 0, 0,
    ];
    let mut s = init;
    for _ in 0..10 {
        qr(&mut s, 0, 4, 8, 12);
        qr(&mut s, 1, 5, 9, 13);
        qr(&mut s, 2, 6, 10, 14);
        qr(&mut s, 3, 7, 11, 15);
        qr(&mut s, 0, 5, 10, 15);
        qr(&mut s, 1, 6, 11, 12);
        qr(&mut s, 2, 7, 8, 13);
        qr(&mut s, 3, 4, 9, 14);
    }
    for i in 0..16 {
        s[i] = s[i].wrapping_add(init[i]);
    }
    s
}

#[inline(always)]
fn barrett_mod_u64(x: u64, p: u32, mu: u64) -> u32 {
    let q = ((x as u128 * mu as u128) >> 64) as u64;
    let mut r = x.wrapping_sub(q.wrapping_mul(p as u64));
    let p64 = p as u64;
    if r >= p64 {
        r -= p64;
    }
    if r >= p64 {
        r -= p64;
    }
    r as u32
}

#[inline(always)]
fn mu_for(p: u32) -> u64 {
    ((1u128 << 64) / (p as u128)) as u64
}

#[inline(always)]
fn seed_to_key(seed: &[u8]) -> [u32; 8] {
    let mut key = [0u32; 8];
    for i in 0..8 {
        key[i] = u32::from_le_bytes(seed[i * 4..i * 4 + 4].try_into().unwrap());
    }
    key
}

#[inline]
fn expand_single_limb_chacha20(key: &[u32; 8], limb_idx: usize, p: u32, out: &mut [u32; N]) {
    let mu = mu_for(p);
    let mut ctr = (limb_idx * (N / 8)) as u32;
    let mut i = 0usize;
    while i < N {
        let blk = chacha20_block(key, ctr);
        ctr += 1;
        for w in 0..8 {
            let v64 = (blk[2 * w] as u64) | ((blk[2 * w + 1] as u64) << 32);
            out[i + w] = barrett_mod_u64(v64, p, mu);
        }
        i += 8;
    }
}

#[inline]
fn expand_uniform_chacha20(seed: &[u8], primes: &[u32]) -> Vec<u32> {
    let key = seed_to_key(seed);
    let num_limbs = primes.len();
    let mut out = vec![0u32; num_limbs * N];
    let mut ctr = 0u32;
    for (l, &p) in primes.iter().enumerate() {
        let mu = mu_for(p);
        let base = l * N;
        let mut i = 0usize;
        while i < N {
            let blk = chacha20_block(&key, ctr);
            ctr += 1;
            for w in 0..8 {
                let v64 = (blk[2 * w] as u64) | ((blk[2 * w + 1] as u64) << 32);
                out[base + i + w] = barrett_mod_u64(v64, p, mu);
            }
            i += 8;
        }
    }
    out
}

#[inline(always)]
fn pack_u30_4(w0: u32, w1: u32, w2: u32, w3: u32, dst: &mut [u8]) {
    let lo64 = (w0 as u64) | ((w1 as u64) << 30) | (((w2 as u64) & 0xF) << 60);
    let hi64 = ((w2 as u64) >> 4) | ((w3 as u64) << 26);
    dst[0..8].copy_from_slice(&lo64.to_le_bytes());
    dst[8..15].copy_from_slice(&hi64.to_le_bytes()[0..7]);
}

#[inline(always)]
fn unpack_u30_4(src: &[u8]) -> [u32; 4] {
    let lo64 = u64::from_le_bytes(src[0..8].try_into().unwrap());
    let mut hi_bytes = [0u8; 8];
    hi_bytes[0..7].copy_from_slice(&src[8..15]);
    let hi64 = u64::from_le_bytes(hi_bytes);
    let mask = 0x3FFF_FFFFu64;
    [
        (lo64 & mask) as u32,
        ((lo64 >> 30) & mask) as u32,
        (((lo64 >> 60) | (hi64 << 4)) & mask) as u32,
        ((hi64 >> 26) & mask) as u32,
    ]
}

struct NttTables {
    p: u32,
    n_inv: u32,
    n_inv_shoup: u32,
    psi_br: Vec<u32>,
    psi_br_shoup: Vec<u32>,
    psi_inv_br: Vec<u32>,
    psi_inv_br_shoup: Vec<u32>,
}

impl NttTables {
    fn new(p: u32, psi: u32) -> Self {
        let rev = bit_reverse(N);
        let psi_inv = mod_inv(psi, p);
        let n_inv = mod_inv(N as u32, p);
        let mut psi_pows = vec![0u32; N];
        let mut psi_inv_pows = vec![0u32; N];
        let mut c = 1u64;
        let mut ci = 1u64;
        let p64 = p as u64;
        for i in 0..N {
            psi_pows[i] = c as u32;
            psi_inv_pows[i] = ci as u32;
            c = (c * psi as u64) % p64;
            ci = (ci * psi_inv as u64) % p64;
        }
        let psi_br: Vec<u32> = rev.iter().map(|&r| psi_pows[r]).collect();
        let psi_inv_br: Vec<u32> = rev.iter().map(|&r| psi_inv_pows[r]).collect();
        let psi_br_shoup = psi_br.iter().map(|&tw| shoup(tw, p)).collect();
        let psi_inv_br_shoup = psi_inv_br.iter().map(|&tw| shoup(tw, p)).collect();
        Self {
            p,
            n_inv,
            n_inv_shoup: shoup(n_inv, p),
            psi_br,
            psi_br_shoup,
            psi_inv_br,
            psi_inv_br_shoup,
        }
    }

    #[inline]
    fn forward_inplace(&self, a: &mut [u32]) {
        let p = self.p;
        let mut t = N >> 1;
        let mut m = 1usize;
        while m < N {
            for i in 0..m {
                let tw = self.psi_br[m + i];
                let tws = self.psi_br_shoup[m + i];
                let base = 2 * i * t;
                let (left, right) = a[base..base + 2 * t].split_at_mut(t);
                for j in 0..t {
                    let u = left[j];
                    let w = mul_mod_shoup(right[j], tw, tws, p);
                    let s = u + w;
                    left[j] = if s >= p { s - p } else { s };
                    right[j] = if u >= w { u - w } else { u + p - w };
                }
            }
            m <<= 1;
            t >>= 1;
        }
    }

    #[inline]
    fn inverse_inplace(&self, a: &mut [u32]) {
        let p = self.p;
        let mut t = 1usize;
        let mut m = N >> 1;
        while m >= 1 {
            for i in 0..m {
                let tw = self.psi_inv_br[m + i];
                let tws = self.psi_inv_br_shoup[m + i];
                let base = 2 * i * t;
                let (left, right) = a[base..base + 2 * t].split_at_mut(t);
                for j in 0..t {
                    let u = left[j];
                    let w = right[j];
                    let s = u + w;
                    left[j] = if s >= p { s - p } else { s };
                    let d = if u >= w { u - w } else { u + p - w };
                    right[j] = mul_mod_shoup(d, tw, tws, p);
                }
            }
            t <<= 1;
            m >>= 1;
        }
        let n_inv = self.n_inv;
        let n_inv_s = self.n_inv_shoup;
        for x in a.iter_mut() {
            *x = mul_mod_shoup(*x, n_inv, n_inv_s, p);
        }
    }
}

struct SlotMaps {
    t_prime: u32,
    num_q: usize,
    num_qp: usize,
    q_primes: Vec<u32>,
    all_primes: Vec<u32>,
    slot_to_ntt: Vec<usize>,
    ntt_to_slot: Vec<usize>,
    ntt_t: NttTables,
    ntt_qp: Vec<NttTables>,
    q_hat_inv_mod_q: Vec<u32>,
    q_hat_inv_shoup: Vec<u32>,
    q_hat_mod_t: Vec<u64>,
    q_mod_t: u64,
    q_prod_u64: u64,
    p_mod_q: Vec<u32>,
    t_mod_qp: Vec<u32>,
    t_mod_qp_shoup: Vec<u32>,
    // Precomputed 1-limb modulus switching constants (for 2-limb preset)
    t_inv_q1: u32,
    t_inv_q1_shoup: u32,
    q1_inv_q0: u32,
    q1_inv_q0_shoup: u32,
    q1_mod_t: u64,
}

impl SlotMaps {
    fn new(preset: &str) -> Self {
        let (t_prime, psi_t, q_primes, q_psis, p_prime, psi_p): (u32, u32, Vec<u32>, Vec<u32>, u32, u32) =
            if preset == "2limb" {
                (
                    417793,
                    153728,
                    vec![1073692673, 1073668097],
                    vec![510015274, 1047115509],
                    2147377153,
                    1202012506,
                )
            } else {
                (
                    T,
                    PSI_T,
                    Q_PRIMES.to_vec(),
                    ALL_PSIS[..3].to_vec(),
                    P_PRIME,
                    ALL_PSIS[3],
                )
            };
        let num_q = q_primes.len();
        let num_qp = num_q + 1;
        let mut all_primes = q_primes.clone();
        all_primes.push(p_prime);
        let mut all_psis = q_psis.clone();
        all_psis.push(psi_p);

        let rev = bit_reverse(N);
        let mod2n = 2 * N;
        let mut exp_to_ntt = vec![0usize; mod2n];
        for j in 0..N {
            let e = (2 * rev[j] + 1) % mod2n;
            exp_to_ntt[e] = j;
        }
        let mut slot_to_ntt = vec![0usize; N];
        let mut ntt_to_slot = vec![0usize; N];
        let mut p5 = 1usize;
        for k in 0..HALF_N {
            let j0 = exp_to_ntt[p5];
            let j1 = exp_to_ntt[(mod2n - p5) % mod2n];
            slot_to_ntt[k] = j0;
            slot_to_ntt[HALF_N + k] = j1;
            ntt_to_slot[j0] = k;
            ntt_to_slot[j1] = HALF_N + k;
            p5 = (p5 * 5) % mod2n;
        }

        let ntt_t = NttTables::new(t_prime, psi_t);
        let ntt_qp = (0..num_qp)
            .map(|l| NttTables::new(all_primes[l], all_psis[l]))
            .collect();

        let mut q_big: u128 = 1;
        for &ql in &q_primes {
            q_big *= ql as u128;
        }
        let q_prod_u64 = if num_q == 2 { q_big as u64 } else { 0u64 };

        let mut q_hat_inv_mod_q = vec![0u32; num_q];
        let mut q_hat_inv_shoup = vec![0u32; num_q];
        let mut q_hat_mod_t = vec![0u64; num_q];
        let mut p_mod_q = vec![0u32; num_q];
        for l in 0..num_q {
            let ql = q_primes[l];
            let q_hat = q_big / (ql as u128);
            let inv = mod_inv((q_hat % ql as u128) as u32, ql);
            q_hat_inv_mod_q[l] = inv;
            q_hat_inv_shoup[l] = shoup(inv, ql);
            q_hat_mod_t[l] = (q_hat % t_prime as u128) as u64;
            p_mod_q[l] = p_prime % ql;
        }
        let q_mod_t = (q_big % t_prime as u128) as u64;
        let mut t_mod_qp = vec![0u32; num_qp];
        let mut t_mod_qp_shoup = vec![0u32; num_qp];
        for l in 0..num_qp {
            t_mod_qp[l] = t_prime % all_primes[l];
            t_mod_qp_shoup[l] = shoup(t_mod_qp[l], all_primes[l]);
        }

        let (t_inv_q1, t_inv_q1_shoup, q1_inv_q0, q1_inv_q0_shoup, q1_mod_t) = if num_q == 2 {
            let q0 = q_primes[0];
            let q1 = q_primes[1];
            let ti = mod_inv(t_prime % q1, q1);
            let qi = mod_inv(q1 % q0, q0);
            (ti, shoup(ti, q1), qi, shoup(qi, q0), (q1 % t_prime) as u64)
        } else {
            (0, 0, 0, 0, 0)
        };

        Self {
            t_prime,
            num_q,
            num_qp,
            q_primes,
            all_primes,
            slot_to_ntt,
            ntt_to_slot,
            ntt_t,
            ntt_qp,
            q_hat_inv_mod_q,
            q_hat_inv_shoup,
            q_hat_mod_t,
            q_mod_t,
            q_prod_u64,
            p_mod_q,
            t_mod_qp,
            t_mod_qp_shoup,
            t_inv_q1,
            t_inv_q1_shoup,
            q1_inv_q0,
            q1_inv_q0_shoup,
            q1_mod_t,
        }
    }

    /// Encrypt one slot row into (c0_limbs, optional c1_limbs) using 1 forward NTT per limb (m + t*e).
    #[inline]
    fn encrypt_one_ct_c0_bytes(
        &self,
        s_slice: &[u64],
        slot_getter: impl Fn(usize) -> i64,
        seed: &[u8],
        noise_key: &[u8; KEY_BYTES],
        b_idx: usize,
        c0_bytes_out: &mut [u8],
    ) {
        let t_prime = self.t_prime;
        let mut poly_t = [0u32; N];
        for j in 0..N {
            poly_t[j] = signed_mod_u32(slot_getter(self.ntt_to_slot[j]), t_prime);
        }
        self.ntt_t.inverse_inplace(&mut poly_t);

        let half_t = (t_prime >> 1) as i64;
        let t_i64 = t_prime as i64;
        let mut e = [0i32; N];
        sample_cbd_poly(noise_key, b_idx as u32, DOMAIN_ENCRYPT_ERROR, &mut e);

        let mut m_plus_te = [0i64; N];
        for i in 0..N {
            let v = poly_t[i] as i64;
            let mc = if v > half_t { v - t_i64 } else { v };
            m_plus_te[i] = mc + t_i64 * e[i] as i64;
        }

        let key = seed_to_key(seed);
        let mut c1_l = [0u32; N];
        let mut me_ntt = [0u32; N];

        for l in 0..self.num_q {
            let ql = self.q_primes[l];
            let mu_l = mu_for(ql);
            let s_l = &s_slice[l * N..(l + 1) * N];

            expand_single_limb_chacha20(&key, l, ql, &mut c1_l);
            for i in 0..N {
                me_ntt[i] = signed_mod_u32(m_plus_te[i], ql);
            }
            self.ntt_qp[l].forward_inplace(&mut me_ntt);

            let limb_dst = &mut c0_bytes_out[l * N * 4..(l + 1) * N * 4];
            for i in 0..N {
                let as_prod = barrett_mod_u64(c1_l[i] as u64 * s_l[i], ql, mu_l);
                let neg_as = if as_prod == 0 { 0 } else { ql - as_prod };
                let s_val = neg_as + me_ntt[i];
                let val = if s_val >= ql { s_val - ql } else { s_val };
                limb_dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
    }

    #[inline]
    fn decrypt_1limb_one(&self, s0: &[u64], c0_bytes: &[u8], c1_bytes: &[u8], slots_out: &mut [i64]) {
        let q0 = self.q_primes[0];
        let mu0 = mu_for(q0);
        let half_q0 = q0 >> 1;
        let q0_i64 = q0 as i64;
        let t_prime = self.t_prime;
        let t_i64 = t_prime as i64;
        let q1_mod_t = self.q1_mod_t as i64;

        let mut v_ntt = [0u32; N];
        for g in 0..(N / 4) {
            let c0_4 = unpack_u30_4(&c0_bytes[g * 15..(g + 1) * 15]);
            let c1_4 = unpack_u30_4(&c1_bytes[g * 15..(g + 1) * 15]);
            let base = g * 4;
            for u in 0..4 {
                let i = base + u;
                v_ntt[i] = barrett_mod_u64(c0_4[u] as u64 + c1_4[u] as u64 * s0[i], q0, mu0);
            }
        }

        self.ntt_qp[0].inverse_inplace(&mut v_ntt);
        for i in 0..N {
            let v = v_ntt[i];
            let v_cent = if v > half_q0 { v as i64 - q0_i64 } else { v as i64 };
            v_ntt[i] = signed_mod_u32(v_cent * q1_mod_t, t_prime);
        }
        self.ntt_t.forward_inplace(&mut v_ntt);

        let half_t = (t_prime >> 1) as i64;
        for k in 0..N {
            let v = v_ntt[self.slot_to_ntt[k]] as i64;
            slots_out[k] = if v > half_t { v - t_i64 } else { v };
        }
    }
}

#[inline(always)]
fn signed_mod_u32(val: i64, p: u32) -> u32 {
    let pi = p as i64;
    let r = val % pi;
    if r < 0 {
        (r + pi) as u32
    } else {
        r as u32
    }
}

// ---------------------------------------------------------------------------
// Secret sampling. Every stream below is ChaCha20 (20 rounds) keyed by 32 bytes
// the Python caller reads from the OS. The layout is specified in
// phantxm/crypto/sampling.py, which is the reference these functions must match
// bit for bit: state word 12 is the block counter, word 13 is zero, word 14 is
// the stream index and word 15 is the domain tag. `ChaCha20Rng` uses exactly
// that layout with `set_stream((domain << 32) | index)`.
// ---------------------------------------------------------------------------
const KEY_BYTES: usize = 32;
const DOMAIN_SECRET_KEY: u32 = 0x5048_5801;
const DOMAIN_ENCRYPT_ERROR: u32 = 0x5048_5802;
const DOMAIN_GALOIS_ERROR: u32 = 0x5048_5803;
const DOMAIN_PUBLIC_SEED: u32 = 0x5048_5804;
const CBD_MASK: u32 = (1 << 20) - 1;

fn key_from_bytes(bytes: &[u8], what: &str) -> PyResult<[u8; KEY_BYTES]> {
    <[u8; KEY_BYTES]>::try_from(bytes).map_err(|_| {
        PyValueError::new_err(format!(
            "{what} must be exactly {KEY_BYTES} bytes from the OS CSPRNG, got {}",
            bytes.len()
        ))
    })
}

#[inline]
fn chacha_stream(key: &[u8; KEY_BYTES], index: u32, domain: u32) -> ChaCha20Rng {
    let mut rng = ChaCha20Rng::from_seed(*key);
    rng.set_stream(((domain as u64) << 32) | index as u64);
    rng
}

/// Uniform ternary secret in {-1, 0, 1}^N. A word equal to u32::MAX is skipped so the
/// remaining 2^32 - 1 values split evenly across the three outputs.
fn sample_ternary_secret(key: &[u8; KEY_BYTES]) -> Vec<i64> {
    let mut rng = chacha_stream(key, 0, DOMAIN_SECRET_KEY);
    let mut s = vec![0i64; N];
    let mut i = 0usize;
    while i < N {
        let w = rng.next_u32();
        if w == u32::MAX {
            continue;
        }
        s[i] = (w % 3) as i64 - 1;
        i += 1;
    }
    s
}

/// One centered binomial (eta = 20) error polynomial. Block `c` of the stream yields the
/// eight coefficients `c + 512 * j`, the same stride a CUDA thread uses.
#[inline]
fn sample_cbd_poly(key: &[u8; KEY_BYTES], index: u32, domain: u32, out: &mut [i32; N]) {
    let mut rng = chacha_stream(key, index, domain);
    // 512 blocks of 64 bytes in one call. `fill_bytes` writes the keystream words in order,
    // little-endian, so this is the same stream `next_u32` would give.
    let mut stream = [0u8; N * 8];
    rng.fill_bytes(&mut stream);
    for (c, block) in stream.chunks_exact(64).enumerate() {
        for j in 0..8 {
            let a = u32::from_le_bytes(block[8 * j..8 * j + 4].try_into().unwrap());
            let b = u32::from_le_bytes(block[8 * j + 4..8 * j + 8].try_into().unwrap());
            out[c + (N / 8) * j] =
                (a & CBD_MASK).count_ones() as i32 - (b & CBD_MASK).count_ones() as i32;
        }
    }
}

/// The 32-byte public seed of ciphertext `index`: the first eight words of block 0.
#[inline]
fn derive_public_seed(seed_key: &[u8; KEY_BYTES], index: u32, out: &mut [u8]) {
    let mut rng = chacha_stream(seed_key, index, DOMAIN_PUBLIC_SEED);
    for chunk in out[..32].chunks_exact_mut(4) {
        chunk.copy_from_slice(&rng.next_u32().to_le_bytes());
    }
}

#[pyclass]
struct FastBGV {
    maps: SlotMaps,
}

#[pymethods]
impl FastBGV {
    #[new]
    #[pyo3(signature = (preset="3limb"))]
    fn new(preset: &str) -> Self {
        Self {
            maps: SlotMaps::new(preset),
        }
    }

    /// Fast multi-core secret key generation -> (s_coeff i64[N], s_ntt_qp u64[num_qp, N]).
    /// `seed` is the full 32-byte ChaCha20 key; shorter seeds are rejected.
    fn keygen_secret<'py>(
        &self,
        py: Python<'py>,
        seed: &[u8],
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<u64>>)> {
        let seed = key_from_bytes(seed, "keygen seed")?;
        let num_qp = self.maps.num_qp;
        let (s_coeff, s_ntt_flat) = py.allow_threads(|| {
            let s = sample_ternary_secret(&seed);
            let limbs: Vec<Vec<u64>> = (0..num_qp)
                .into_par_iter()
                .map(|l| {
                    let p = self.maps.all_primes[l];
                    let mut poly = [0u32; N];
                    for i in 0..N {
                        poly[i] = signed_mod_u32(s[i], p);
                    }
                    self.maps.ntt_qp[l].forward_inplace(&mut poly);
                    poly.iter().map(|&v| v as u64).collect()
                })
                .collect();
            let mut flat = Vec::with_capacity(num_qp * N);
            for row in limbs {
                flat.extend_from_slice(&row);
            }
            (s, flat)
        });
        let a_s = numpy::ndarray::Array1::from_vec(s_coeff).into_pyarray(py);
        let a_ntt = numpy::ndarray::Array2::from_shape_vec((num_qp, N), s_ntt_flat)
            .unwrap()
            .into_pyarray(py);
        Ok((a_s, a_ntt))
    }

    /// Parallel Shoup-NTT + ChaCha20 batch encrypt: slots (B, N) int64 -> (c0, c1) (B, num_q, N) u32
    fn encrypt_batch<'py>(
        &self,
        py: Python<'py>,
        s_ntt_qp: PyReadonlyArray2<u64>,
        slots: PyReadonlyArray2<i64>,
        seeds: PyReadonlyArray2<u8>,
        noise_key: &[u8],
    ) -> PyResult<(Bound<'py, PyArray3<u32>>, Bound<'py, PyArray3<u32>>)> {
        let noise_key = key_from_bytes(noise_key, "noise key")?;
        let s_slice = s_ntt_qp.as_slice().unwrap();
        let slots_slice = slots.as_slice().unwrap();
        let seeds_slice = seeds.as_slice().unwrap();
        let batch = slots.shape()[0];
        let num_q = self.maps.num_q;
        let t_prime = self.maps.t_prime;
        assert_eq!(slots.shape()[1], N);

        let mut c0_all = vec![0u32; batch * num_q * N];
        let mut c1_all = vec![0u32; batch * num_q * N];
        let poly_len = num_q * N;

        py.allow_threads(|| {
            c0_all
                .par_chunks_mut(poly_len)
                .zip(c1_all.par_chunks_mut(poly_len))
                .enumerate()
                .for_each(|(b_idx, (c0_out, c1_out))| {
                    let row = &slots_slice[b_idx * N..(b_idx + 1) * N];
                    let seed = &seeds_slice[b_idx * 32..(b_idx + 1) * 32];

                    let mut poly_t = [0u32; N];
                    for j in 0..N {
                        poly_t[j] = signed_mod_u32(row[self.maps.ntt_to_slot[j]], t_prime);
                    }
                    self.maps.ntt_t.inverse_inplace(&mut poly_t);

                    let half_t = (t_prime >> 1) as i64;
                    let t_i64 = t_prime as i64;
                    let mut e = [0i32; N];
                    sample_cbd_poly(&noise_key, b_idx as u32, DOMAIN_ENCRYPT_ERROR, &mut e);

                    let mut m_plus_te = [0i64; N];
                    for i in 0..N {
                        let v = poly_t[i] as i64;
                        let mc = if v > half_t { v - t_i64 } else { v };
                        m_plus_te[i] = mc + t_i64 * e[i] as i64;
                    }

                    let key = seed_to_key(seed);
                    let mut me_ntt = [0u32; N];
                    let mut c1_limb = [0u32; N];
                    for l in 0..num_q {
                        let ql = self.maps.q_primes[l];
                        let ql_i64 = ql as i64;
                        let mu_l = mu_for(ql);
                        let s_l = &s_slice[l * N..(l + 1) * N];

                        expand_single_limb_chacha20(&key, l, ql, &mut c1_limb);
                        c1_out[l * N..(l + 1) * N].copy_from_slice(&c1_limb);

                        for i in 0..N {
                            // |m + t*e| exceeds q_l on the 3-limb preset (t*e reaches 2^30
                            // against 26-bit primes), so this needs a full reduction there.
                            let v = m_plus_te[i];
                            me_ntt[i] = if (0..ql_i64).contains(&v) {
                                v as u32
                            } else if (-ql_i64..0).contains(&v) {
                                (v + ql_i64) as u32
                            } else {
                                signed_mod_u32(v, ql)
                            };
                        }
                        self.maps.ntt_qp[l].forward_inplace(&mut me_ntt);

                        let base = l * N;
                        for i in 0..N {
                            let as_prod = barrett_mod_u64(c1_limb[i] as u64 * s_l[i], ql, mu_l);
                            let neg_as = if as_prod == 0 { 0 } else { ql - as_prod };
                            let s_val = neg_as + me_ntt[i];
                            c0_out[base + i] = if s_val >= ql { s_val - ql } else { s_val };
                        }
                    }
                });
        });

        let arr0 = numpy::ndarray::Array3::from_shape_vec((batch, num_q, N), c0_all).unwrap();
        let arr1 = numpy::ndarray::Array3::from_shape_vec((batch, num_q, N), c1_all).unwrap();
        Ok((arr0.into_pyarray(py), arr1.into_pyarray(py)))
    }

    /// Fused zero-copy quantize + slot-pack + 1-NTT encrypt + wire serialize -> (PyBytes, x_scales_f32).
    /// `seed_key` derives the public per-ciphertext seeds written to the wire. `noise_key`
    /// keys the error stream and must be an independent OS draw that is never sent anywhere.
    #[allow(clippy::too_many_arguments)]
    fn quantize_encrypt_wire_seeded<'py>(
        &self,
        py: Python<'py>,
        s_ntt_qp: PyReadonlyArray2<u64>,
        x_2d: PyReadonlyArray2<f32>,
        act_bits: usize,
        half_mode: usize,
        seed_key: &[u8],
        noise_key: &[u8],
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyArray1<f32>>)> {
        let seed_key = key_from_bytes(seed_key, "public seed key")?;
        let noise_key = key_from_bytes(noise_key, "noise key")?;
        let s_slice = s_ntt_qp.as_slice().unwrap();
        let x_slice = x_2d.as_slice().unwrap();
        let n_tokens = x_2d.shape()[0];
        let k_dim = x_2d.shape()[1];
        let n_in_ct = (k_dim + N - 1) / N;
        let batch = n_tokens * n_in_ct;
        let num_q = self.maps.num_q;
        let qmax = ((1i32 << (act_bits - 1)) - 1) as f32;
        let qmax_i64 = ((1i32 << (act_bits - 1)) - 1) as i64;

        let seeds_len = batch * 32;
        let c0_ct_bytes = num_q * N * 4;
        let total_wire_bytes = 4 + seeds_len + batch * c0_ct_bytes;

        let (wire_buf, x_scales) = py.allow_threads(|| {
            let mut scales = vec![1.0f32; n_tokens];
            let mut x_quant = vec![0i32; n_tokens * k_dim];

            x_quant
                .par_chunks_mut(k_dim)
                .zip(scales.par_iter_mut())
                .enumerate()
                .for_each(|(t_idx, (q_row, sc_out))| {
                    let src = &x_slice[t_idx * k_dim..(t_idx + 1) * k_dim];
                    let mut max_abs = 0.0f32;
                    for &v in src {
                        let av = v.abs();
                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                    let sc = if max_abs > 0.0 { max_abs / qmax } else { 1.0 };
                    *sc_out = sc;
                    let inv_sc = 1.0f32 / sc;
                    for j in 0..k_dim {
                        let r = (src[j] * inv_sc).round_ties_even();
                        let cl = r.clamp(-qmax, qmax) as i32;
                        q_row[j] = cl;
                    }
                });

            let mut buf = vec![0u8; total_wire_bytes];
            buf[0..4].copy_from_slice(&(batch as u32).to_le_bytes());

            for (b_idx, sd) in buf[4..4 + seeds_len].chunks_exact_mut(32).enumerate() {
                derive_public_seed(&seed_key, b_idx as u32, sd);
            }

            let (hdr_and_seeds, c0_region) = buf.split_at_mut(4 + seeds_len);
            let seeds_bytes = &hdr_and_seeds[4..];

            c0_region
                .par_chunks_mut(c0_ct_bytes)
                .enumerate()
                .for_each(|(b_idx, c0_dst)| {
                    let tok_idx = b_idx / n_in_ct;
                    let ct_idx = b_idx % n_in_ct;
                    let tok_q = &x_quant[tok_idx * k_dim..(tok_idx + 1) * k_dim];
                    let col_base = ct_idx * N;
                    let sd = &seeds_bytes[b_idx * 32..(b_idx + 1) * 32];

                    self.maps.encrypt_one_ct_c0_bytes(
                        s_slice,
                        |slot| {
                            let c = col_base + slot;
                            if c < k_dim {
                                tok_q[c].clamp(-qmax_i64 as i32, qmax_i64 as i32) as i64
                            } else if half_mode == 1 && n_in_ct == 1 && slot >= HALF_N && (slot - HALF_N) < k_dim {
                                tok_q[slot - HALF_N] as i64
                            } else {
                                0
                            }
                        },
                        sd,
                        &noise_key,
                        b_idx,
                        c0_dst,
                    );
                });

            (buf, scales)
        });

        let py_bytes = PyBytes::new(py, &wire_buf);
        let py_scales = numpy::ndarray::Array1::from_vec(x_scales).into_pyarray(py);
        Ok((py_bytes, py_scales))
    }

    /// Parallel Shoup-NTT 2-limb -> 1-limb BGV modulus switching + 30-bit bit-packing -> PyBytes
    fn modswitch_pack_1limb<'py>(
        &self,
        py: Python<'py>,
        y0: PyReadonlyArray3<u32>,
        y1: PyReadonlyArray3<u32>,
    ) -> Bound<'py, PyBytes> {
        assert_eq!(self.maps.num_q, 2, "modswitch_pack_1limb requires 2limb preset");
        let y0_slice = y0.as_slice().unwrap();
        let y1_slice = y1.as_slice().unwrap();
        let batch = y0.shape()[0];
        let total_bytes = 4 + 2 * batch * PACKED_1LIMB_POLY_BYTES;

        let out_buf = py.allow_threads(|| {
            let mut buf = vec![0u8; total_bytes];
            let hdr = (batch as u32) | MODSWITCH_1LIMB_FLAG;
            buf[0..4].copy_from_slice(&hdr.to_le_bytes());

            let q0 = self.maps.q_primes[0];
            let q1 = self.maps.q_primes[1];
            let half_q1 = q1 >> 1;
            let q1_i64 = q1 as i64;
            let t_mod_q0 = (self.maps.t_prime % q0) as i64;
            let t_inv_q1 = self.maps.t_inv_q1;
            let t_inv_q1_s = self.maps.t_inv_q1_shoup;
            let q1_inv_q0 = self.maps.q1_inv_q0;
            let q1_inv_q0_s = self.maps.q1_inv_q0_shoup;

            buf[4..]
                .par_chunks_mut(PACKED_1LIMB_POLY_BYTES)
                .enumerate()
                .for_each(|(poly_idx, dst_chunk)| {
                    let comp_idx = poly_idx / batch;
                    let b = poly_idx % batch;
                    let src = if comp_idx == 0 { y0_slice } else { y1_slice };
                    let off0 = (b * 2) * N;
                    let off1 = (b * 2 + 1) * N;

                    let mut c0 = [0u32; N];
                    let mut c1 = [0u32; N];
                    c0.copy_from_slice(&src[off0..off0 + N]);
                    c1.copy_from_slice(&src[off1..off1 + N]);

                    self.maps.ntt_qp[0].inverse_inplace(&mut c0);
                    self.maps.ntt_qp[1].inverse_inplace(&mut c1);

                    for i in 0..N {
                        let neg_c1 = if c1[i] == 0 { 0 } else { q1 - c1[i] };
                        let raw_d = mul_mod_shoup(neg_c1, t_inv_q1, t_inv_q1_s, q1);
                        let delta = if raw_d > half_q1 {
                            raw_d as i64 - q1_i64
                        } else {
                            raw_d as i64
                        };
                        let sum_q0 = signed_mod_u32(c0[i] as i64 + t_mod_q0 * delta, q0);
                        c0[i] = mul_mod_shoup(sum_q0, q1_inv_q0, q1_inv_q0_s, q0);
                    }

                    self.maps.ntt_qp[0].forward_inplace(&mut c0);

                    for g in 0..(N / 4) {
                        let b4 = g * 4;
                        pack_u30_4(
                            c0[b4],
                            c0[b4 + 1],
                            c0[b4 + 2],
                            c0[b4 + 3],
                            &mut dst_chunk[g * 15..(g + 1) * 15],
                        );
                    }
                });

            buf
        });

        PyBytes::new(py, &out_buf)
    }

    /// Parallel unpack + 1-limb modswitched decrypt -> (B, N) int64 slots
    fn unpack_decrypt_1limb<'py>(
        &self,
        py: Python<'py>,
        s_ntt_qp: PyReadonlyArray2<u64>,
        buf: &[u8],
    ) -> Bound<'py, PyArray2<i64>> {
        assert_eq!(self.maps.num_q, 2, "unpack_decrypt_1limb requires 2limb preset");
        let s_slice = s_ntt_qp.as_slice().unwrap();
        let s0 = &s_slice[0..N];
        let hdr = u32::from_le_bytes(buf[0..4].try_into().unwrap());
        let batch = (hdr & !MODSWITCH_1LIMB_FLAG) as usize;
        let c0_region = &buf[4..4 + batch * PACKED_1LIMB_POLY_BYTES];
        let c1_region = &buf[4 + batch * PACKED_1LIMB_POLY_BYTES..4 + 2 * batch * PACKED_1LIMB_POLY_BYTES];

        let mut flat = vec![0i64; batch * N];
        py.allow_threads(|| {
            flat.par_chunks_mut(N).enumerate().for_each(|(b, out_row)| {
                let c0_b = &c0_region[b * PACKED_1LIMB_POLY_BYTES..(b + 1) * PACKED_1LIMB_POLY_BYTES];
                let c1_b = &c1_region[b * PACKED_1LIMB_POLY_BYTES..(b + 1) * PACKED_1LIMB_POLY_BYTES];
                self.maps.decrypt_1limb_one(s0, c0_b, c1_b, out_row);
            });
        });

        numpy::ndarray::Array2::from_shape_vec((batch, N), flat)
            .unwrap()
            .into_pyarray(py)
    }

    /// Fused unpack + 1-limb decrypt + Half-Ring fold + float32 rescale -> (n_tokens, out_features) f32
    fn unpack_decrypt_rescale_1limb<'py>(
        &self,
        py: Python<'py>,
        s_ntt_qp: PyReadonlyArray2<u64>,
        buf: &[u8],
        x_scales: PyReadonlyArray1<f32>,
        w_scales: PyReadonlyArray1<f32>,
        n_tokens: usize,
        out_features: usize,
        half_mode: usize,
    ) -> Bound<'py, PyArray2<f32>> {
        assert_eq!(self.maps.num_q, 2, "unpack_decrypt_rescale_1limb requires 2limb preset");
        let s_slice = s_ntt_qp.as_slice().unwrap();
        let s0 = &s_slice[0..N];
        let xs = x_scales.as_slice().unwrap();
        let ws = w_scales.as_slice().unwrap();

        let hdr = u32::from_le_bytes(buf[0..4].try_into().unwrap());
        let batch = (hdr & !MODSWITCH_1LIMB_FLAG) as usize;
        let n_out_ct = (out_features + N - 1) / N;
        assert_eq!(batch, n_tokens * n_out_ct);

        let c0_region = &buf[4..4 + batch * PACKED_1LIMB_POLY_BYTES];
        let c1_region = &buf[4 + batch * PACKED_1LIMB_POLY_BYTES..4 + 2 * batch * PACKED_1LIMB_POLY_BYTES];

        let mut y_out = vec![0.0f32; n_tokens * out_features];
        py.allow_threads(|| {
            let mut slots_all = vec![0i64; batch * N];
            slots_all.par_chunks_mut(N).enumerate().for_each(|(b, out_row)| {
                let c0_b = &c0_region[b * PACKED_1LIMB_POLY_BYTES..(b + 1) * PACKED_1LIMB_POLY_BYTES];
                let c1_b = &c1_region[b * PACKED_1LIMB_POLY_BYTES..(b + 1) * PACKED_1LIMB_POLY_BYTES];
                self.maps.decrypt_1limb_one(s0, c0_b, c1_b, out_row);
            });

            let row_stride = n_out_ct * N;
            y_out
                .par_chunks_mut(out_features)
                .enumerate()
                .for_each(|(tok, y_row)| {
                    let x_sc = xs[tok];
                    let sl = &slots_all[tok * row_stride..(tok + 1) * row_stride];
                    if half_mode == 2 {
                        for j in 0..out_features {
                            let v = (sl[j] + sl[HALF_N + j]) as f32;
                            y_row[j] = v * (x_sc * ws[j]);
                        }
                    } else {
                        for j in 0..out_features {
                            y_row[j] = (sl[j] as f32) * (x_sc * ws[j]);
                        }
                    }
                });
        });

        numpy::ndarray::Array2::from_shape_vec((n_tokens, out_features), y_out)
            .unwrap()
            .into_pyarray(py)
    }

    /// Parallel Shoup-NTT batch decrypt: c0, c1 (B, num_q, N) u32 -> slots (B, N) i64
    fn decrypt_batch<'py>(
        &self,
        py: Python<'py>,
        s_ntt_qp: PyReadonlyArray2<u64>,
        c0: PyReadonlyArray3<u32>,
        c1: PyReadonlyArray3<u32>,
    ) -> Bound<'py, PyArray2<i64>> {
        let s_slice = s_ntt_qp.as_slice().unwrap();
        let c0_slice = c0.as_slice().unwrap();
        let c1_slice = c1.as_slice().unwrap();
        let batch = c0.shape()[0];
        let num_q = self.maps.num_q;
        let t_prime = self.maps.t_prime;
        let inv_q: Vec<f64> = self.maps.q_primes.iter().map(|&q| 1.0f64 / q as f64).collect();

        let mut flat = vec![0i64; batch * N];
        py.allow_threads(|| {
            flat.par_chunks_mut(N).enumerate().for_each(|(b_idx, out)| {
                let mut bufs = [[0u32; N]; 3];
                for l in 0..num_q {
                    let ql = self.maps.q_primes[l];
                    let mu_l = mu_for(ql);
                    let s_l = &s_slice[l * N..(l + 1) * N];
                    let off = (b_idx * num_q + l) * N;
                    let buf = &mut bufs[l];
                    for i in 0..N {
                        let a = c0_slice[off + i] as u64;
                        let b = c1_slice[off + i] as u64;
                        buf[i] = barrett_mod_u64(a + b * s_l[i], ql, mu_l);
                    }
                    self.maps.ntt_qp[l].inverse_inplace(buf);
                }

                let mut poly_t = [0u32; N];
                let t_i64 = t_prime as i64;
                let qhi = &self.maps.q_hat_inv_mod_q;
                let qhis = &self.maps.q_hat_inv_shoup;

                if num_q == 2 {
                    let q0 = self.maps.q_primes[0] as u64;
                    let q1 = self.maps.q_primes[1] as u64;
                    let q_prod = self.maps.q_prod_u64;
                    let half_q = q_prod >> 1;
                    for i in 0..N {
                        let y0 = mul_mod_shoup(bufs[0][i], qhi[0], qhis[0], q0 as u32) as u64;
                        let y1 = mul_mod_shoup(bufs[1][i], qhi[1], qhis[1], q1 as u32) as u64;
                        let mut val = y0 * q1 + y1 * q0;
                        if val >= q_prod {
                            val -= q_prod;
                        }
                        let centered = if val > half_q {
                            (val as i64) - (q_prod as i64)
                        } else {
                            val as i64
                        };
                        let mut r = centered % t_i64;
                        if r < 0 {
                            r += t_i64;
                        }
                        poly_t[i] = r as u32;
                    }
                } else {
                    let mu_t = mu_for(t_prime);
                    let q_mod_t_i64 = self.maps.q_mod_t as i64;
                    let qht = &self.maps.q_hat_mod_t;
                    for i in 0..N {
                        let y0 = mul_mod_shoup(bufs[0][i], qhi[0], qhis[0], self.maps.q_primes[0]);
                        let y1 = mul_mod_shoup(bufs[1][i], qhi[1], qhis[1], self.maps.q_primes[1]);
                        let y2 = mul_mod_shoup(bufs[2][i], qhi[2], qhis[2], self.maps.q_primes[2]);
                        let k_f = (y0 as f64) * inv_q[0]
                            + (y1 as f64) * inv_q[1]
                            + (y2 as f64) * inv_q[2];
                        let acc_t = barrett_mod_u64(
                            (y0 as u64) * qht[0] + (y1 as u64) * qht[1] + (y2 as u64) * qht[2],
                            t_prime,
                            mu_t,
                        ) as i64;
                        let k = k_f.round() as i64;
                        let mut r = acc_t - k * q_mod_t_i64;
                        while r < 0 {
                            r += t_i64;
                        }
                        while r >= t_i64 {
                            r -= t_i64;
                        }
                        poly_t[i] = r as u32;
                    }
                }

                self.maps.ntt_t.forward_inplace(&mut poly_t);
                let half_t = (t_prime >> 1) as i64;
                for k in 0..N {
                    let v = poly_t[self.maps.slot_to_ntt[k]] as i64;
                    out[k] = if v > half_t { v - t_i64 } else { v };
                }
            });
        });

        numpy::ndarray::Array2::from_shape_vec((batch, N), flat)
            .unwrap()
            .into_pyarray(py)
    }

    /// Parallel Shoup-NTT + ChaCha20 Galois keygen
    fn keygen_galois_batch<'py>(
        &self,
        py: Python<'py>,
        s_ntt_qp: PyReadonlyArray2<u64>,
        perms: PyReadonlyArray2<i64>,
        seeds: PyReadonlyArray3<u8>,
        noise_key: &[u8],
    ) -> PyResult<Bound<'py, PyArray3<u32>>> {
        let noise_key = key_from_bytes(noise_key, "noise key")?;
        let s_slice = s_ntt_qp.as_slice().unwrap();
        let perms_slice = perms.as_slice().unwrap();
        let seeds_slice = seeds.as_slice().unwrap();
        let num_keys = perms.shape()[0];
        let num_q = self.maps.num_q;
        let num_qp = self.maps.num_qp;
        let total_l = num_q * num_qp;

        let mut flat = vec![0u32; num_keys * total_l * N];
        py.allow_threads(|| {
            flat.par_chunks_mut(total_l * N)
                .enumerate()
                .for_each(|(k_idx, b_out)| {
                    let perm = &perms_slice[k_idx * N..(k_idx + 1) * N];

                    let mut e_ntt = [0u32; N];
                    let mut e_j = [0i32; N];
                    for j in 0..num_q {
                        let sd_off = (k_idx * num_q + j) * 32;
                        let a_j = expand_uniform_chacha20(
                            &seeds_slice[sd_off..sd_off + 32],
                            &self.maps.all_primes,
                        );
                        sample_cbd_poly(
                            &noise_key,
                            (k_idx * num_q + j) as u32,
                            DOMAIN_GALOIS_ERROR,
                            &mut e_j,
                        );

                        for l in 0..num_qp {
                            let mod_l = self.maps.all_primes[l];
                            let mod_l64 = mod_l as u64;
                            let s_l = &s_slice[l * N..(l + 1) * N];
                            let a_jl = &a_j[l * N..(l + 1) * N];
                            let t_mod_l = self.maps.t_mod_qp[l];
                            let t_mod_l_s = self.maps.t_mod_qp_shoup[l];

                            for i in 0..N {
                                e_ntt[i] = signed_mod_u32(e_j[i] as i64, mod_l);
                            }
                            self.maps.ntt_qp[l].forward_inplace(&mut e_ntt);

                            let out_base = (j * num_qp + l) * N;
                            let pmq = if l == j { self.maps.p_mod_q[j] as u64 } else { 0u64 };
                            for i in 0..N {
                                let as_prod = ((a_jl[i] as u64 * s_l[i]) % mod_l64) as u32;
                                let neg_as = if as_prod == 0 { 0 } else { mod_l - as_prod };
                                let te = mul_mod_shoup(e_ntt[i], t_mod_l, t_mod_l_s, mod_l);
                                let mut val = neg_as + te;
                                if val >= mod_l {
                                    val -= mod_l;
                                }
                                if l == j {
                                    let add_term = ((pmq * s_l[perm[i] as usize]) % mod_l64) as u32;
                                    val += add_term;
                                    if val >= mod_l {
                                        val -= mod_l;
                                    }
                                }
                                b_out[out_base + i] = val;
                            }
                        }
                    }
                });
        });

        Ok(numpy::ndarray::Array3::from_shape_vec((num_keys, total_l, N), flat)
            .unwrap()
            .into_pyarray(py))
    }

    /// Parallel ChaCha20 seed expansion: seeds (K, 32) -> (K, num_primes, N) uint32
    fn expand_seeds_batch<'py>(
        &self,
        py: Python<'py>,
        seeds: PyReadonlyArray2<u8>,
        primes: PyReadonlyArray1<u64>,
    ) -> Bound<'py, PyArray3<u32>> {
        let seeds_slice = seeds.as_slice().unwrap();
        let primes_vec: Vec<u32> = primes.as_slice().unwrap().iter().map(|&p| p as u32).collect();
        let k_count = seeds.shape()[0];
        let n_p = primes_vec.len();

        let mut flat = vec![0u32; k_count * n_p * N];
        py.allow_threads(|| {
            flat.par_chunks_mut(n_p * N)
                .enumerate()
                .for_each(|(idx, row)| {
                    let sd = &seeds_slice[idx * 32..(idx + 1) * 32];
                    let v = expand_uniform_chacha20(sd, &primes_vec);
                    row.copy_from_slice(&v);
                });
        });

        numpy::ndarray::Array3::from_shape_vec((k_count, n_p, N), flat)
            .unwrap()
            .into_pyarray(py)
    }
}

/// Multi-core L1-resident SIMD Gated DeltaNet recurrence for CPU clients & local drafters.
/// Inputs:
///   q_flat:     (B * L * H_k * d_k) f32
///   k_flat:     (B * L * H_k * d_k) f32
///   v_flat:     (B * L * H_v * d_v) f32
///   g_flat:     (B * L * H_v) f32
///   beta_flat:  (B * L * H_v) f32
///   state_flat: (B * H_v * d_k * d_v) f32 (updated IN-PLACE!)
/// Returns:
///   out_bhlv:   (B * H_v * L * d_v) f32
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gated_delta_rule_cpu<'py>(
    py: Python<'py>,
    q_flat: PyReadonlyArray1<f32>,
    k_flat: PyReadonlyArray1<f32>,
    v_flat: PyReadonlyArray1<f32>,
    g_flat: PyReadonlyArray1<f32>,
    beta_flat: PyReadonlyArray1<f32>,
    mut state_flat: PyReadwriteArray1<f32>,
    b_sz: usize,
    seq_len: usize,
    h_k: usize,
    d_k: usize,
    h_v: usize,
    d_v: usize,
    use_l2norm: bool,
) -> Bound<'py, PyArray1<f32>> {
    let qs = q_flat.as_slice().unwrap();
    let ks = k_flat.as_slice().unwrap();
    let vs = v_flat.as_slice().unwrap();
    let gs = g_flat.as_slice().unwrap();
    let bs = beta_flat.as_slice().unwrap();
    let st = state_flat.as_slice_mut().unwrap();

    let heads_ratio = h_v / h_k;
    let inv_sqrt_dk = 1.0f32 / (d_k as f32).sqrt();
    let state_stride = d_k * d_v;
    let out_stride = seq_len * d_v;
    let mut out_bhlv = vec![0.0f32; b_sz * h_v * out_stride];

    py.allow_threads(|| {
        st.par_chunks_mut(state_stride)
            .zip(out_bhlv.par_chunks_mut(out_stride))
            .enumerate()
            .for_each(|(bh, (state_bh, out_bh))| {
                let b = bh / h_v;
                let hv = bh % h_v;
                let hk = hv / heads_ratio;

                let mut q_loc = vec![0.0f32; d_k];
                let mut k_loc = vec![0.0f32; d_k];
                let mut kv_mem = vec![0.0f32; d_v];
                let mut delta = vec![0.0f32; d_v];

                for t in 0..seq_len {
                    let qk_off = ((b * seq_len + t) * h_k + hk) * d_k;
                    let v_off = ((b * seq_len + t) * h_v + hv) * d_v;
                    let gb_off = (b * seq_len + t) * h_v + hv;

                    let q_src = &qs[qk_off..qk_off + d_k];
                    let k_src = &ks[qk_off..qk_off + d_k];
                    let v_src = &vs[v_off..v_off + d_v];

                    if use_l2norm {
                        let mut q_sq = 0.0f32;
                        let mut k_sq = 0.0f32;
                        for i in 0..d_k {
                            q_sq += q_src[i] * q_src[i];
                            k_sq += k_src[i] * k_src[i];
                        }
                        let q_scale = inv_sqrt_dk / (q_sq + 1e-6f32).sqrt();
                        let k_scale = 1.0f32 / (k_sq + 1e-6f32).sqrt();
                        for i in 0..d_k {
                            q_loc[i] = q_src[i] * q_scale;
                            k_loc[i] = k_src[i] * k_scale;
                        }
                    } else {
                        for i in 0..d_k {
                            q_loc[i] = q_src[i] * inv_sqrt_dk;
                            k_loc[i] = k_src[i];
                        }
                    }

                    let dec = gs[gb_off].exp();
                    let bet = bs[gb_off];
                    kv_mem.fill(0.0f32);

                    for ik in 0..d_k {
                        let kt = k_loc[ik];
                        let row = &mut state_bh[ik * d_v..(ik + 1) * d_v];
                        for iv in 0..d_v {
                            let s_dec = row[iv] * dec;
                            row[iv] = s_dec;
                            kv_mem[iv] += s_dec * kt;
                        }
                    }

                    for iv in 0..d_v {
                        delta[iv] = (v_src[iv] - kv_mem[iv]) * bet;
                    }

                    let out_t = &mut out_bh[t * d_v..(t + 1) * d_v];
                    out_t.fill(0.0f32);
                    for ik in 0..d_k {
                        let kt = k_loc[ik];
                        let qt = q_loc[ik];
                        let row = &mut state_bh[ik * d_v..(ik + 1) * d_v];
                        for iv in 0..d_v {
                            let s_new = row[iv] + kt * delta[iv];
                            row[iv] = s_new;
                            out_t[iv] += s_new * qt;
                        }
                    }
                }
            });
    });

    out_bhlv.into_pyarray(py)
}

#[pymodule]
fn phantxm_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FastBGV>()?;
    m.add_function(wrap_pyfunction!(gated_delta_rule_cpu, m)?)?;
    Ok(())
}
