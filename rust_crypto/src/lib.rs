use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

const N: usize = 4096;
const HALF_N: usize = 2048;
const T: u32 = 67084289;
const PSI_T: u32 = 14362246;
const Q_PRIMES: [u32; 3] = [67043329, 66994177, 66969601];
const P_PRIME: u32 = 268369921;
const ALL_PRIMES: [u32; 4] = [67043329, 66994177, 66969601, 268369921];
const ALL_PSIS: [u32; 4] = [54277638, 41178354, 46422139, 262383721];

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

// Exact RFC-8439 ChaCha20 block (matches Python & CUDA bit-for-bit!)
#[inline(always)]
fn qr(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]); s[d] ^= s[a]; s[d] = s[d].rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]); s[b] ^= s[c]; s[b] = s[b].rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]); s[d] ^= s[a]; s[d] = s[d].rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]); s[b] ^= s[c]; s[b] = s[b].rotate_left(7);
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
    if r >= p64 { r -= p64; }
    if r >= p64 { r -= p64; }
    r as u32
}

#[inline(always)]
fn mu_for(p: u32) -> u64 {
    ((1u128 << 64) / (p as u128)) as u64
}

#[inline]
fn expand_uniform_chacha20(seed: &[u8], primes: &[u32]) -> Vec<u32> {
    let mut key = [0u32; 8];
    for i in 0..8 {
        key[i] = u32::from_le_bytes(seed[i * 4..i * 4 + 4].try_into().unwrap());
    }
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
                for j in 0..t {
                    let u = a[base + j];
                    let w = mul_mod_shoup(a[base + j + t], tw, tws, p);
                    let mut s = u + w;
                    if s >= p {
                        s -= p;
                    }
                    let d = if u >= w { u - w } else { u + p - w };
                    a[base + j] = s;
                    a[base + j + t] = d;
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
                for j in 0..t {
                    let u = a[base + j];
                    let w = a[base + j + t];
                    let mut s = u + w;
                    if s >= p {
                        s -= p;
                    }
                    let d = if u >= w { u - w } else { u + p - w };
                    a[base + j] = s;
                    a[base + j + t] = mul_mod_shoup(d, tw, tws, p);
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

#[inline(always)]
fn sample_cbd_error(rng: &mut ChaCha20Rng) -> i32 {
    let a: u32 = rng.gen::<u32>() & ((1 << 20) - 1);
    let b: u32 = rng.gen::<u32>() & ((1 << 20) - 1);
    (a.count_ones() as i32) - (b.count_ones() as i32)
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

    /// Parallel Shoup-NTT + ChaCha20 batch encrypt: slots (B, N) int64 -> (c0, c1) (B, num_q, N) u32
    fn encrypt_batch<'py>(
        &self,
        py: Python<'py>,
        s_ntt_qp: PyReadonlyArray2<u64>,
        slots: PyReadonlyArray2<i64>,
        seeds: PyReadonlyArray2<u8>,
        noise_seed: u64,
    ) -> (Bound<'py, PyArray3<u32>>, Bound<'py, PyArray3<u32>>) {
        let s_slice = s_ntt_qp.as_slice().unwrap();
        let slots_slice = slots.as_slice().unwrap();
        let seeds_slice = seeds.as_slice().unwrap();
        let batch = slots.shape()[0];
        let num_q = self.maps.num_q;
        let t_prime = self.maps.t_prime;
        assert_eq!(slots.shape()[1], N);

        let results: Vec<(Vec<u32>, Vec<u32>)> = py.allow_threads(|| {
            (0..batch)
                .into_par_iter()
                .map(|b_idx| {
                    let row = &slots_slice[b_idx * N..(b_idx + 1) * N];
                    let seed = &seeds_slice[b_idx * 32..(b_idx + 1) * 32];

                    let mut poly_t = vec![0u32; N];
                    for j in 0..N {
                        poly_t[j] = signed_mod_u32(row[self.maps.ntt_to_slot[j]], t_prime);
                    }
                    self.maps.ntt_t.inverse_inplace(&mut poly_t);

                    let half_t = (t_prime >> 1) as i32;
                    let mut m_centered = vec![0i32; N];
                    for i in 0..N {
                        let v = poly_t[i] as i32;
                        m_centered[i] = if v > half_t { v - t_prime as i32 } else { v };
                    }

                    let mut rng = ChaCha20Rng::seed_from_u64(
                        noise_seed ^ ((b_idx as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15)),
                    );
                    let mut e = vec![0i32; N];
                    for i in 0..N {
                        e[i] = sample_cbd_error(&mut rng);
                    }

                    let c1_out = expand_uniform_chacha20(seed, &self.maps.q_primes);
                    let mut c0_out = vec![0u32; num_q * N];

                    let mut m_ntt = vec![0u32; N];
                    let mut e_ntt = vec![0u32; N];
                    for l in 0..num_q {
                        let ql = self.maps.q_primes[l];
                        let mu_l = mu_for(ql);
                        let t_mod_ql = self.maps.t_mod_qp[l];
                        let t_mod_ql_s = self.maps.t_mod_qp_shoup[l];
                        let s_l = &s_slice[l * N..(l + 1) * N];
                        let c1_l = &c1_out[l * N..(l + 1) * N];

                        for i in 0..N {
                            let mc = m_centered[i];
                            m_ntt[i] = if mc < 0 { (mc + ql as i32) as u32 } else { mc as u32 };
                            let ec = e[i];
                            e_ntt[i] = if ec < 0 { (ec + ql as i32) as u32 } else { ec as u32 };
                        }
                        self.maps.ntt_qp[l].forward_inplace(&mut m_ntt);
                        self.maps.ntt_qp[l].forward_inplace(&mut e_ntt);

                        let base = l * N;
                        for i in 0..N {
                            let as_prod = barrett_mod_u64(c1_l[i] as u64 * s_l[i], ql, mu_l);
                            let neg_as = if as_prod == 0 { 0 } else { ql - as_prod };
                            let te = mul_mod_shoup(e_ntt[i], t_mod_ql, t_mod_ql_s, ql);
                            let mut val = neg_as + m_ntt[i];
                            if val >= ql { val -= ql; }
                            val += te;
                            if val >= ql { val -= ql; }
                            c0_out[base + i] = val;
                        }
                    }
                    (c0_out, c1_out)
                })
                .collect()
        });

        let mut c0_all = Vec::with_capacity(batch * num_q * N);
        let mut c1_all = Vec::with_capacity(batch * num_q * N);
        for (c0, c1) in results {
            c0_all.extend_from_slice(&c0);
            c1_all.extend_from_slice(&c1);
        }
        let arr0 = numpy::ndarray::Array3::from_shape_vec((batch, num_q, N), c0_all).unwrap();
        let arr1 = numpy::ndarray::Array3::from_shape_vec((batch, num_q, N), c1_all).unwrap();
        (arr0.into_pyarray(py), arr1.into_pyarray(py))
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

        let results: Vec<Vec<i64>> = py.allow_threads(|| {
            (0..batch)
                .into_par_iter()
                .map(|b_idx| {
                    let mut bufs: Vec<Vec<u32>> = (0..num_q).map(|_| vec![0u32; N]).collect();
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

                    let mut poly_t = vec![0u32; N];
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
                            if val >= q_prod { val -= q_prod; }
                            let centered = if val > half_q { (val as i64) - (q_prod as i64) } else { val as i64 };
                            let mut r = centered % t_i64;
                            if r < 0 { r += t_i64; }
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
                            let k_f = (y0 as f64) * inv_q[0] + (y1 as f64) * inv_q[1] + (y2 as f64) * inv_q[2];
                            let acc_t = barrett_mod_u64(
                                (y0 as u64) * qht[0] + (y1 as u64) * qht[1] + (y2 as u64) * qht[2],
                                t_prime,
                                mu_t,
                            ) as i64;
                            let k = k_f.round() as i64;
                            let mut r = acc_t - k * q_mod_t_i64;
                            while r < 0 { r += t_i64; }
                            while r >= t_i64 { r -= t_i64; }
                            poly_t[i] = r as u32;
                        }
                    }

                    self.maps.ntt_t.forward_inplace(&mut poly_t);
                    let half_t = (t_prime >> 1) as i64;
                    let mut out = vec![0i64; N];
                    for k in 0..N {
                        let v = poly_t[self.maps.slot_to_ntt[k]] as i64;
                        out[k] = if v > half_t { v - t_i64 } else { v };
                    }
                    out
                })
                .collect()
        });

        let mut flat = Vec::with_capacity(batch * N);
        for row in results {
            flat.extend_from_slice(&row);
        }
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
        noise_seed: u64,
    ) -> Bound<'py, PyArray3<u32>> {
        let s_slice = s_ntt_qp.as_slice().unwrap();
        let perms_slice = perms.as_slice().unwrap();
        let seeds_slice = seeds.as_slice().unwrap();
        let num_keys = perms.shape()[0];
        let num_q = self.maps.num_q;
        let num_qp = self.maps.num_qp;
        let total_l = num_q * num_qp;

        let results: Vec<Vec<u32>> = py.allow_threads(|| {
            (0..num_keys)
                .into_par_iter()
                .map(|k_idx| {
                    let perm = &perms_slice[k_idx * N..(k_idx + 1) * N];
                    let mut b_out = vec![0u32; total_l * N];
                    let mut rng = ChaCha20Rng::seed_from_u64(
                        noise_seed ^ ((k_idx as u64 + 1).wrapping_mul(0xBF58476D1CE4E5B9)),
                    );

                    let mut e_ntt = vec![0u32; N];
                    for j in 0..num_q {
                        let sd_off = (k_idx * num_q + j) * 32;
                        let a_j = expand_uniform_chacha20(&seeds_slice[sd_off..sd_off + 32], &self.maps.all_primes);
                        let mut e_j = vec![0i32; N];
                        for i in 0..N {
                            e_j[i] = sample_cbd_error(&mut rng);
                        }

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
                                if val >= mod_l { val -= mod_l; }
                                if l == j {
                                    let add_term = ((pmq * s_l[perm[i] as usize]) % mod_l64) as u32;
                                    val += add_term;
                                    if val >= mod_l { val -= mod_l; }
                                }
                                b_out[out_base + i] = val;
                            }
                        }
                    }
                    b_out
                })
                .collect()
        });

        let mut flat = Vec::with_capacity(num_keys * total_l * N);
        for row in results {
            flat.extend_from_slice(&row);
        }
        numpy::ndarray::Array3::from_shape_vec((num_keys, total_l, N), flat)
            .unwrap()
            .into_pyarray(py)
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

        let results: Vec<Vec<u32>> = py.allow_threads(|| {
            (0..k_count)
                .into_par_iter()
                .map(|idx| {
                    let sd = &seeds_slice[idx * 32..(idx + 1) * 32];
                    expand_uniform_chacha20(sd, &primes_vec)
                })
                .collect()
        });

        let mut flat = Vec::with_capacity(k_count * n_p * N);
        for row in results {
            flat.extend_from_slice(&row);
        }
        numpy::ndarray::Array3::from_shape_vec((k_count, n_p, N), flat)
            .unwrap()
            .into_pyarray(py)
    }
}

#[pymodule]
fn phantxm_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FastBGV>()?;
    Ok(())
}
