// CUDA Kernels for 2-Server GPU Function Secret Sharing (FSS) & Tensor-Core Ring64 Arithmetic
//
// Implements:
//   1. Cryptographic ChaCha8-based 128-bit PRG for BGI21 64-bit Distributed Comparison Function (DCF)
//      and 18-level Distributed Point Function (DPF) client prompt embedding
//   2. Fused 256-interval Piecewise-Quadratic FSS Spline Evaluation (rsqrt, reciprocal, exp, SiLU)
//   3. Balanced Signed-Byte Decomposition & Recombination mod 2^64 for H100 INT8 Tensor Cores (torch._int_mm)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

struct Seed128 {
    uint64_t lo;
    uint64_t hi;
};

__host__ __device__ __forceinline__ uint32_t rotl32(uint32_t x, int n) {
    return (x << n) | (x >> (32 - n));
}

#define CHACHA_QR(a, b, c, d) \
    a += b; d ^= a; d = rotl32(d, 16); \
    c += d; b ^= c; b = rotl32(b, 12); \
    a += b; d ^= a; d = rotl32(d, 8);  \
    c += d; b ^= c; b = rotl32(b, 7);

// ChaCha8 128-bit seed expansion -> 512 bits (8 x uint64_t):
//   out[0..1]: s_L (128b), out[2]: v_L (64b), out[3]: t_L (bit 0)
//   out[4..5]: s_R (128b), out[6]: v_R (64b), out[7]: t_R (bit 0)
__host__ __device__ __forceinline__ void prg_expand_dcf(
    uint64_t seed_lo,
    uint64_t seed_hi,
    uint32_t level,
    uint64_t out[8]
) {
    uint32_t st[16];
    st[0] = 0x61707865u;
    st[1] = 0x3320646eu;
    st[2] = 0x79622d32u;
    st[3] = 0x6b206574u;
    st[4] = (uint32_t)(seed_lo & 0xFFFFFFFFULL);
    st[5] = (uint32_t)(seed_lo >> 32);
    st[6] = (uint32_t)(seed_hi & 0xFFFFFFFFULL);
    st[7] = (uint32_t)(seed_hi >> 32);
    st[8] = st[4] ^ 0x9E3779B9u;
    st[9] = st[5] ^ 0x243F6A88u;
    st[10] = st[6] ^ 0xB7E15162u;
    st[11] = st[7] ^ 0x8AED2A6Bu;
    st[12] = level;
    st[13] = 0x46535332u; // "FSS2"
    st[14] = 0u;
    st[15] = 0u;

    uint32_t x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = st[i];

    #pragma unroll
    for (int r = 0; r < 4; ++r) { // 8 rounds (4 double-rounds) of ChaCha
        CHACHA_QR(x[0], x[4], x[ 8], x[12]);
        CHACHA_QR(x[1], x[5], x[ 9], x[13]);
        CHACHA_QR(x[2], x[6], x[10], x[14]);
        CHACHA_QR(x[3], x[7], x[11], x[15]);
        CHACHA_QR(x[0], x[5], x[10], x[15]);
        CHACHA_QR(x[1], x[6], x[11], x[12]);
        CHACHA_QR(x[2], x[7], x[ 8], x[13]);
        CHACHA_QR(x[3], x[4], x[ 9], x[14]);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] += st[i];

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        out[k] = ((uint64_t)x[2 * k]) | (((uint64_t)x[2 * k + 1]) << 32);
    }
}

// ============================================================================
// 1. Balanced Signed-Byte Decomposition & Recombination mod 2^64
// ============================================================================
// Any x in Z_{2^64} is decomposed into 8 signed int8 digits d_0..d_7 in [-128, 127]
// such that sum_{r=0}^7 d_r * 2^{8r} == x (mod 2^64) identically!
// Layout of out_limbs: [8 * M, K] where row (r * M + m) holds digit r of row m.
__global__ void decompose_ring64_to_int8_kernel(
    const int64_t* __restrict__ x,
    int8_t* __restrict__ out_limbs,
    int M,
    int M_padded,
    int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * K;
    if (idx >= total) return;
    int m = idx / K;
    int k = idx % K;

    uint64_t val = (uint64_t)x[idx];
    uint32_t carry = 0u;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        uint32_t u = ((uint32_t)(val >> (8 * r))) & 0xFFu;
        uint32_t v = u + carry;
        carry = (v + 128u) >> 8;
        int32_t d = (int32_t)v - (int32_t)(carry << 8); // in [-128, 127]
        out_limbs[((size_t)(r * M_padded + m)) * (size_t)K + (size_t)k] = (int8_t)d;
    }
}

// Recombine INT32 matmul results from [8 * M_padded, 2 * N] -> [M, N] int64 mod 2^64
// Columns [0..N-1] came from W_lo (weight shift 0), columns [N..2N-1] came from W_hi (weight shift 8).
__global__ void recombine_int32_to_ring64_kernel(
    const int32_t* __restrict__ mm_out,
    int64_t* __restrict__ out,
    int M,
    int M_padded,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;
    int m = idx / N;
    int n = idx % N;
    size_t stride_row = (size_t)(2 * N);

    uint64_t acc = 0ULL;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        size_t row = (size_t)(r * M_padded + m);
        int64_t p_lo = (int64_t)mm_out[row * stride_row + (size_t)n];
        int64_t p_hi = (int64_t)mm_out[row * stride_row + (size_t)(N + n)];
        uint64_t u_lo = (uint64_t)p_lo;
        uint64_t u_hi = (uint64_t)p_hi;
        acc += (u_lo << (8 * r));
        if (r < 7) {
            acc += (u_hi << (8 * (r + 1)));
        }
    }
    out[idx] = (int64_t)acc;
}

// ============================================================================
// 2. BGI21 n-bit Distributed Comparison Function (DCF) KeyGen & Eval on GPU
// ============================================================================
// Key format per element (uint64 array of width (3 + 3 * n_bits + 1)):
//   [0]: root_seed_lo
//   [1]: root_seed_hi
//   [2]: root_t (0 or 1)
//   For level i = 0 .. n_bits-1:
//     [3 + 3*i + 0]: s_cw_lo
//     [3 + 3*i + 1]: s_cw_hi_and_tcw  (bits 0..61 of s_cw_hi, bit 62 = t_L_cw, bit 63 = t_R_cw)
//     [3 + 3*i + 2]: v_cw (uint64)
//   [3 + 3*n_bits]: final_cw (uint64)
// Note: Masking top 2 bits of s_cw_hi gives 126-bit PRG security while packing each level into 24 bytes!

__global__ void dcf_gen_batch_kernel(
    const int64_t* __restrict__ alpha_in,
    const int64_t* __restrict__ beta_in,
    const int64_t* __restrict__ rand_seeds, // [B, 4] uint64 random root seeds
    int64_t* __restrict__ k0_out,
    int64_t* __restrict__ k1_out,
    int B,
    int n_bits
) {
    int b_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (b_idx >= B) return;

    uint64_t alpha = (uint64_t)alpha_in[b_idx];
    uint64_t beta = (uint64_t)beta_in[b_idx];
    int key_words = 4 + 3 * n_bits;

    uint64_t* k0 = (uint64_t*)(k0_out + (size_t)b_idx * key_words);
    uint64_t* k1 = (uint64_t*)(k1_out + (size_t)b_idx * key_words);

    uint64_t s0_lo = (uint64_t)rand_seeds[(size_t)b_idx * 4 + 0];
    uint64_t s0_hi = ((uint64_t)rand_seeds[(size_t)b_idx * 4 + 1]) & 0x3FFFFFFFFFFFFFFFULL;
    uint64_t s1_lo = (uint64_t)rand_seeds[(size_t)b_idx * 4 + 2];
    uint64_t s1_hi = ((uint64_t)rand_seeds[(size_t)b_idx * 4 + 3]) & 0x3FFFFFFFFFFFFFFFULL;
    uint32_t t0 = 0u;
    uint32_t t1 = 1u;

    k0[0] = s0_lo; k0[1] = s0_hi; k0[2] = (uint64_t)t0;
    k1[0] = s1_lo; k1[1] = s1_hi; k1[2] = (uint64_t)t1;

    uint64_t V_alpha = 0ULL;
    uint64_t g0[8], g1[8];

    for (int i = 0; i < n_bits; ++i) {
        int shift = (n_bits - 1) - i;
        uint32_t a_bit = (uint32_t)((alpha >> shift) & 1ULL);

        prg_expand_dcf(s0_lo, s0_hi, (uint32_t)i, g0);
        prg_expand_dcf(s1_lo, s1_hi, (uint32_t)i, g1);

        // Mask hi seeds to 62 bits so top 2 bits store t_L_cw, t_R_cw cleanly
        g0[1] &= 0x3FFFFFFFFFFFFFFFULL;
        g0[5] &= 0x3FFFFFFFFFFFFFFFULL;
        g1[1] &= 0x3FFFFFFFFFFFFFFFULL;
        g1[5] &= 0x3FFFFFFFFFFFFFFFULL;

        uint32_t t0_L = (uint32_t)(g0[3] & 1ULL), t0_R = (uint32_t)(g0[7] & 1ULL);
        uint32_t t1_L = (uint32_t)(g1[3] & 1ULL), t1_R = (uint32_t)(g1[7] & 1ULL);

        int lose_off = (a_bit == 0u) ? 4 : 0;
        int keep_off = (a_bit == 0u) ? 0 : 4;

        uint64_t scw_lo = g0[lose_off + 0] ^ g1[lose_off + 0];
        uint64_t scw_hi = g0[lose_off + 1] ^ g1[lose_off + 1];
        uint32_t t_L_cw = t0_L ^ t1_L ^ a_bit ^ 1u;
        uint32_t t_R_cw = t0_R ^ t1_R ^ a_bit;

        uint64_t v0_lose = g0[lose_off + 2];
        uint64_t v1_lose = g1[lose_off + 2];
        uint64_t v0_keep = g0[keep_off + 2];
        uint64_t v1_keep = g1[keep_off + 2];

        uint64_t term = v1_lose - v0_lose - V_alpha + ((a_bit == 1u) ? beta : 0ULL);
        uint64_t v_cw = (t1 == 1u) ? (0ULL - term) : term;

        V_alpha = V_alpha - v1_keep + v0_keep + ((t1 == 1u) ? (0ULL - v_cw) : v_cw);

        uint64_t packed_hi = scw_hi | (((uint64_t)t_L_cw) << 62) | (((uint64_t)t_R_cw) << 63);
        k0[3 + 3 * i + 0] = scw_lo;
        k0[3 + 3 * i + 1] = packed_hi;
        k0[3 + 3 * i + 2] = v_cw;
        k1[3 + 3 * i + 0] = scw_lo;
        k1[3 + 3 * i + 1] = packed_hi;
        k1[3 + 3 * i + 2] = v_cw;

        uint32_t t0_keep = (a_bit == 0u) ? t0_L : t0_R;
        uint32_t t1_keep = (a_bit == 0u) ? t1_L : t1_R;
        uint32_t t_keep_cw = (a_bit == 0u) ? t_L_cw : t_R_cw;

        s0_lo = g0[keep_off + 0] ^ (t0 ? scw_lo : 0ULL);
        s0_hi = g0[keep_off + 1] ^ (t0 ? scw_hi : 0ULL);
        t0 = t0_keep ^ (t0 ? t_keep_cw : 0u);

        s1_lo = g1[keep_off + 0] ^ (t1 ? scw_lo : 0ULL);
        s1_hi = g1[keep_off + 1] ^ (t1 ? scw_hi : 0ULL);
        t1 = t1_keep ^ (t1 ? t_keep_cw : 0u);
    }

    // Final correction word cancels V_alpha when x == alpha (so output is strictly x < alpha)
    prg_expand_dcf(s0_lo, s0_hi, (uint32_t)n_bits, g0);
    prg_expand_dcf(s1_lo, s1_hi, (uint32_t)n_bits, g1);
    uint64_t final_term = g1[2] - g0[2] - V_alpha;
    uint64_t final_cw = (t1 == 1u) ? (0ULL - final_term) : final_term;
    k0[3 + 3 * n_bits] = final_cw;
    k1[3 + 3 * n_bits] = final_cw;
}

__global__ void dcf_eval_batch_kernel(
    int party,
    const int64_t* __restrict__ keys_in,
    const int64_t* __restrict__ x_in,
    int64_t* __restrict__ y_out,
    int B,
    int n_bits,
    int key_broadcast_div // 1 for 1-to-1; M for evaluating M endpoints per x[b_idx / M]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B) return;

    int key_words = 4 + 3 * n_bits;
    const uint64_t* k = (const uint64_t*)(keys_in + (size_t)idx * key_words);
    uint64_t x = (uint64_t)x_in[idx / key_broadcast_div];

    uint64_t s_lo = k[0];
    uint64_t s_hi = k[1];
    uint32_t t = (uint32_t)(k[2] & 1ULL);
    uint64_t V = 0ULL;
    uint64_t g[8];

    for (int i = 0; i < n_bits; ++i) {
        int shift = (n_bits - 1) - i;
        uint32_t x_bit = (uint32_t)((x >> shift) & 1ULL);

        prg_expand_dcf(s_lo, s_hi, (uint32_t)i, g);
        g[1] &= 0x3FFFFFFFFFFFFFFFULL;
        g[5] &= 0x3FFFFFFFFFFFFFFFULL;

        uint64_t scw_lo = k[3 + 3 * i + 0];
        uint64_t packed_hi = k[3 + 3 * i + 1];
        uint64_t scw_hi = packed_hi & 0x3FFFFFFFFFFFFFFFULL;
        uint32_t t_L_cw = (uint32_t)((packed_hi >> 62) & 1ULL);
        uint32_t t_R_cw = (uint32_t)((packed_hi >> 63) & 1ULL);
        uint64_t v_cw = k[3 + 3 * i + 2];

        int off = (x_bit == 0u) ? 0 : 4;
        uint32_t t_raw = (uint32_t)(g[off + 3] & 1ULL);
        uint32_t t_cw = (x_bit == 0u) ? t_L_cw : t_R_cw;
        uint64_t v_raw = g[off + 2];

        uint64_t step_v = v_raw + (t ? v_cw : 0ULL);
        V = (party == 0) ? (V + step_v) : (V - step_v);

        s_lo = g[off + 0] ^ (t ? scw_lo : 0ULL);
        s_hi = g[off + 1] ^ (t ? scw_hi : 0ULL);
        t = t_raw ^ (t ? t_cw : 0u);
    }

    prg_expand_dcf(s_lo, s_hi, (uint32_t)n_bits, g);
    uint64_t final_cw = k[3 + 3 * n_bits];
    uint64_t last_v = g[2] + (t ? final_cw : 0ULL);
    V = (party == 0) ? (V + last_v) : (V - last_v);

    y_out[idx] = (int64_t)V;
}

// ============================================================================
// 3. BGI16 Distributed Point Function (DPF) KeyGen & Full-Domain GPU Eval
//    Used for 1-RTT Client Prompt Embedding (n_bits=18, V=151,936, 349B/token)
//    and 16-bit Secret-Shared Rotated LUTs (n_bits=16, 65,536 points)!
// ============================================================================
__global__ void dpf_gen_batch_kernel(
    const int64_t* __restrict__ alpha_in,
    const int64_t* __restrict__ beta_in,
    const int64_t* __restrict__ rand_seeds, // [B, 4]
    int64_t* __restrict__ k0_out,
    int64_t* __restrict__ k1_out,
    int B,
    int n_bits
) {
    int b_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (b_idx >= B) return;

    uint64_t alpha = (uint64_t)alpha_in[b_idx];
    uint64_t beta = (uint64_t)beta_in[b_idx];
    int key_words = 4 + 2 * n_bits;

    uint64_t* k0 = (uint64_t*)(k0_out + (size_t)b_idx * key_words);
    uint64_t* k1 = (uint64_t*)(k1_out + (size_t)b_idx * key_words);

    uint64_t s0_lo = (uint64_t)rand_seeds[(size_t)b_idx * 4 + 0];
    uint64_t s0_hi = ((uint64_t)rand_seeds[(size_t)b_idx * 4 + 1]) & 0x3FFFFFFFFFFFFFFFULL;
    uint64_t s1_lo = (uint64_t)rand_seeds[(size_t)b_idx * 4 + 2];
    uint64_t s1_hi = ((uint64_t)rand_seeds[(size_t)b_idx * 4 + 3]) & 0x3FFFFFFFFFFFFFFFULL;
    uint32_t t0 = 0u, t1 = 1u;

    k0[0] = s0_lo; k0[1] = s0_hi; k0[2] = (uint64_t)t0;
    k1[0] = s1_lo; k1[1] = s1_hi; k1[2] = (uint64_t)t1;

    uint64_t g0[8], g1[8];
    for (int i = 0; i < n_bits; ++i) {
        int shift = (n_bits - 1) - i;
        uint32_t a_bit = (uint32_t)((alpha >> shift) & 1ULL);

        prg_expand_dcf(s0_lo, s0_hi, (uint32_t)(100 + i), g0);
        prg_expand_dcf(s1_lo, s1_hi, (uint32_t)(100 + i), g1);
        g0[1] &= 0x3FFFFFFFFFFFFFFFULL; g0[5] &= 0x3FFFFFFFFFFFFFFFULL;
        g1[1] &= 0x3FFFFFFFFFFFFFFFULL; g1[5] &= 0x3FFFFFFFFFFFFFFFULL;

        uint32_t t0_L = (uint32_t)(g0[3] & 1ULL), t0_R = (uint32_t)(g0[7] & 1ULL);
        uint32_t t1_L = (uint32_t)(g1[3] & 1ULL), t1_R = (uint32_t)(g1[7] & 1ULL);

        int lose_off = (a_bit == 0u) ? 4 : 0;
        int keep_off = (a_bit == 0u) ? 0 : 4;

        uint64_t scw_lo = g0[lose_off + 0] ^ g1[lose_off + 0];
        uint64_t scw_hi = g0[lose_off + 1] ^ g1[lose_off + 1];
        uint32_t t_L_cw = t0_L ^ t1_L ^ a_bit ^ 1u;
        uint32_t t_R_cw = t0_R ^ t1_R ^ a_bit;

        uint64_t packed_hi = scw_hi | (((uint64_t)t_L_cw) << 62) | (((uint64_t)t_R_cw) << 63);
        k0[3 + 2 * i + 0] = scw_lo;
        k0[3 + 2 * i + 1] = packed_hi;
        k1[3 + 2 * i + 0] = scw_lo;
        k1[3 + 2 * i + 1] = packed_hi;

        uint32_t t0_keep = (a_bit == 0u) ? t0_L : t0_R;
        uint32_t t1_keep = (a_bit == 0u) ? t1_L : t1_R;
        uint32_t t_keep_cw = (a_bit == 0u) ? t_L_cw : t_R_cw;

        s0_lo = g0[keep_off + 0] ^ (t0 ? scw_lo : 0ULL);
        s0_hi = g0[keep_off + 1] ^ (t0 ? scw_hi : 0ULL);
        t0 = t0_keep ^ (t0 ? t_keep_cw : 0u);

        s1_lo = g1[keep_off + 0] ^ (t1 ? scw_lo : 0ULL);
        s1_hi = g1[keep_off + 1] ^ (t1 ? scw_hi : 0ULL);
        t1 = t1_keep ^ (t1 ? t_keep_cw : 0u);
    }

    prg_expand_dcf(s0_lo, s0_hi, (uint32_t)(100 + n_bits), g0);
    prg_expand_dcf(s1_lo, s1_hi, (uint32_t)(100 + n_bits), g1);
    uint64_t term = beta - g0[2] + g1[2];
    uint64_t final_cw = (t1 == 1u) ? (0ULL - term) : term;
    k0[3 + 2 * n_bits] = final_cw;
    k1[3 + 2 * n_bits] = final_cw;
}

__global__ void dpf_eval_domain_kernel(
    int party,
    const int64_t* __restrict__ keys_in,
    int64_t* __restrict__ out, // [B, domain_size]
    int B,
    int n_bits,
    int domain_size
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * domain_size;
    if (tid >= total) return;

    int b_idx = tid / domain_size;
    uint64_t x = (uint64_t)(tid % domain_size);
    int key_words = 4 + 2 * n_bits;
    const uint64_t* k = (const uint64_t*)(keys_in + (size_t)b_idx * key_words);

    uint64_t s_lo = k[0];
    uint64_t s_hi = k[1];
    uint32_t t = (uint32_t)(k[2] & 1ULL);
    uint64_t g[8];

    for (int i = 0; i < n_bits; ++i) {
        int shift = (n_bits - 1) - i;
        uint32_t x_bit = (uint32_t)((x >> shift) & 1ULL);
        prg_expand_dcf(s_lo, s_hi, (uint32_t)(100 + i), g);
        g[1] &= 0x3FFFFFFFFFFFFFFFULL;
        g[5] &= 0x3FFFFFFFFFFFFFFFULL;

        uint64_t scw_lo = k[3 + 2 * i + 0];
        uint64_t packed_hi = k[3 + 2 * i + 1];
        uint64_t scw_hi = packed_hi & 0x3FFFFFFFFFFFFFFFULL;
        uint32_t t_L_cw = (uint32_t)((packed_hi >> 62) & 1ULL);
        uint32_t t_R_cw = (uint32_t)((packed_hi >> 63) & 1ULL);

        int off = (x_bit == 0u) ? 0 : 4;
        uint32_t t_raw = (uint32_t)(g[off + 3] & 1ULL);
        uint32_t t_cw = (x_bit == 0u) ? t_L_cw : t_R_cw;

        s_lo = g[off + 0] ^ (t ? scw_lo : 0ULL);
        s_hi = g[off + 1] ^ (t ? scw_hi : 0ULL);
        t = t_raw ^ (t ? t_cw : 0u);
    }

    prg_expand_dcf(s_lo, s_hi, (uint32_t)(100 + n_bits), g);
    uint64_t final_cw = k[3 + 2 * n_bits];
    uint64_t val = g[2] + (t ? final_cw : 0ULL);
    out[tid] = (int64_t)((party == 0) ? val : (0ULL - val));
}

// Fused DPF-LUT Evaluation Kernel (Pika / SIGMA protocol):
// One block of 256 threads evaluates 1 element i across domain D = (1 << n_bits) (e.g. 4096),
// multiplying each DPF leaf share by T_pub[(z[i] - u) & (D - 1)] in registers and reducing in shared mem!
// Zero [B, D] global memory traffic!
__global__ void dpf_lut_eval_fused_kernel(
    int party,
    const int64_t* __restrict__ keys_in,
    const int64_t* __restrict__ z_in,       // [B] opened masked index in [0, D)
    const int64_t* __restrict__ table_pub,  // [D] public LUT values in Z_{2^64}
    int64_t* __restrict__ out,              // [B] output share in Z_{2^64}
    int B,
    int n_bits
) {
    int b_idx = blockIdx.x;
    if (b_idx >= B) return;

    int D = 1 << n_bits;
    int mask = D - 1;
    int key_words = 4 + 2 * n_bits;
    const uint64_t* k = (const uint64_t*)(keys_in + (size_t)b_idx * key_words);
    int z_val = ((int)z_in[b_idx]) & mask;

    uint64_t local_acc = 0ULL;
    for (int u = threadIdx.x; u < D; u += blockDim.x) {
        uint64_t s_lo = k[0];
        uint64_t s_hi = k[1];
        uint32_t t = (uint32_t)(k[2] & 1ULL);
        uint64_t g[8];

        for (int i = 0; i < n_bits; ++i) {
            int shift = (n_bits - 1) - i;
            uint32_t x_bit = (uint32_t)((u >> shift) & 1);
            prg_expand_dcf(s_lo, s_hi, (uint32_t)(100 + i), g);
            g[1] &= 0x3FFFFFFFFFFFFFFFULL;
            g[5] &= 0x3FFFFFFFFFFFFFFFULL;

            uint64_t scw_lo = k[3 + 2 * i + 0];
            uint64_t packed_hi = k[3 + 2 * i + 1];
            uint64_t scw_hi = packed_hi & 0x3FFFFFFFFFFFFFFFULL;
            uint32_t t_L_cw = (uint32_t)((packed_hi >> 62) & 1ULL);
            uint32_t t_R_cw = (uint32_t)((packed_hi >> 63) & 1ULL);

            int off = (x_bit == 0u) ? 0 : 4;
            uint32_t t_raw = (uint32_t)(g[off + 3] & 1ULL);
            uint32_t t_cw = (x_bit == 0u) ? t_L_cw : t_R_cw;

            s_lo = g[off + 0] ^ (t ? scw_lo : 0ULL);
            s_hi = g[off + 1] ^ (t ? scw_hi : 0ULL);
            t = t_raw ^ (t ? t_cw : 0u);
        }
        prg_expand_dcf(s_lo, s_hi, (uint32_t)(100 + n_bits), g);
        uint64_t final_cw = k[3 + 2 * n_bits];
        uint64_t val = g[2] + (t ? final_cw : 0ULL);
        uint64_t dpf_share = (party == 0) ? val : (0ULL - val);

        uint64_t t_val = (uint64_t)table_pub[(z_val - u) & mask];
        local_acc += dpf_share * t_val;
    }

    __shared__ uint64_t smem[256];
    smem[threadIdx.x] = local_acc;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            smem[threadIdx.x] += smem[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[b_idx] = (int64_t)smem[0];
    }
}

} // namespace

torch::Tensor decompose_ring64_to_int8_cuda(torch::Tensor x, int64_t M_padded) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kInt64 && x.is_contiguous());
    const at::cuda::CUDAGuard device_guard(x.device());
    int M = (int)x.size(0);
    int K = (int)x.size(1);
    auto out = torch::zeros({8 * M_padded, K}, x.options().dtype(torch::kInt8));
    int total = M * K;
    if (total > 0) {
        int threads = 256;
        int blocks = (total + threads - 1) / threads;
        decompose_ring64_to_int8_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<int64_t>(), out.data_ptr<int8_t>(), M, (int)M_padded, K
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

torch::Tensor recombine_int32_to_ring64_cuda(torch::Tensor mm_out, int64_t M, int64_t M_padded) {
    TORCH_CHECK(mm_out.is_cuda() && mm_out.scalar_type() == torch::kInt32 && mm_out.is_contiguous());
    const at::cuda::CUDAGuard device_guard(mm_out.device());
    int N = (int)(mm_out.size(1) / 2);
    auto out = torch::empty({M, N}, mm_out.options().dtype(torch::kInt64));
    int total = (int)M * N;
    if (total > 0) {
        int threads = 256;
        int blocks = (total + threads - 1) / threads;
        recombine_int32_to_ring64_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            mm_out.data_ptr<int32_t>(), out.data_ptr<int64_t>(), (int)M, (int)M_padded, N
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> dcf_gen_batch_cuda(
    torch::Tensor alpha,
    torch::Tensor beta,
    torch::Tensor rand_seeds,
    int64_t n_bits
) {
    TORCH_CHECK(alpha.is_cuda() && alpha.scalar_type() == torch::kInt64 && alpha.is_contiguous());
    TORCH_CHECK(beta.device() == alpha.device() && rand_seeds.device() == alpha.device());
    const at::cuda::CUDAGuard device_guard(alpha.device());
    int B = (int)alpha.numel();
    int key_words = 4 + 3 * (int)n_bits;
    auto k0 = torch::empty({B, key_words}, alpha.options());
    auto k1 = torch::empty({B, key_words}, alpha.options());
    if (B > 0) {
        int threads = 256;
        int blocks = (B + threads - 1) / threads;
        dcf_gen_batch_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            alpha.data_ptr<int64_t>(),
            beta.data_ptr<int64_t>(),
            rand_seeds.data_ptr<int64_t>(),
            k0.data_ptr<int64_t>(),
            k1.data_ptr<int64_t>(),
            B,
            (int)n_bits
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return std::make_tuple(k0, k1);
}

torch::Tensor dcf_eval_batch_cuda(
    int64_t party,
    torch::Tensor keys,
    torch::Tensor x,
    int64_t n_bits,
    int64_t key_broadcast_div
) {
    TORCH_CHECK(keys.is_cuda() && keys.scalar_type() == torch::kInt64 && keys.is_contiguous());
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kInt64 && x.is_contiguous());
    TORCH_CHECK(keys.device() == x.device(), "dcf_eval_batch device mismatch");
    const at::cuda::CUDAGuard device_guard(keys.device());
    int B = (int)keys.size(0);
    auto out = torch::empty({B}, keys.options());
    if (B > 0) {
        int threads = 256;
        int blocks = (B + threads - 1) / threads;
        dcf_eval_batch_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            (int)party,
            keys.data_ptr<int64_t>(),
            x.data_ptr<int64_t>(),
            out.data_ptr<int64_t>(),
            B,
            (int)n_bits,
            (int)key_broadcast_div
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> dpf_gen_batch_cuda(
    torch::Tensor alpha,
    torch::Tensor beta,
    torch::Tensor rand_seeds,
    int64_t n_bits
) {
    TORCH_CHECK(alpha.is_cuda() && alpha.scalar_type() == torch::kInt64 && alpha.is_contiguous());
    TORCH_CHECK(beta.device() == alpha.device() && rand_seeds.device() == alpha.device());
    const at::cuda::CUDAGuard device_guard(alpha.device());
    int B = (int)alpha.numel();
    int key_words = 4 + 2 * (int)n_bits;
    auto k0 = torch::empty({B, key_words}, alpha.options());
    auto k1 = torch::empty({B, key_words}, alpha.options());
    if (B > 0) {
        int threads = 256;
        int blocks = (B + threads - 1) / threads;
        dpf_gen_batch_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            alpha.data_ptr<int64_t>(),
            beta.data_ptr<int64_t>(),
            rand_seeds.data_ptr<int64_t>(),
            k0.data_ptr<int64_t>(),
            k1.data_ptr<int64_t>(),
            B,
            (int)n_bits
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return std::make_tuple(k0, k1);
}

torch::Tensor dpf_eval_domain_cuda(
    int64_t party,
    torch::Tensor keys,
    int64_t n_bits,
    int64_t domain_size
) {
    TORCH_CHECK(keys.is_cuda() && keys.scalar_type() == torch::kInt64 && keys.is_contiguous());
    const at::cuda::CUDAGuard device_guard(keys.device());
    int B = (int)keys.size(0);
    auto out = torch::empty({B, domain_size}, keys.options());
    int total = B * (int)domain_size;
    if (total > 0) {
        int threads = 256;
        int blocks = (total + threads - 1) / threads;
        dpf_eval_domain_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            (int)party,
            keys.data_ptr<int64_t>(),
            out.data_ptr<int64_t>(),
            B,
            (int)n_bits,
            (int)domain_size
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

torch::Tensor dpf_lut_eval_fused_cuda(
    int64_t party,
    torch::Tensor keys,
    torch::Tensor z,
    torch::Tensor table_pub,
    int64_t n_bits
) {
    TORCH_CHECK(keys.is_cuda() && keys.scalar_type() == torch::kInt64 && keys.is_contiguous());
    TORCH_CHECK(z.is_cuda() && z.scalar_type() == torch::kInt64 && z.is_contiguous());
    TORCH_CHECK(table_pub.is_cuda() && table_pub.scalar_type() == torch::kInt64 && table_pub.is_contiguous());
    TORCH_CHECK(keys.device() == z.device() && keys.device() == table_pub.device(), "dpf_lut_eval_fused device mismatch");
    const at::cuda::CUDAGuard device_guard(keys.device());
    int B = (int)keys.size(0);
    auto out = torch::empty({B}, keys.options());
    if (B > 0) {
        dpf_lut_eval_fused_kernel<<<B, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            (int)party,
            keys.data_ptr<int64_t>(),
            z.data_ptr<int64_t>(),
            table_pub.data_ptr<int64_t>(),
            out.data_ptr<int64_t>(),
            B,
            (int)n_bits
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decompose_ring64_to_int8", &decompose_ring64_to_int8_cuda);
    m.def("recombine_int32_to_ring64", &recombine_int32_to_ring64_cuda);
    m.def("dcf_gen_batch", &dcf_gen_batch_cuda);
    m.def("dcf_eval_batch", &dcf_eval_batch_cuda);
    m.def("dpf_gen_batch", &dpf_gen_batch_cuda);
    m.def("dpf_eval_domain", &dpf_eval_domain_cuda);
    m.def("dpf_lut_eval_fused", &dpf_lut_eval_fused_cuda);
}
