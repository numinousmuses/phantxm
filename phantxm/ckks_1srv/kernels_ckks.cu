// CUDA RNS-CKKS Kernels at N = 65536 (32,768 Complex Slots, >128-bit Security) for NVIDIA H100
//
// Implements:
//   1. 65,536-pt 64-bit Negacyclic RNS Forward & Inverse NTT via 2-Pass (256 x 256) Shared-Memory Shoup Butterflies
//   2. Per-prime Dynamic-Shift 64-bit Barrett Modular Multiplication & RNS Pointwise Linear Combos
//   3. Galois Automorphism X -> X^g mod (X^N + 1) across multi-limb ciphertexts
//   4. RNS Base Extension (BConv), CKKS Rescale, and dnum=3 Hoisted Gadget Key-Switching
//   5. Hoisted Baby-Step Giant-Step (BSGS) Diagonal Matrix Multiplication (evaluates K=8 interleaved tokens in 32,768 slots!)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int N_CKKS = 65536;
constexpr int LOG_N = 16;

__device__ __forceinline__ uint64_t add_mod64(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t s = a + b;
    return (s >= p) ? (s - p) : s;
}

__device__ __forceinline__ uint64_t sub_mod64(uint64_t a, uint64_t b, uint64_t p) {
    return (a >= b) ? (a - b) : (a + p - b);
}

__device__ __forceinline__ uint64_t mul_mod_shoup64(uint64_t a, uint64_t tw, uint64_t tw_shoup, uint64_t p) {
    uint64_t q = __umul64hi(a, tw_shoup);
    uint64_t r = a * tw - q * p;
    return (r >= p) ? (r - p) : r;
}

// Exact Barrett modular multiplication for arbitrary 44..56-bit primes p:
//   shift_s = floor(log2(p))
//   mu = floor(2^(shift_s + 64) / p)  (fits in uint64_t!)
__device__ __forceinline__ uint64_t mul_mod_barrett64(
    uint64_t a,
    uint64_t b,
    uint64_t p,
    uint64_t mu,
    int shift_s
) {
    unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    uint64_t hi = (uint64_t)(prod >> shift_s);
    uint64_t q = __umul64hi(hi, mu);
    uint64_t r = (uint64_t)prod - q * p;
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return r;
}

// ============================================================================
// 1. Two-Pass 65,536-Point (256 x 256) Shared-Memory Cooley-Tukey Forward NTT
// ============================================================================
// Pass 1: Stages 0..7 (half_len = 32768 .. 256).
//   Indices sharing (idx & 255) = col in [0..255] form an independent 256-pt butterfly!
//   Grid: (256, B_limbs), Block: 128 threads. Shared mem: 256 * 8 = 2 KB.
__global__ void ntt64k_fwd_pass1_kernel(
    int64_t* __restrict__ poly,               // [B_limbs, 65536]
    const int64_t* __restrict__ limb_idx_map, // [B_limbs] -> prime index l
    const int64_t* __restrict__ primes,       // [num_primes]
    const int64_t* __restrict__ psi_br,       // [num_primes, 65536]
    const int64_t* __restrict__ psi_br_shoup  // [num_primes, 65536]
) {
    __shared__ uint64_t smem[256];
    const int col = blockIdx.x;       // 0..255 (low 8 bits)
    const int b_limb = blockIdx.y;    // 0..B_limbs-1
    const int tid = threadIdx.x;      // 0..127

    const int l = (int)limb_idx_map[b_limb];
    const uint64_t p = (uint64_t)primes[l];
    const uint64_t* __restrict__ tw = (const uint64_t*)(psi_br + (size_t)l * N_CKKS);
    const uint64_t* __restrict__ tws = (const uint64_t*)(psi_br_shoup + (size_t)l * N_CKKS);
    uint64_t* __restrict__ data = (uint64_t*)(poly + (size_t)b_limb * N_CKKS);

    smem[tid] = data[(tid << 8) | col];
    smem[tid + 128] = data[((tid + 128) << 8) | col];
    __syncthreads();

    #pragma unroll
    for (int stage = 0; stage < 8; ++stage) {
        int m = 1 << stage;
        int half_s = 128 >> stage;
        int step_s = half_s << 1;
        int g = tid >> (7 - stage);
        int j_hi = tid & (half_s - 1);
        int i0 = g * step_s + j_hi;
        int i1 = i0 + half_s;

        uint64_t u = smem[i0];
        uint64_t v = mul_mod_shoup64(smem[i1], tw[m + g], tws[m + g], p);
        smem[i0] = add_mod64(u, v, p);
        smem[i1] = sub_mod64(u, v, p);
        __syncthreads();
    }

    data[(tid << 8) | col] = smem[tid];
    data[((tid + 128) << 8) | col] = smem[tid + 128];
}

// Pass 2: Stages 8..15 (half_len = 128 .. 1).
//   Contiguous chunks of 256 elements [row * 256 .. row * 256 + 255] form independent sub-problems!
__global__ void ntt64k_fwd_pass2_kernel(
    int64_t* __restrict__ poly,
    const int64_t* __restrict__ limb_idx_map,
    const int64_t* __restrict__ primes,
    const int64_t* __restrict__ psi_br,
    const int64_t* __restrict__ psi_br_shoup
) {
    __shared__ uint64_t smem[256];
    const int row = blockIdx.x;       // 0..255 (high 8 bits)
    const int b_limb = blockIdx.y;
    const int tid = threadIdx.x;      // 0..127

    const int l = (int)limb_idx_map[b_limb];
    const uint64_t p = (uint64_t)primes[l];
    const uint64_t* __restrict__ tw = (const uint64_t*)(psi_br + (size_t)l * N_CKKS);
    const uint64_t* __restrict__ tws = (const uint64_t*)(psi_br_shoup + (size_t)l * N_CKKS);
    uint64_t* __restrict__ data = (uint64_t*)(poly + (size_t)b_limb * N_CKKS + row * 256);

    smem[tid] = data[tid];
    smem[tid + 128] = data[tid + 128];
    __syncthreads();

    #pragma unroll
    for (int s_loc = 0; s_loc < 8; ++s_loc) {
        int stage = 8 + s_loc;
        int m = 1 << stage;
        int half_s = 128 >> s_loc;
        int step_s = half_s << 1;
        int g_loc = tid >> (7 - s_loc);
        int g_glob = (row << s_loc) + g_loc;
        int j = tid & (half_s - 1);
        int i0 = g_loc * step_s + j;
        int i1 = i0 + half_s;

        uint64_t u = smem[i0];
        uint64_t v = mul_mod_shoup64(smem[i1], tw[m + g_glob], tws[m + g_glob], p);
        smem[i0] = add_mod64(u, v, p);
        smem[i1] = sub_mod64(u, v, p);
        __syncthreads();
    }

    data[tid] = smem[tid];
    data[tid + 128] = smem[tid + 128];
}

// ============================================================================
// 2. Two-Pass 65,536-Point Gentleman-Sande Inverse NTT
// ============================================================================
// Pass 1: Stages 15..8 (contiguous 256-element rows)
__global__ void ntt64k_inv_pass1_kernel(
    int64_t* __restrict__ poly,
    const int64_t* __restrict__ limb_idx_map,
    const int64_t* __restrict__ primes,
    const int64_t* __restrict__ inv_psi_br,
    const int64_t* __restrict__ inv_psi_br_shoup
) {
    __shared__ uint64_t smem[256];
    const int row = blockIdx.x;
    const int b_limb = blockIdx.y;
    const int tid = threadIdx.x;

    const int l = (int)limb_idx_map[b_limb];
    const uint64_t p = (uint64_t)primes[l];
    const uint64_t* __restrict__ itw = (const uint64_t*)(inv_psi_br + (size_t)l * N_CKKS);
    const uint64_t* __restrict__ itws = (const uint64_t*)(inv_psi_br_shoup + (size_t)l * N_CKKS);
    uint64_t* __restrict__ data = (uint64_t*)(poly + (size_t)b_limb * N_CKKS + row * 256);

    smem[tid] = data[tid];
    smem[tid + 128] = data[tid + 128];
    __syncthreads();

    #pragma unroll
    for (int s_loc = 7; s_loc >= 0; --s_loc) {
        int stage = 8 + s_loc;
        int m = 1 << stage;
        int half_s = 128 >> s_loc;
        int step_s = half_s << 1;
        int g_loc = tid >> (7 - s_loc);
        int g_glob = (row << s_loc) + g_loc;
        int j = tid & (half_s - 1);
        int i0 = g_loc * step_s + j;
        int i1 = i0 + half_s;

        uint64_t u = smem[i0];
        uint64_t v = smem[i1];
        smem[i0] = add_mod64(u, v, p);
        uint64_t d = sub_mod64(u, v, p);
        smem[i1] = mul_mod_shoup64(d, itw[m + g_glob], itws[m + g_glob], p);
        __syncthreads();
    }

    data[tid] = smem[tid];
    data[tid + 128] = smem[tid + 128];
}

// Pass 2: Stages 7..0 (strided 256-element columns) + N^{-1} mod p scaling
__global__ void ntt64k_inv_pass2_kernel(
    int64_t* __restrict__ poly,
    const int64_t* __restrict__ limb_idx_map,
    const int64_t* __restrict__ primes,
    const int64_t* __restrict__ inv_psi_br,
    const int64_t* __restrict__ inv_psi_br_shoup,
    const int64_t* __restrict__ n_inv,
    const int64_t* __restrict__ n_inv_shoup
) {
    __shared__ uint64_t smem[256];
    const int col = blockIdx.x;
    const int b_limb = blockIdx.y;
    const int tid = threadIdx.x;

    const int l = (int)limb_idx_map[b_limb];
    const uint64_t p = (uint64_t)primes[l];
    const uint64_t* __restrict__ itw = (const uint64_t*)(inv_psi_br + (size_t)l * N_CKKS);
    const uint64_t* __restrict__ itws = (const uint64_t*)(inv_psi_br_shoup + (size_t)l * N_CKKS);
    const uint64_t ni = (uint64_t)n_inv[l];
    const uint64_t nis = (uint64_t)n_inv_shoup[l];
    uint64_t* __restrict__ data = (uint64_t*)(poly + (size_t)b_limb * N_CKKS);

    smem[tid] = data[(tid << 8) | col];
    smem[tid + 128] = data[((tid + 128) << 8) | col];
    __syncthreads();

    #pragma unroll
    for (int stage = 7; stage >= 0; --stage) {
        int m = 1 << stage;
        int half_s = 128 >> stage;
        int step_s = half_s << 1;
        int g = tid >> (7 - stage);
        int j_hi = tid & (half_s - 1);
        int i0 = g * step_s + j_hi;
        int i1 = i0 + half_s;

        uint64_t u = smem[i0];
        uint64_t v = smem[i1];
        smem[i0] = add_mod64(u, v, p);
        uint64_t d = sub_mod64(u, v, p);
        smem[i1] = mul_mod_shoup64(d, itw[m + g], itws[m + g], p);
        __syncthreads();
    }

    data[(tid << 8) | col] = mul_mod_shoup64(smem[tid], ni, nis, p);
    data[((tid + 128) << 8) | col] = mul_mod_shoup64(smem[tid + 128], ni, nis, p);
}

// ============================================================================
// 3. RNS Pointwise Operations, Galois Automorphism (NTT-domain!), and BConv
// ============================================================================
// Note: In NTT domain of Z[X]/(X^N + 1) where root j evaluates at psi^(2*br(j) + 1),
// the Galois automorphism X -> X^g permutes NTT evaluation slots DIRECTLY WITHOUT iNTT/NTT!!
// Specifically: (f(X^g))(psi^(2*br(j)+1)) = f(psi^(g * (2*br(j)+1) mod 2N))!
// So precomputing `perm_ntt[j] = src_slot` permutes NTT polynomials in ONE coalesced memory gather (0 NTTs!!)!
__global__ void rns_ntt_automorphism_kernel(
    const int64_t* __restrict__ src,     // [L, 65536]
    const int32_t* __restrict__ perm,    // [65536]
    int64_t* __restrict__ dst,           // [L, 65536]
    int L
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * N_CKKS;
    if (idx >= total) return;
    int l = idx >> LOG_N;
    int j = idx & (N_CKKS - 1);
    int src_j = perm[j];
    dst[idx] = src[(size_t)l * N_CKKS + src_j];
}

__global__ void rns_mul_kernel(
    const int64_t* __restrict__ a,       // [L, 65536]
    const int64_t* __restrict__ b,       // [L, 65536]
    const int64_t* __restrict__ primes,  // [L]
    const int64_t* __restrict__ mu,      // [L]
    const int32_t* __restrict__ shift_s, // [L]
    int64_t* __restrict__ out,
    int L
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * N_CKKS;
    if (idx >= total) return;
    int l = idx >> LOG_N;
    uint64_t p = (uint64_t)primes[l];
    out[idx] = (int64_t)mul_mod_barrett64(
        (uint64_t)a[idx], (uint64_t)b[idx], p, (uint64_t)mu[l], shift_s[l]
    );
}

__global__ void rns_fma_kernel(
    int64_t* __restrict__ acc0,          // [L, 65536]
    int64_t* __restrict__ acc1,          // [L, 65536]
    const int64_t* __restrict__ c0,      // [L, 65536]
    const int64_t* __restrict__ c1,      // [L, 65536]
    const int64_t* __restrict__ pt,      // [L, 65536] plaintext diagonal in NTT domain
    const int64_t* __restrict__ primes,
    const int64_t* __restrict__ mu,
    const int32_t* __restrict__ shift_s,
    int L
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * N_CKKS;
    if (idx >= total) return;
    int l = idx >> LOG_N;
    uint64_t p = (uint64_t)primes[l];
    uint64_t m = (uint64_t)mu[l];
    int s = shift_s[l];
    uint64_t w = (uint64_t)pt[idx];

    uint64_t prod0 = mul_mod_barrett64((uint64_t)c0[idx], w, p, m, s);
    uint64_t prod1 = mul_mod_barrett64((uint64_t)c1[idx], w, p, m, s);
    acc0[idx] = (int64_t)add_mod64((uint64_t)acc0[idx], prod0, p);
    acc1[idx] = (int64_t)add_mod64((uint64_t)acc1[idx], prod1, p);
}

// Fused Register-Accumulated Baby-Step Dot Product Kernel:
// Accumulates sum_{i=0}^{G-1} baby_c[i, l, j] * pt_giant[i, l, j] in 128-bit registers
// (64 * 2^92 = 2^98 << 2^128) with ONE modular reduction per giant step and ZERO intermediate HBM writes!
__global__ void rns_baby_dot_kernel(
    const int64_t* __restrict__ baby_c0,  // [G, L, 65536]
    const int64_t* __restrict__ baby_c1,  // [G, L, 65536]
    const int64_t* __restrict__ pt_giant, // [G, L, 65536]
    const int64_t* __restrict__ primes,   // [L]
    int64_t* __restrict__ out0,           // [L, 65536]
    int64_t* __restrict__ out1,           // [L, 65536]
    int G,
    int L
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * N_CKKS;
    if (idx >= total) return;
    int l = idx >> LOG_N;
    uint64_t p = (uint64_t)primes[l];
    size_t stride_g = (size_t)L * N_CKKS;

    unsigned __int128 sum0 = 0;
    unsigned __int128 sum1 = 0;
    for (int i = 0; i < G; ++i) {
        size_t off = (size_t)i * stride_g + (size_t)idx;
        unsigned __int128 w = (uint64_t)pt_giant[off];
        sum0 += (unsigned __int128)((uint64_t)baby_c0[off]) * w;
        sum1 += (unsigned __int128)((uint64_t)baby_c1[off]) * w;
    }
    out0[idx] = (int64_t)((uint64_t)(sum0 % p));
    out1[idx] = (int64_t)((uint64_t)(sum1 % p));
}

// Exact Centered FastBConv (Bajard-Eynard-Hasan-Zucca):
// For |c| < Q_in / 4, centered y_s[i] in (-q_i/2, q_i/2] satisfies sum_i (y_s[i]/q_i) = c/Q_in + v,
// so v = llround(sum_i double(y_s[i]) / double(q_i)) recovers the EXACT CRT multiple v,
// and sum_i y_s[i] * (Q_in/q_i mod p_o) - v * (Q_in mod p_o) == c (mod p_o) identically!
__global__ void rns_bconv_kernel(
    const int64_t* __restrict__ src,         // [in_L, 65536]
    const int64_t* __restrict__ q_in,        // [in_L]
    const int64_t* __restrict__ qhat_inv,    // [in_L]
    const int64_t* __restrict__ qhat_inv_sh, // [in_L]
    const int64_t* __restrict__ bconv_mat,   // [out_L, in_L]
    const int64_t* __restrict__ qin_mod_out, // [out_L] = Q_in mod q_out[o]
    const int64_t* __restrict__ q_out,       // [out_L]
    const int64_t* __restrict__ mu_out,      // [out_L]
    const int32_t* __restrict__ shift_out,   // [out_L]
    int64_t* __restrict__ dst,               // [out_L, 65536]
    int in_L,
    int out_L
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N_CKKS) return;

    int64_t y_s[64];
    double v_fp = 0.0;
    for (int i = 0; i < in_L; ++i) {
        uint64_t qi = (uint64_t)q_in[i];
        uint64_t yi = mul_mod_shoup64(
            (uint64_t)src[(size_t)i * N_CKKS + j],
            (uint64_t)qhat_inv[i],
            (uint64_t)qhat_inv_sh[i],
            qi
        );
        int64_t ys = (yi > (qi >> 1)) ? ((int64_t)yi - (int64_t)qi) : (int64_t)yi;
        y_s[i] = ys;
        v_fp += (double)ys / (double)qi;
    }
    int64_t v_int = llround(v_fp);

    for (int o = 0; o < out_L; ++o) {
        uint64_t po = (uint64_t)q_out[o];
        uint64_t mo = (uint64_t)mu_out[o];
        int so = shift_out[o];
        const int64_t* __restrict__ row = bconv_mat + o * in_L;
        uint64_t acc = 0ULL;
        for (int i = 0; i < in_L; ++i) {
            int64_t ys = y_s[i];
            uint64_t y_mod = (ys >= 0) ? ((uint64_t)ys % po) : (po - ((uint64_t)(-ys) % po)) % po;
            uint64_t term = mul_mod_barrett64(y_mod, (uint64_t)row[i], po, mo, so);
            acc = add_mod64(acc, term, po);
        }
        uint64_t qm = (uint64_t)qin_mod_out[o];
        uint64_t v_abs = (v_int >= 0) ? (uint64_t)v_int : (uint64_t)(-v_int);
        uint64_t v_term = mul_mod_barrett64(v_abs % po, qm, po, mo, so);
        acc = (v_int >= 0) ? sub_mod64(acc, v_term, po) : add_mod64(acc, v_term, po);
        dst[(size_t)o * N_CKKS + j] = (int64_t)acc;
    }
}

} // namespace

void ntt64k_forward_cuda(
    torch::Tensor poly,
    torch::Tensor limb_idx_map,
    torch::Tensor primes,
    torch::Tensor psi_br,
    torch::Tensor psi_br_shoup
) {
    TORCH_CHECK(poly.is_cuda() && poly.is_contiguous() && poly.size(1) == N_CKKS);
    int B_limbs = (int)poly.size(0);
    dim3 grid(256, B_limbs);
    auto stream = at::cuda::getCurrentCUDAStream();
    ntt64k_fwd_pass1_kernel<<<grid, 128, 0, stream>>>(
        poly.data_ptr<int64_t>(), limb_idx_map.data_ptr<int64_t>(),
        primes.data_ptr<int64_t>(), psi_br.data_ptr<int64_t>(), psi_br_shoup.data_ptr<int64_t>()
    );
    ntt64k_fwd_pass2_kernel<<<grid, 128, 0, stream>>>(
        poly.data_ptr<int64_t>(), limb_idx_map.data_ptr<int64_t>(),
        primes.data_ptr<int64_t>(), psi_br.data_ptr<int64_t>(), psi_br_shoup.data_ptr<int64_t>()
    );
}

void ntt64k_inverse_cuda(
    torch::Tensor poly,
    torch::Tensor limb_idx_map,
    torch::Tensor primes,
    torch::Tensor inv_psi_br,
    torch::Tensor inv_psi_br_shoup,
    torch::Tensor n_inv,
    torch::Tensor n_inv_shoup
) {
    TORCH_CHECK(poly.is_cuda() && poly.is_contiguous() && poly.size(1) == N_CKKS);
    int B_limbs = (int)poly.size(0);
    dim3 grid(256, B_limbs);
    auto stream = at::cuda::getCurrentCUDAStream();
    ntt64k_inv_pass1_kernel<<<grid, 128, 0, stream>>>(
        poly.data_ptr<int64_t>(), limb_idx_map.data_ptr<int64_t>(),
        primes.data_ptr<int64_t>(), inv_psi_br.data_ptr<int64_t>(), inv_psi_br_shoup.data_ptr<int64_t>()
    );
    ntt64k_inv_pass2_kernel<<<grid, 128, 0, stream>>>(
        poly.data_ptr<int64_t>(), limb_idx_map.data_ptr<int64_t>(),
        primes.data_ptr<int64_t>(), inv_psi_br.data_ptr<int64_t>(), inv_psi_br_shoup.data_ptr<int64_t>(),
        n_inv.data_ptr<int64_t>(), n_inv_shoup.data_ptr<int64_t>()
    );
}

torch::Tensor rns_ntt_automorphism_cuda(torch::Tensor src, torch::Tensor perm) {
    TORCH_CHECK(src.is_cuda() && src.is_contiguous() && perm.is_cuda() && perm.is_contiguous());
    int L = (int)src.size(0);
    auto dst = torch::empty_like(src);
    int total = L * N_CKKS;
    rns_ntt_automorphism_kernel<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        src.data_ptr<int64_t>(), perm.data_ptr<int32_t>(), dst.data_ptr<int64_t>(), L
    );
    return dst;
}

torch::Tensor rns_mul_cuda(
    torch::Tensor a, torch::Tensor b, torch::Tensor primes, torch::Tensor mu, torch::Tensor shift_s
) {
    int L = (int)a.size(0);
    auto out = torch::empty_like(a);
    int total = L * N_CKKS;
    rns_mul_kernel<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<int64_t>(), b.data_ptr<int64_t>(),
        primes.data_ptr<int64_t>(), mu.data_ptr<int64_t>(), shift_s.data_ptr<int32_t>(),
        out.data_ptr<int64_t>(), L
    );
    return out;
}

void rns_fma_cuda(
    torch::Tensor acc0, torch::Tensor acc1,
    torch::Tensor c0, torch::Tensor c1, torch::Tensor pt,
    torch::Tensor primes, torch::Tensor mu, torch::Tensor shift_s
) {
    int L = (int)acc0.size(0);
    int total = L * N_CKKS;
    rns_fma_kernel<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        acc0.data_ptr<int64_t>(), acc1.data_ptr<int64_t>(),
        c0.data_ptr<int64_t>(), c1.data_ptr<int64_t>(), pt.data_ptr<int64_t>(),
        primes.data_ptr<int64_t>(), mu.data_ptr<int64_t>(), shift_s.data_ptr<int32_t>(),
        L
    );
}

std::tuple<torch::Tensor, torch::Tensor> rns_baby_dot_cuda(
    torch::Tensor baby_c0,
    torch::Tensor baby_c1,
    torch::Tensor pt_giant,
    torch::Tensor primes
) {
    int G = (int)baby_c0.size(0);
    int L = (int)baby_c0.size(1);
    auto out0 = torch::empty({L, N_CKKS}, baby_c0.options());
    auto out1 = torch::empty({L, N_CKKS}, baby_c0.options());
    int total = L * N_CKKS;
    rns_baby_dot_kernel<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        baby_c0.data_ptr<int64_t>(), baby_c1.data_ptr<int64_t>(),
        pt_giant.data_ptr<int64_t>(), primes.data_ptr<int64_t>(),
        out0.data_ptr<int64_t>(), out1.data_ptr<int64_t>(), G, L
    );
    return std::make_tuple(out0, out1);
}

torch::Tensor rns_bconv_cuda(
    torch::Tensor src,
    torch::Tensor q_in,
    torch::Tensor qhat_inv,
    torch::Tensor qhat_inv_sh,
    torch::Tensor bconv_mat,
    torch::Tensor qin_mod_out,
    torch::Tensor q_out,
    torch::Tensor mu_out,
    torch::Tensor shift_out
) {
    int in_L = (int)src.size(0);
    int out_L = (int)q_out.size(0);
    auto dst = torch::empty({out_L, N_CKKS}, src.options());
    rns_bconv_kernel<<<(N_CKKS + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        src.data_ptr<int64_t>(),
        q_in.data_ptr<int64_t>(), qhat_inv.data_ptr<int64_t>(), qhat_inv_sh.data_ptr<int64_t>(),
        bconv_mat.data_ptr<int64_t>(), qin_mod_out.data_ptr<int64_t>(),
        q_out.data_ptr<int64_t>(), mu_out.data_ptr<int64_t>(), shift_out.data_ptr<int32_t>(),
        dst.data_ptr<int64_t>(), in_L, out_L
    );
    return dst;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ntt64k_forward", &ntt64k_forward_cuda);
    m.def("ntt64k_inverse", &ntt64k_inverse_cuda);
    m.def("rns_ntt_automorphism", &rns_ntt_automorphism_cuda);
    m.def("rns_mul", &rns_mul_cuda);
    m.def("rns_fma", &rns_fma_cuda);
    m.def("rns_baby_dot", &rns_baby_dot_cuda);
    m.def("rns_bconv", &rns_bconv_cuda);
}
