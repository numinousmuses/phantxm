#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <string>

namespace {

constexpr int N = 4096;
constexpr int HALF_N = 2048;
constexpr int NUM_Q = 3;
constexpr int NUM_QP = 4;
constexpr int G_BABY = 64;
constexpr int B_GIANT = 32;

constexpr uint32_t T_PRIME = 67084289u;
constexpr uint32_t P_PRIME = 268369921u;
__constant__ uint32_t c_all_primes[4] = {67043329u, 66994177u, 66969601u, 268369921u};
__constant__ uint64_t c_all_mu[4] = {
    275146600696ULL,
    275348469072ULL,
    275449514380ULL,
    68736257792ULL
};
__constant__ uint32_t c_t_mod_q[3] = {40960u, 90112u, 114688u};

__device__ __forceinline__ uint32_t barrett_mod(uint64_t x, uint32_t p, uint64_t mu) {
    uint64_t q = __umul64hi(x, mu);
    uint64_t r = x - q * (uint64_t)p;
    if (r >= (uint64_t)p) r -= (uint64_t)p;
    if (r >= (uint64_t)p) r -= (uint64_t)p;
    return (uint32_t)r;
}

// 32-bit Shoup modular multiply: 3 uint32 instructions, ZERO 64-bit arithmetic!
__device__ __forceinline__ uint32_t mul_mod_shoup(
    uint32_t a, uint32_t tw, uint32_t tw_shoup, uint32_t p
) {
    uint32_t q = __umulhi(a, tw_shoup);
    uint32_t r = a * tw - q * p;
    if (r >= p) r -= p;
    return r;
}

__device__ __forceinline__ uint32_t signed_mod_i32(int32_t v, uint32_t p) {
    int32_t pi = (int32_t)p;
    int32_t r = v % pi;
    return (uint32_t)(r < 0 ? r + pi : r);
}

__device__ __forceinline__ void ntt_forward_smem_shoup(
    uint32_t* smem,
    const uint32_t* __restrict__ psi_br,
    const uint32_t* __restrict__ psi_br_shoup,
    uint32_t p
) {
    const int tid = threadIdx.x;
    // Stages 0..8 (t = 2048 .. 8) in shared memory
    int t = N >> 1;
    int log_t = 11;
    for (int m = 1; m <= 256; m <<= 1, t >>= 1, --log_t) {
        const int mask = t - 1;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int b = tid + iter * 512;
            int i = b >> log_t;
            int j = b & mask;
            int idx = (i << (log_t + 1)) + j;
            uint32_t tw = psi_br[m + i];
            uint32_t tws = psi_br_shoup[m + i];
            uint32_t u = smem[idx];
            uint32_t w = mul_mod_shoup(smem[idx + t], tw, tws, p);
            uint32_t s = u + w;
            if (s >= p) s -= p;
            uint32_t d = (u >= w) ? (u - w) : (u + p - w);
            smem[idx] = s;
            smem[idx + t] = d;
        }
        __syncthreads();
    }
    // Last 3 stages (m=512 t=4, m=1024 t=2, m=2048 t=1) 100% IN REGISTERS (ZERO __syncthreads()!)
    const int base8 = tid << 3;
    uint32_t r[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) r[k] = smem[base8 + k];

    // Stage m = 512, t = 4 (block i = tid)
    {
        uint32_t tw = psi_br[512 + tid];
        uint32_t tws = psi_br_shoup[512 + tid];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u = r[j];
            uint32_t w = mul_mod_shoup(r[j + 4], tw, tws, p);
            uint32_t s = u + w; if (s >= p) s -= p;
            uint32_t d = (u >= w) ? (u - w) : (u + p - w);
            r[j] = s; r[j + 4] = d;
        }
    }
    // Stage m = 1024, t = 2 (blocks 2*tid, 2*tid+1)
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        uint32_t tw = psi_br[1024 + (tid << 1) + sub];
        uint32_t tws = psi_br_shoup[1024 + (tid << 1) + sub];
        int o = sub << 2;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t u = r[o + j];
            uint32_t w = mul_mod_shoup(r[o + j + 2], tw, tws, p);
            uint32_t s = u + w; if (s >= p) s -= p;
            uint32_t d = (u >= w) ? (u - w) : (u + p - w);
            r[o + j] = s; r[o + j + 2] = d;
        }
    }
    // Stage m = 2048, t = 1 (blocks 4*tid + 0..3)
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        uint32_t tw = psi_br[2048 + (tid << 2) + sub];
        uint32_t tws = psi_br_shoup[2048 + (tid << 2) + sub];
        int o = sub << 1;
        uint32_t u = r[o];
        uint32_t w = mul_mod_shoup(r[o + 1], tw, tws, p);
        uint32_t s = u + w; if (s >= p) s -= p;
        uint32_t d = (u >= w) ? (u - w) : (u + p - w);
        r[o] = s; r[o + 1] = d;
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) smem[base8 + k] = r[k];
    __syncthreads();
}

__device__ __forceinline__ void ntt_inverse_smem_shoup(
    uint32_t* smem,
    const uint32_t* __restrict__ psi_inv_br,
    const uint32_t* __restrict__ psi_inv_br_shoup,
    uint32_t n_inv,
    uint32_t n_inv_shoup,
    uint32_t p
) {
    const int tid = threadIdx.x;
    // First 3 stages (m=2048 t=1, m=1024 t=2, m=512 t=4) 100% IN REGISTERS (ZERO __syncthreads()!)
    const int base8 = tid << 3;
    uint32_t r[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) r[k] = smem[base8 + k];

    // Stage m = 2048, t = 1
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        uint32_t tw = psi_inv_br[2048 + (tid << 2) + sub];
        uint32_t tws = psi_inv_br_shoup[2048 + (tid << 2) + sub];
        int o = sub << 1;
        uint32_t u = r[o];
        uint32_t w = r[o + 1];
        uint32_t s = u + w; if (s >= p) s -= p;
        uint32_t d = (u >= w) ? (u - w) : (u + p - w);
        r[o] = s; r[o + 1] = mul_mod_shoup(d, tw, tws, p);
    }
    // Stage m = 1024, t = 2
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        uint32_t tw = psi_inv_br[1024 + (tid << 1) + sub];
        uint32_t tws = psi_inv_br_shoup[1024 + (tid << 1) + sub];
        int o = sub << 2;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t u = r[o + j];
            uint32_t w = r[o + j + 2];
            uint32_t s = u + w; if (s >= p) s -= p;
            uint32_t d = (u >= w) ? (u - w) : (u + p - w);
            r[o + j] = s; r[o + j + 2] = mul_mod_shoup(d, tw, tws, p);
        }
    }
    // Stage m = 512, t = 4
    {
        uint32_t tw = psi_inv_br[512 + tid];
        uint32_t tws = psi_inv_br_shoup[512 + tid];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u = r[j];
            uint32_t w = r[j + 4];
            uint32_t s = u + w; if (s >= p) s -= p;
            uint32_t d = (u >= w) ? (u - w) : (u + p - w);
            r[j] = s; r[j + 4] = mul_mod_shoup(d, tw, tws, p);
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) smem[base8 + k] = r[k];
    __syncthreads();

    // Remaining 9 stages (m = 256 .. 1, t = 8 .. 2048)
    int t = 8;
    int log_t = 3;
    for (int m = 256; m >= 1; m >>= 1, t <<= 1, ++log_t) {
        const int mask = t - 1;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int b = tid + iter * 512;
            int i = b >> log_t;
            int j = b & mask;
            int idx = (i << (log_t + 1)) + j;
            uint32_t tw = psi_inv_br[m + i];
            uint32_t tws = psi_inv_br_shoup[m + i];
            uint32_t u = smem[idx];
            uint32_t w = smem[idx + t];
            uint32_t s = u + w;
            if (s >= p) s -= p;
            uint32_t d = (u >= w) ? (u - w) : (u + p - w);
            smem[idx] = s;
            smem[idx + t] = mul_mod_shoup(d, tw, tws, p);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int idx = tid + iter * 512;
        smem[idx] = mul_mod_shoup(smem[idx], n_inv, n_inv_shoup, p);
    }
    __syncthreads();
}

// ============================================================================
// Kernel 1: Hoisted RNS Digit Decomposition (Shoup NTT)
// ============================================================================
__global__ void hoist_decompose_kernel(
    const uint32_t* __restrict__ c1,
    uint32_t* __restrict__ d_ntt,
    const uint32_t* __restrict__ psi_br_qp,
    const uint32_t* __restrict__ psi_br_shoup_qp,
    const uint32_t* __restrict__ psi_inv_br_qp,
    const uint32_t* __restrict__ psi_inv_br_shoup_qp,
    const uint32_t* __restrict__ n_inv_qp,
    const uint32_t* __restrict__ n_inv_shoup_qp
) {
    __shared__ uint32_t smem[N];
    __shared__ int32_t smem_centered[N];

    const int b = blockIdx.x;
    const int j = blockIdx.y;
    const int tid = threadIdx.x;

    const uint32_t qj = c_all_primes[j];
    const int half_qj = (int)(qj >> 1);

    const uint32_t* c1_ptr = c1 + ((size_t)b * NUM_Q + j) * N;
    uint32_t* out_same = d_ntt + (((size_t)b * NUM_Q + j) * NUM_QP + j) * N;

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int idx = tid + iter * 512;
        uint32_t v = c1_ptr[idx];
        smem[idx] = v;
        out_same[idx] = v;
    }
    __syncthreads();

    ntt_inverse_smem_shoup(
        smem,
        psi_inv_br_qp + j * N, psi_inv_br_shoup_qp + j * N,
        n_inv_qp[j], n_inv_shoup_qp[j], qj
    );

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int idx = tid + iter * 512;
        int32_t v = (int32_t)smem[idx];
        smem_centered[idx] = (v > half_qj) ? (v - (int32_t)qj) : v;
    }
    __syncthreads();

    for (int l = 0; l < NUM_QP; ++l) {
        if (l == j) continue;
        const uint32_t mod_l = c_all_primes[l];
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int idx = tid + iter * 512;
            smem[idx] = signed_mod_i32(smem_centered[idx], mod_l);
        }
        __syncthreads();
        ntt_forward_smem_shoup(smem, psi_br_qp + l * N, psi_br_shoup_qp + l * N, mod_l);
        uint32_t* out_ptr = d_ntt + (((size_t)b * NUM_Q + j) * NUM_QP + l) * N;
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int idx = tid + iter * 512;
            out_ptr[idx] = smem[idx];
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 2: Single-Hoist Fused Key-Switch + BGV ModDown (Shoup NTT)
// Generates ALL R=127 rotations (63 baby + 64 swap_baby) in ONE launch!
// ============================================================================
__global__ void keyswitch_rotate_fused_kernel(
    const uint32_t* __restrict__ c0,
    const uint32_t* __restrict__ d_ntt,
    const int32_t* __restrict__ key_ids,
    const int32_t* __restrict__ perms,
    const uint32_t* __restrict__ gk_b,
    const uint32_t* __restrict__ gk_a,
    uint32_t* __restrict__ out_c0,
    uint32_t* __restrict__ out_c1,
    const uint32_t* __restrict__ psi_br_qp,
    const uint32_t* __restrict__ psi_br_shoup_qp,
    const uint32_t* __restrict__ psi_inv_br_qp,
    const uint32_t* __restrict__ psi_inv_br_shoup_qp,
    const uint32_t* __restrict__ n_inv_qp,
    const uint32_t* __restrict__ n_inv_shoup_qp,
    uint32_t t_inv_mod_p,
    uint32_t t_inv_mod_p_shoup,
    const uint32_t* __restrict__ p_inv_mod_q,
    const uint32_t* __restrict__ p_inv_mod_q_shoup
) {
    __shared__ uint32_t smem[N];
    __shared__ int32_t smem_delta[N];

    const int b = blockIdx.x;
    const int r = blockIdx.y;
    const int is_c1 = blockIdx.z;
    const int tid = threadIdx.x;
    const int R = gridDim.y;

    const int kid = key_ids[r];
    const int32_t* perm = perms + (size_t)kid * N;
    const uint32_t* gk_poly = (is_c1 ? gk_a : gk_b) + (size_t)kid * (NUM_Q * NUM_QP * N);

    const uint32_t p0 = c_all_primes[3];
    const uint64_t mu_p = c_all_mu[3];
    const int half_p = (int)(p0 >> 1);

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int idx = tid + iter * 512;
        int pidx = perm[idx];
        uint64_t acc = 0;
        #pragma unroll
        for (int j = 0; j < NUM_Q; ++j) {
            uint32_t dv = d_ntt[(((size_t)b * NUM_Q + j) * NUM_QP + 3) * N + pidx];
            uint32_t kv = gk_poly[((size_t)j * NUM_QP + 3) * N + idx];
            acc += (uint64_t)dv * (uint64_t)kv;
        }
        smem[idx] = barrett_mod(acc, p0, mu_p);
    }
    __syncthreads();

    ntt_inverse_smem_shoup(
        smem,
        psi_inv_br_qp + 3 * N, psi_inv_br_shoup_qp + 3 * N,
        n_inv_qp[3], n_inv_shoup_qp[3], p0
    );

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int idx = tid + iter * 512;
        uint32_t up = smem[idx];
        uint32_t neg_up = (up == 0) ? 0u : (p0 - up);
        uint32_t dmod = mul_mod_shoup(neg_up, t_inv_mod_p, t_inv_mod_p_shoup, p0);
        int32_t dc = ((int32_t)dmod > half_p) ? ((int32_t)dmod - (int32_t)p0) : (int32_t)dmod;
        smem_delta[idx] = dc;
    }
    __syncthreads();

    uint32_t* out_base = (is_c1 ? out_c1 : out_c0) + (((size_t)b * R + r) * NUM_Q) * N;
    const uint32_t* c0_base = c0 + ((size_t)b * NUM_Q) * N;

    for (int l = 0; l < NUM_Q; ++l) {
        const uint32_t ql = c_all_primes[l];
        const uint64_t mu_l = c_all_mu[l];
        const uint32_t t_mod_ql = c_t_mod_q[l];
        const uint32_t p_inv_ql = p_inv_mod_q[l];
        const uint32_t p_inv_ql_s = p_inv_mod_q_shoup[l];

        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int idx = tid + iter * 512;
            smem[idx] = signed_mod_i32(smem_delta[idx], ql);
        }
        __syncthreads();
        ntt_forward_smem_shoup(smem, psi_br_qp + l * N, psi_br_shoup_qp + l * N, ql);

        uint32_t* out_l = out_base + (size_t)l * N;
        const uint32_t* c0_l = c0_base + (size_t)l * N;

        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int idx = tid + iter * 512;
            int pidx = perm[idx];
            uint64_t acc = 0;
            #pragma unroll
            for (int j = 0; j < NUM_Q; ++j) {
                uint32_t dv = d_ntt[(((size_t)b * NUM_Q + j) * NUM_QP + l) * N + pidx];
                uint32_t kv = gk_poly[((size_t)j * NUM_QP + l) * N + idx];
                acc += (uint64_t)dv * (uint64_t)kv;
            }
            uint32_t ul = barrett_mod(acc, ql, mu_l);
            uint32_t num = barrett_mod((uint64_t)ul + (uint64_t)t_mod_ql * (uint64_t)smem[idx], ql, mu_l);
            uint32_t val = mul_mod_shoup(num, p_inv_ql, p_inv_ql_s, ql);
            if (!is_c1) {
                val += c0_l[pidx];
                if (val >= ql) val -= ql;
            }
            out_l[idx] = val;
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 3: On-the-Fly INT8 Diagonal Lifting -> R_Q NTT Domain (Shoup NTT!)
// ============================================================================
__global__ void lift_int8_diags_to_ntt_kernel(
    const int8_t* __restrict__ diags_int8,
    uint32_t* __restrict__ diags_ntt,
    const int32_t* __restrict__ ntt_to_slot,
    const uint32_t* __restrict__ psi_inv_br_t,
    const uint32_t* __restrict__ psi_inv_br_t_shoup,
    uint32_t n_inv_t,
    uint32_t n_inv_t_shoup,
    const uint32_t* __restrict__ psi_br_qp,
    const uint32_t* __restrict__ psi_br_shoup_qp
) {
    __shared__ uint32_t smem[N];
    __shared__ int32_t smem_c[N];

    const int d = blockIdx.x;
    const int tid = threadIdx.x;
    const int8_t* row = diags_int8 + (size_t)d * N;
    const int32_t half_t = (int32_t)(T_PRIME >> 1);

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int j = tid + iter * 512;
        int32_t v = (int32_t)row[ntt_to_slot[j]];
        smem[j] = (uint32_t)(v < 0 ? v + (int32_t)T_PRIME : v);
    }
    __syncthreads();

    ntt_inverse_smem_shoup(smem, psi_inv_br_t, psi_inv_br_t_shoup, n_inv_t, n_inv_t_shoup, T_PRIME);

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int i = tid + iter * 512;
        int32_t v = (int32_t)smem[i];
        smem_c[i] = (v > half_t) ? (v - (int32_t)T_PRIME) : v;
    }
    __syncthreads();

    uint32_t* out_base = diags_ntt + (size_t)d * (NUM_Q * N);
    for (int l = 0; l < NUM_Q; ++l) {
        const uint32_t ql = c_all_primes[l];
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int i = tid + iter * 512;
            smem[i] = signed_mod_i32(smem_c[i], ql);
        }
        __syncthreads();
        ntt_forward_smem_shoup(smem, psi_br_qp + l * N, psi_br_shoup_qp + l * N, ql);
        uint32_t* out_l = out_base + (size_t)l * N;
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int i = tid + iter * 512;
            out_l[i] = smem[i];
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 3B: Lift INT8 Diagonals -> 80-Bit Packed R_Q NTT (lo: uint64 + hi: uint16)
// Packs 3 x 26-bit limbs (78 bits) into 10 bytes -> 17% less HBM & 17% less bandwidth!
// Fits 100% of ALL 32 layers of Qwen 3.5 4B (61.2 GiB) AND 9B (68.7 GiB) on ONE 80GB H100!
// ============================================================================
__global__ void lift_int8_diags_to_packed80_kernel(
    const int8_t* __restrict__ diags_int8,
    uint64_t* __restrict__ out_lo,        // (D, N) uint64: w0 | (w1<<26) | ((w2&0xFFF)<<52)
    uint16_t* __restrict__ out_hi,        // (D, N) uint16: w2 >> 12
    const int32_t* __restrict__ ntt_to_slot,
    const uint32_t* __restrict__ psi_inv_br_t,
    const uint32_t* __restrict__ psi_inv_br_t_shoup,
    uint32_t n_inv_t,
    uint32_t n_inv_t_shoup,
    const uint32_t* __restrict__ psi_br_qp,
    const uint32_t* __restrict__ psi_br_shoup_qp
) {
    __shared__ uint32_t smem[N];
    __shared__ int32_t smem_c[N];

    const int d = blockIdx.x;
    const int tid = threadIdx.x;
    const int8_t* row = diags_int8 + (size_t)d * N;
    const int32_t half_t = (int32_t)(T_PRIME >> 1);

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int j = tid + iter * 512;
        int32_t v = (int32_t)row[ntt_to_slot[j]];
        smem[j] = (uint32_t)(v < 0 ? v + (int32_t)T_PRIME : v);
    }
    __syncthreads();

    ntt_inverse_smem_shoup(smem, psi_inv_br_t, psi_inv_br_t_shoup, n_inv_t, n_inv_t_shoup, T_PRIME);

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int i = tid + iter * 512;
        int32_t v = (int32_t)smem[i];
        smem_c[i] = (v > half_t) ? (v - (int32_t)T_PRIME) : v;
    }
    __syncthreads();

    uint64_t lo_reg[8];
    uint16_t hi_reg[8];

    // Limb 0
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int i = tid + iter * 512;
        smem[i] = signed_mod_i32(smem_c[i], c_all_primes[0]);
    }
    __syncthreads();
    ntt_forward_smem_shoup(smem, psi_br_qp + 0 * N, psi_br_shoup_qp + 0 * N, c_all_primes[0]);
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        lo_reg[iter] = (uint64_t)smem[tid + iter * 512];
    }
    __syncthreads();

    // Limb 1
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int i = tid + iter * 512;
        smem[i] = signed_mod_i32(smem_c[i], c_all_primes[1]);
    }
    __syncthreads();
    ntt_forward_smem_shoup(smem, psi_br_qp + 1 * N, psi_br_shoup_qp + 1 * N, c_all_primes[1]);
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        lo_reg[iter] |= ((uint64_t)smem[tid + iter * 512] << 26);
    }
    __syncthreads();

    // Limb 2
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int i = tid + iter * 512;
        smem[i] = signed_mod_i32(smem_c[i], c_all_primes[2]);
    }
    __syncthreads();
    ntt_forward_smem_shoup(smem, psi_br_qp + 2 * N, psi_br_shoup_qp + 2 * N, c_all_primes[2]);
    uint64_t* dst_lo = out_lo + (size_t)d * N;
    uint16_t* dst_hi = out_hi + (size_t)d * N;
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int i = tid + iter * 512;
        uint32_t w2 = smem[i];
        lo_reg[iter] |= ((uint64_t)(w2 & 0xFFFu) << 52);
        hi_reg[iter] = (uint16_t)(w2 >> 12);
        dst_lo[i] = lo_reg[iter];
        dst_hi[i] = hi_reg[iter];
    }
}

// ============================================================================
// Kernel 4B: 80-Bit Packed BSGS Pointwise MAC (computes ALL 3 limbs in ONE pass!)
// Grid: (n_out * B_GIANT, N / 256, B_tok) -> 17% less HBM weight traffic!
// ============================================================================
__global__ void bsgs_mac_packed80_kernel(
    const uint64_t* __restrict__ ws_lo,   // (n_out, n_in, 32, 64, N)
    const uint16_t* __restrict__ ws_hi,
    const uint64_t* __restrict__ wc_lo,
    const uint16_t* __restrict__ wc_hi,
    const uint32_t* __restrict__ baby_c0, // (B_tok, n_in, 64, 3, N)
    const uint32_t* __restrict__ baby_c1,
    const uint32_t* __restrict__ swap_c0,
    const uint32_t* __restrict__ swap_c1,
    uint32_t* __restrict__ giant_c0,      // (B_tok, n_out, 32, 3, N)
    uint32_t* __restrict__ giant_c1,
    int B_tok,
    int n_out,
    int n_in
) {
    const int oj = blockIdx.x;
    const int om = oj / B_GIANT;
    const int j = oj % B_GIANT;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int b = blockIdx.z;
    if (idx >= N || b >= B_tok) return;

    const uint32_t q0 = c_all_primes[0], q1 = c_all_primes[1], q2 = c_all_primes[2];
    const uint64_t mu0 = c_all_mu[0], mu1 = c_all_mu[1], mu2 = c_all_mu[2];

    uint64_t a0_0 = 0, a0_1 = 0, a0_2 = 0;
    uint64_t a1_0 = 0, a1_1 = 0, a1_2 = 0;

    const size_t x_stride_k = (size_t)NUM_Q * N;

    for (int ik = 0; ik < n_in; ++ik) {
        const size_t w_base = ((((size_t)om * n_in + ik) * B_GIANT + j) * G_BABY) * N + idx;
        const size_t x_base = (((size_t)b * n_in + ik) * G_BABY) * x_stride_k + idx;

        uint64_t s0_0 = 0, s0_1 = 0, s0_2 = 0;
        uint64_t s1_0 = 0, s1_1 = 0, s1_2 = 0;

        #pragma unroll 4
        for (int k = 0; k < G_BABY; ++k) {
            const size_t w_off = w_base + (size_t)k * N;
            const uint64_t slo = ws_lo[w_off];
            const uint32_t shi = (uint32_t)ws_hi[w_off];
            const uint64_t clo = wc_lo[w_off];
            const uint32_t chi = (uint32_t)wc_hi[w_off];

            const uint64_t ws0 = slo & 0x3FFFFFFULL;
            const uint64_t ws1 = (slo >> 26) & 0x3FFFFFFULL;
            const uint64_t ws2 = (slo >> 52) | ((uint64_t)shi << 12);

            const uint64_t wc0 = clo & 0x3FFFFFFULL;
            const uint64_t wc1 = (clo >> 26) & 0x3FFFFFFULL;
            const uint64_t wc2 = (clo >> 52) | ((uint64_t)chi << 12);

            const size_t x0 = x_base + (size_t)k * x_stride_k;
            const size_t x1 = x0 + N;
            const size_t x2 = x0 + 2 * N;

            s0_0 += ws0 * (uint64_t)baby_c0[x0] + wc0 * (uint64_t)swap_c0[x0];
            s1_0 += ws0 * (uint64_t)baby_c1[x0] + wc0 * (uint64_t)swap_c1[x0];
            s0_1 += ws1 * (uint64_t)baby_c0[x1] + wc1 * (uint64_t)swap_c0[x1];
            s1_1 += ws1 * (uint64_t)baby_c1[x1] + wc1 * (uint64_t)swap_c1[x1];
            s0_2 += ws2 * (uint64_t)baby_c0[x2] + wc2 * (uint64_t)swap_c0[x2];
            s1_2 += ws2 * (uint64_t)baby_c1[x2] + wc2 * (uint64_t)swap_c1[x2];
        }
        a0_0 += barrett_mod(s0_0, q0, mu0); a1_0 += barrett_mod(s1_0, q0, mu0);
        a0_1 += barrett_mod(s0_1, q1, mu1); a1_1 += barrett_mod(s1_1, q1, mu1);
        a0_2 += barrett_mod(s0_2, q2, mu2); a1_2 += barrett_mod(s1_2, q2, mu2);
    }

    const size_t out_base = (((size_t)b * n_out + om) * B_GIANT + j) * (NUM_Q * N) + idx;
    giant_c0[out_base + 0 * N] = barrett_mod(a0_0, q0, mu0);
    giant_c1[out_base + 0 * N] = barrett_mod(a1_0, q0, mu0);
    giant_c0[out_base + 1 * N] = barrett_mod(a0_1, q1, mu1);
    giant_c1[out_base + 1 * N] = barrett_mod(a1_1, q1, mu1);
    giant_c0[out_base + 2 * N] = barrett_mod(a0_2, q2, mu2);
    giant_c1[out_base + 2 * N] = barrett_mod(a1_2, q2, mu2);
}

// ============================================================================
// Kernel 4: BSGS Pointwise MAC (B=1 single-token + Zero-Spill Tiled-4 multi-token)
// ============================================================================
__global__ void bsgs_mac_b1_kernel(
    const uint32_t* __restrict__ w_same_ntt,
    const uint32_t* __restrict__ w_cross_ntt,
    const uint32_t* __restrict__ baby_c0,
    const uint32_t* __restrict__ baby_c1,
    const uint32_t* __restrict__ swap_c0,
    const uint32_t* __restrict__ swap_c1,
    uint32_t* __restrict__ giant_c0,
    uint32_t* __restrict__ giant_c1,
    int n_out,
    int n_in
) {
    const int ojl = blockIdx.x;
    const int l = ojl % NUM_Q;
    const int oj = ojl / NUM_Q;
    const int om = oj / B_GIANT;
    const int j = oj % B_GIANT;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const uint32_t ql = c_all_primes[l];
    const uint64_t mu_l = c_all_mu[l];
    const size_t stride = (size_t)NUM_Q * N;

    uint64_t acc0 = 0, acc1 = 0;
    for (int ik = 0; ik < n_in; ++ik) {
        const size_t w_base = ((((size_t)om * n_in + ik) * B_GIANT + j) * G_BABY) * stride + (size_t)l * N + idx;
        const size_t x_base = ((size_t)ik * G_BABY) * stride + (size_t)l * N + idx;
        uint64_t s0 = 0, s1 = 0;
        #pragma unroll 8
        for (int k = 0; k < G_BABY; ++k) {
            const size_t w_off = w_base + (size_t)k * stride;
            const size_t x_off = x_base + (size_t)k * stride;
            uint64_t ws = (uint64_t)w_same_ntt[w_off];
            uint64_t wc = (uint64_t)w_cross_ntt[w_off];
            s0 += ws * (uint64_t)baby_c0[x_off] + wc * (uint64_t)swap_c0[x_off];
            s1 += ws * (uint64_t)baby_c1[x_off] + wc * (uint64_t)swap_c1[x_off];
        }
        acc0 += barrett_mod(s0, ql, mu_l);
        acc1 += barrett_mod(s1, ql, mu_l);
    }
    const size_t out_off = (((size_t)om * B_GIANT + j) * NUM_Q + l) * N + idx;
    giant_c0[out_off] = barrett_mod(acc0, ql, mu_l);
    giant_c1[out_off] = barrett_mod(acc1, ql, mu_l);
}

__global__ void bsgs_mac_tiled4_kernel(
    const uint32_t* __restrict__ w_same_ntt,
    const uint32_t* __restrict__ w_cross_ntt,
    const uint32_t* __restrict__ baby_c0,
    const uint32_t* __restrict__ baby_c1,
    const uint32_t* __restrict__ swap_c0,
    const uint32_t* __restrict__ swap_c1,
    uint32_t* __restrict__ giant_c0,
    uint32_t* __restrict__ giant_c1,
    int B_tok,
    int n_out,
    int n_in
) {
    const int ojl = blockIdx.x;
    const int l = ojl % NUM_Q;
    const int oj = ojl / NUM_Q;
    const int om = oj / B_GIANT;
    const int j = oj % B_GIANT;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int b0 = blockIdx.z * 4;
    if (idx >= N || b0 >= B_tok) return;

    const int b_cnt = (b0 + 4 <= B_tok) ? 4 : (B_tok - b0);
    const uint32_t ql = c_all_primes[l];
    const uint64_t mu_l = c_all_mu[l];
    const size_t stride_k = (size_t)NUM_Q * N;
    const size_t stride_b = (size_t)n_in * G_BABY * NUM_Q * N;

    uint64_t acc0_0 = 0, acc0_1 = 0, acc0_2 = 0, acc0_3 = 0;
    uint64_t acc1_0 = 0, acc1_1 = 0, acc1_2 = 0, acc1_3 = 0;

    for (int ik = 0; ik < n_in; ++ik) {
        const size_t w_base = ((((size_t)om * n_in + ik) * B_GIANT + j) * G_BABY) * stride_k + (size_t)l * N + idx;
        const size_t x_base0 = (((size_t)b0 * n_in + ik) * G_BABY) * stride_k + (size_t)l * N + idx;

        #pragma unroll 4
        for (int k = 0; k < G_BABY; ++k) {
            const size_t w_off = w_base + (size_t)k * stride_k;
            const uint64_t ws = (uint64_t)w_same_ntt[w_off];
            const uint64_t wc = (uint64_t)w_cross_ntt[w_off];
            const size_t x0 = x_base0 + (size_t)k * stride_k;

            acc0_0 += ws * (uint64_t)baby_c0[x0] + wc * (uint64_t)swap_c0[x0];
            acc1_0 += ws * (uint64_t)baby_c1[x0] + wc * (uint64_t)swap_c1[x0];
            if (b_cnt > 1) {
                const size_t x1 = x0 + stride_b;
                acc0_1 += ws * (uint64_t)baby_c0[x1] + wc * (uint64_t)swap_c0[x1];
                acc1_1 += ws * (uint64_t)baby_c1[x1] + wc * (uint64_t)swap_c1[x1];
            }
            if (b_cnt > 2) {
                const size_t x2 = x0 + 2 * stride_b;
                acc0_2 += ws * (uint64_t)baby_c0[x2] + wc * (uint64_t)swap_c0[x2];
                acc1_2 += ws * (uint64_t)baby_c1[x2] + wc * (uint64_t)swap_c1[x2];
            }
            if (b_cnt > 3) {
                const size_t x3 = x0 + 3 * stride_b;
                acc0_3 += ws * (uint64_t)baby_c0[x3] + wc * (uint64_t)swap_c0[x3];
                acc1_3 += ws * (uint64_t)baby_c1[x3] + wc * (uint64_t)swap_c1[x3];
            }
        }
        acc0_0 = barrett_mod(acc0_0, ql, mu_l);
        acc1_0 = barrett_mod(acc1_0, ql, mu_l);
        if (b_cnt > 1) { acc0_1 = barrett_mod(acc0_1, ql, mu_l); acc1_1 = barrett_mod(acc1_1, ql, mu_l); }
        if (b_cnt > 2) { acc0_2 = barrett_mod(acc0_2, ql, mu_l); acc1_2 = barrett_mod(acc1_2, ql, mu_l); }
        if (b_cnt > 3) { acc0_3 = barrett_mod(acc0_3, ql, mu_l); acc1_3 = barrett_mod(acc1_3, ql, mu_l); }
    }

    const size_t out_stride_b = (size_t)n_out * B_GIANT * NUM_Q * N;
    const size_t out_off0 = ((((size_t)b0 * n_out + om) * B_GIANT + j) * NUM_Q + l) * N + idx;
    giant_c0[out_off0] = (uint32_t)acc0_0;
    giant_c1[out_off0] = (uint32_t)acc1_0;
    if (b_cnt > 1) { giant_c0[out_off0 + out_stride_b] = (uint32_t)acc0_1; giant_c1[out_off0 + out_stride_b] = (uint32_t)acc1_1; }
    if (b_cnt > 2) { giant_c0[out_off0 + 2 * out_stride_b] = (uint32_t)acc0_2; giant_c1[out_off0 + 2 * out_stride_b] = (uint32_t)acc1_2; }
    if (b_cnt > 3) { giant_c0[out_off0 + 3 * out_stride_b] = (uint32_t)acc0_3; giant_c1[out_off0 + 3 * out_stride_b] = (uint32_t)acc1_3; }
}

// ============================================================================
// Kernel 5A: 100%-SM-Occupancy Giant-Step KeySwitch Accumulator in R_{QP}
// Grid: (B_out * NUM_QP, N / 256, 2) -> >= 128 blocks even at B_out = 1!
// Outputs:
//   t0_qp, t1_qp: (B_out, 4, N) uint32  (sum of all R=31 giant KS products in R_{QP})
//   c0_rot_sum:   (B_out, 3, N) uint32  (j0_c0 + sum_{r=0..30} rest_c0[r][perm_r])
// ============================================================================
__global__ void giant_ks_accumulate_qp_kernel(
    const uint32_t* __restrict__ j0_c0,
    const uint32_t* __restrict__ rest_c0,   // (B_out, R, 3, N)
    const uint32_t* __restrict__ d_rest,    // (B_out, R, 3, 4, N)
    const int32_t* __restrict__ key_ids,    // (R,)
    const int32_t* __restrict__ perms,      // (K_tot, N)
    const uint32_t* __restrict__ gk_b,      // (K_tot, 3, 4, N)
    const uint32_t* __restrict__ gk_a,      // (K_tot, 3, 4, N)
    uint32_t* __restrict__ t0_qp,           // (B_out, 4, N)
    uint32_t* __restrict__ t1_qp,           // (B_out, 4, N)
    uint32_t* __restrict__ c0_rot_sum,      // (B_out, 3, N)
    int R
) {
    const int bol = blockIdx.x;
    const int l = bol % NUM_QP;
    const int bo = bol / NUM_QP;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int is_c1 = blockIdx.z;
    if (idx >= N) return;

    const uint32_t mod_l = c_all_primes[l];
    const uint64_t mu_l = c_all_mu[l];
    const uint32_t* gk_table = is_c1 ? gk_a : gk_b;
    const uint32_t* d_bo = d_rest + (size_t)bo * R * (NUM_Q * NUM_QP * N);

    uint64_t sum_u = 0;
    uint64_t sum_c0 = 0;
    const bool do_c0 = (!is_c1 && l < NUM_Q);
    const uint32_t* rest_c0_bo = do_c0 ? (rest_c0 + (size_t)bo * R * (NUM_Q * N)) : nullptr;

    for (int r = 0; r < R; ++r) {
        const int kid = key_ids[r];
        const int pidx = perms[(size_t)kid * N + idx];
        const uint32_t* gk_r = gk_table + (size_t)kid * (NUM_Q * NUM_QP * N);
        const uint32_t* d_r = d_bo + (size_t)r * (NUM_Q * NUM_QP * N);

        uint64_t acc = 0;
        #pragma unroll
        for (int j = 0; j < NUM_Q; ++j) {
            uint32_t dv = d_r[((size_t)j * NUM_QP + l) * N + pidx];
            uint32_t kv = gk_r[((size_t)j * NUM_QP + l) * N + idx];
            acc += (uint64_t)dv * (uint64_t)kv;
        }
        sum_u += barrett_mod(acc, mod_l, mu_l);
        if (do_c0) {
            sum_c0 += rest_c0_bo[((size_t)r * NUM_Q + l) * N + pidx];
        }
    }

    const size_t out_off = ((size_t)bo * NUM_QP + l) * N + idx;
    (is_c1 ? t1_qp : t0_qp)[out_off] = barrett_mod(sum_u, mod_l, mu_l);
    if (do_c0) {
        const size_t c0_off = ((size_t)bo * NUM_Q + l) * N + idx;
        c0_rot_sum[c0_off] = barrett_mod(sum_c0 + (uint64_t)j0_c0[c0_off], mod_l, mu_l);
    }
}

// ============================================================================
// Kernel 5B: Single Shoup-NTT ModDown + Add Base (ONLY 4 NTTs per output CT!)
// Grid: (B_out, 2) blocks x 512 threads
// ============================================================================
__global__ void moddown_add_kernel(
    const uint32_t* __restrict__ t0_qp,       // (B_out, 4, N)
    const uint32_t* __restrict__ t1_qp,       // (B_out, 4, N)
    const uint32_t* __restrict__ c0_rot_sum,  // (B_out, 3, N)
    const uint32_t* __restrict__ j0_c1,       // (B_out, 3, N)
    uint32_t* __restrict__ y_c0,              // (B_out, 3, N)
    uint32_t* __restrict__ y_c1,              // (B_out, 3, N)
    const uint32_t* __restrict__ psi_br_qp,
    const uint32_t* __restrict__ psi_br_shoup_qp,
    const uint32_t* __restrict__ psi_inv_br_qp,
    const uint32_t* __restrict__ psi_inv_br_shoup_qp,
    const uint32_t* __restrict__ n_inv_qp,
    const uint32_t* __restrict__ n_inv_shoup_qp,
    uint32_t t_inv_mod_p,
    uint32_t t_inv_mod_p_shoup,
    const uint32_t* __restrict__ p_inv_mod_q,
    const uint32_t* __restrict__ p_inv_mod_q_shoup
) {
    __shared__ uint32_t smem[N];
    __shared__ int32_t smem_delta[N];

    const int bo = blockIdx.x;
    const int is_c1 = blockIdx.y;
    const int tid = threadIdx.x;

    const uint32_t* u_qp = (is_c1 ? t1_qp : t0_qp) + (size_t)bo * (NUM_QP * N);
    const uint32_t* base_add = (is_c1 ? j0_c1 : c0_rot_sum) + (size_t)bo * (NUM_Q * N);
    uint32_t* y_out = (is_c1 ? y_c1 : y_c0) + (size_t)bo * (NUM_Q * N);

    const uint32_t p0 = c_all_primes[3];
    const int half_p = (int)(p0 >> 1);

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int idx = tid + iter * 512;
        smem[idx] = u_qp[3 * N + idx];
    }
    __syncthreads();

    ntt_inverse_smem_shoup(
        smem,
        psi_inv_br_qp + 3 * N, psi_inv_br_shoup_qp + 3 * N,
        n_inv_qp[3], n_inv_shoup_qp[3], p0
    );

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int idx = tid + iter * 512;
        uint32_t up = smem[idx];
        uint32_t neg_up = (up == 0) ? 0u : (p0 - up);
        uint32_t dmod = mul_mod_shoup(neg_up, t_inv_mod_p, t_inv_mod_p_shoup, p0);
        int32_t dc = ((int32_t)dmod > half_p) ? ((int32_t)dmod - (int32_t)p0) : (int32_t)dmod;
        smem_delta[idx] = dc;
    }
    __syncthreads();

    for (int l = 0; l < NUM_Q; ++l) {
        const uint32_t ql = c_all_primes[l];
        const uint64_t mu_l = c_all_mu[l];
        const uint32_t t_mod_ql = c_t_mod_q[l];
        const uint32_t p_inv_ql = p_inv_mod_q[l];
        const uint32_t p_inv_ql_s = p_inv_mod_q_shoup[l];

        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int idx = tid + iter * 512;
            smem[idx] = signed_mod_i32(smem_delta[idx], ql);
        }
        __syncthreads();
        ntt_forward_smem_shoup(smem, psi_br_qp + l * N, psi_br_shoup_qp + l * N, ql);

        const uint32_t* u_l = u_qp + (size_t)l * N;
        const uint32_t* b_l = base_add + (size_t)l * N;
        uint32_t* y_l = y_out + (size_t)l * N;

        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int idx = tid + iter * 512;
            uint32_t num = barrett_mod((uint64_t)u_l[idx] + (uint64_t)t_mod_ql * (uint64_t)smem[idx], ql, mu_l);
            uint32_t ks = mul_mod_shoup(num, p_inv_ql, p_inv_ql_s, ql);
            uint32_t total = ks + b_l[idx];
            if (total >= ql) total -= ql;
            y_l[idx] = total;
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 6: Fast GPU Diagonal Extraction from INT8 Weight Matrix W (M, K)
// ============================================================================
__global__ void extract_bsgs_diags_kernel(
    const int8_t* __restrict__ W,
    int8_t* __restrict__ same_diags,
    int8_t* __restrict__ cross_diags,
    int M, int K, int n_out, int n_in
) {
    const int d_idx = blockIdx.x;
    const int i_slot = blockIdx.y * blockDim.x + threadIdx.x;
    if (i_slot >= N) return;

    const int k = d_idx % G_BABY;
    int rem = d_idx / G_BABY;
    const int j = rem % B_GIANT;
    rem /= B_GIANT;
    const int ik = rem % n_in;
    const int om = rem / n_in;

    const int half = (i_slot >= HALF_N) ? 1 : 0;
    const int i = i_slot - half * HALF_N;
    const int r_loc = (i - j * G_BABY + HALF_N) & (HALF_N - 1);
    const int c_loc = (i + k) & (HALF_N - 1);

    const int r_same = om * N + half * HALF_N + r_loc;
    const int c_same = ik * N + half * HALF_N + c_loc;
    const int c_cross = ik * N + (1 - half) * HALF_N + c_loc;

    const size_t out_off = (size_t)d_idx * N + i_slot;
    same_diags[out_off] = (r_same < M && c_same < K) ? W[(size_t)r_same * K + c_same] : 0;
    cross_diags[out_off] = (r_same < M && c_cross < K) ? W[(size_t)r_same * K + c_cross] : 0;
}

// ============================================================================
// Kernel 7: GPU-Side RFC-8439 ChaCha20 Seed Expansion (0.004 ms/ct, 0 CPU work!)
// Input:  seeds (B_ct, 32) uint8
// Output: c1    (B_ct, 3, N) uint32 (NTT domain mod q0, q1, q2)
// Grid:   (B_ct, 3, 512 / 64 = 8) blocks x 64 threads (1 thread = 1 ChaCha20 block = 8 coeffs!)
// ============================================================================
__device__ __forceinline__ uint32_t rotl32(uint32_t x, int n) {
    return (x << n) | (x >> (32 - n));
}

__device__ __forceinline__ void chacha_qr(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
    a += b; d ^= a; d = rotl32(d, 16);
    c += d; b ^= c; b = rotl32(b, 12);
    a += b; d ^= a; d = rotl32(d, 8);
    c += d; b ^= c; b = rotl32(b, 7);
}

__global__ void expand_seeds_chacha20_q_kernel(
    const uint8_t* __restrict__ seeds, // (B_ct, 32)
    uint32_t* __restrict__ out_c1      // (B_ct, 3, N)
) {
    const int b = blockIdx.x;
    const int l = blockIdx.y;
    const int blk_in_limb = blockIdx.z * blockDim.x + threadIdx.x; // 0 .. 511
    if (blk_in_limb >= (N / 8)) return;

    const uint32_t ctr = (uint32_t)(l * (N / 8) + blk_in_limb);
    const uint8_t* sd = seeds + (size_t)b * 32;
    uint32_t key[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int o = i * 4;
        key[i] = (uint32_t)sd[o] | ((uint32_t)sd[o + 1] << 8)
               | ((uint32_t)sd[o + 2] << 16) | ((uint32_t)sd[o + 3] << 24);
    }

    uint32_t init[16] = {
        0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
        key[0], key[1], key[2], key[3],
        key[4], key[5], key[6], key[7],
        ctr, 0u, 0u, 0u
    };
    uint32_t s[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = init[i];

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        chacha_qr(s[0], s[4], s[8],  s[12]);
        chacha_qr(s[1], s[5], s[9],  s[13]);
        chacha_qr(s[2], s[6], s[10], s[14]);
        chacha_qr(s[3], s[7], s[11], s[15]);
        chacha_qr(s[0], s[5], s[10], s[15]);
        chacha_qr(s[1], s[6], s[11], s[12]);
        chacha_qr(s[2], s[7], s[8],  s[13]);
        chacha_qr(s[3], s[4], s[9],  s[14]);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) s[i] += init[i];

    const uint32_t ql = c_all_primes[l];
    const uint64_t mu_l = c_all_mu[l];
    uint32_t* dst = out_c1 + ((size_t)b * NUM_Q + l) * N + blk_in_limb * 8;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        uint64_t v64 = (uint64_t)s[2 * w] | ((uint64_t)s[2 * w + 1] << 32);
        dst[w] = barrett_mod(v64, ql, mu_l);
    }
}

// ============================================================================
// Kernel 8: GPU-Accelerated Client RNS-BGV Encrypt & Decrypt (Shoup NTT, ~0.02 ms/ct!)
// Uses identical primes, CBD noise (eta=20), and RFC-8439 ChaCha20 as CPU Rust!
// ============================================================================
// ----------------------------------------------------------------------------
// Secret sampling (spec and NumPy reference: phantxm/crypto/sampling.py).
// Errors and public seeds are ChaCha20 keystream under 32-byte keys the client
// reads from the OS. State word 12 is the block counter, word 13 is zero,
// word 14 is the stream index (the ciphertext) and word 15 is the domain tag.
// The noise key is a separate OS draw from anything the server is sent.
// ----------------------------------------------------------------------------
struct ChaChaKey { uint32_t w[8]; };
constexpr uint32_t DOMAIN_ENCRYPT_ERROR = 0x50485802u;
constexpr uint32_t DOMAIN_PUBLIC_SEED = 0x50485804u;

__device__ void chacha20_block_words_dev(
    const uint32_t key[8], uint32_t counter, uint32_t index, uint32_t domain, uint32_t out[16]
) {
    uint32_t init[16] = {
        0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
        key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
        counter, 0u, index, domain
    };
    uint32_t s[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = init[i];
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        chacha_qr(s[0], s[4], s[8], s[12]);  chacha_qr(s[1], s[5], s[9], s[13]);
        chacha_qr(s[2], s[6], s[10], s[14]); chacha_qr(s[3], s[7], s[11], s[15]);
        chacha_qr(s[0], s[5], s[10], s[15]); chacha_qr(s[1], s[6], s[11], s[12]);
        chacha_qr(s[2], s[7], s[8], s[13]);  chacha_qr(s[3], s[4], s[9], s[14]);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = s[i] + init[i];
}

// Centered binomial error, eta = 20: popcount of 20 bits minus popcount of 20 bits.
__device__ __forceinline__ int32_t cbd20(uint32_t a, uint32_t b) {
    return __popc(a & 0xFFFFFu) - __popc(b & 0xFFFFFu);
}

ChaChaKey chacha_key_from_bytes(const pybind11::bytes& py_key, const char* what) {
    const std::string raw = static_cast<std::string>(py_key);
    TORCH_CHECK(raw.size() == 32, what, " must be exactly 32 bytes from the OS CSPRNG, got ", raw.size());
    ChaChaKey key;
    std::memcpy(key.w, raw.data(), 32);  // little-endian words, as on every CUDA host
    return key;
}

__global__ void bgv_encrypt_batch_kernel(
    const uint32_t* __restrict__ s_ntt_q,   // (3, N)
    const int32_t* __restrict__ slots,      // (B_ct, N) signed int32
    const uint32_t* __restrict__ c1,        // (B_ct, 3, N) expanded from seeds via ChaCha20
    uint32_t* __restrict__ out_c0,          // (B_ct, 3, N)
    const int32_t* __restrict__ ntt_to_slot,
    const uint32_t* __restrict__ psi_inv_br_t,
    const uint32_t* __restrict__ psi_inv_br_t_shoup,
    uint32_t n_inv_t,
    uint32_t n_inv_t_shoup,
    const uint32_t* __restrict__ psi_br_qp,
    const uint32_t* __restrict__ psi_br_shoup_qp,
    ChaChaKey noise_key
) {
    __shared__ uint32_t smem[N];
    __shared__ int32_t smem_m[N];
    __shared__ int32_t smem_e[N];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int32_t half_t = (int32_t)(T_PRIME >> 1);
    const int32_t* row = slots + (size_t)b * N;

    // 1. Slot-encode -> iNTT_t -> center m into [-T/2, T/2], and sample CBD(eta=20) noise e
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int j = tid + iter * 512;
        int32_t v = row[ntt_to_slot[j]];
        smem[j] = signed_mod_i32(v, T_PRIME);
    }
    __syncthreads();

    ntt_inverse_smem_shoup(smem, psi_inv_br_t, psi_inv_br_t_shoup, n_inv_t, n_inv_t_shoup, T_PRIME);

    // This thread owns block tid of the DOMAIN_ENCRYPT_ERROR stream of noise_key at index b,
    // which covers its eight coefficients tid + 512 * iter.
    uint32_t noise_words[16];
    chacha20_block_words_dev(noise_key.w, (uint32_t)tid, (uint32_t)b, DOMAIN_ENCRYPT_ERROR, noise_words);
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int i = tid + iter * 512;
        int32_t v = (int32_t)smem[i];
        smem_m[i] = (v > half_t) ? (v - (int32_t)T_PRIME) : v;
        smem_e[i] = cbd20(noise_words[2 * iter], noise_words[2 * iter + 1]);
    }
    __syncthreads();

    // 2. For each q-limb l in {0, 1, 2}: NTT(m), NTT(e), combine c0 = -c1*s + m + t*e mod q_l
    for (int l = 0; l < NUM_Q; ++l) {
        const uint32_t ql = c_all_primes[l];
        const uint64_t mu_l = c_all_mu[l];
        const uint32_t t_mod_ql = c_t_mod_q[l];
        uint32_t* c0_l = out_c0 + ((size_t)b * NUM_Q + l) * N;
        const uint32_t* c1_l = c1 + ((size_t)b * NUM_Q + l) * N;
        const uint32_t* s_l = s_ntt_q + (size_t)l * N;

        // NTT(m) -> temporarily store in c0_l
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int i = tid + iter * 512;
            smem[i] = signed_mod_i32(smem_m[i], ql);
        }
        __syncthreads();
        ntt_forward_smem_shoup(smem, psi_br_qp + l * N, psi_br_shoup_qp + l * N, ql);
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int i = tid + iter * 512;
            c0_l[i] = smem[i];
        }
        __syncthreads();

        // NTT(e) -> combine in-place
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int i = tid + iter * 512;
            smem[i] = signed_mod_i32(smem_e[i], ql);
        }
        __syncthreads();
        ntt_forward_smem_shoup(smem, psi_br_qp + l * N, psi_br_shoup_qp + l * N, ql);

        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int i = tid + iter * 512;
            uint32_t as_prod = barrett_mod((uint64_t)c1_l[i] * (uint64_t)s_l[i], ql, mu_l);
            uint32_t neg_as = (as_prod == 0u) ? 0u : (ql - as_prod);
            uint32_t te = barrett_mod((uint64_t)t_mod_ql * (uint64_t)smem[i], ql, mu_l);
            uint32_t val = neg_as + c0_l[i];
            if (val >= ql) val -= ql;
            val += te;
            if (val >= ql) val -= ql;
            c0_l[i] = val;
        }
        __syncthreads();
    }
}

__global__ void bgv_decrypt_batch_kernel(
    const uint32_t* __restrict__ s_ntt_q,   // (3, N)
    const uint32_t* __restrict__ c0,        // (B_ct, 3, N)
    const uint32_t* __restrict__ c1,        // (B_ct, 3, N)
    int32_t* __restrict__ out_slots,        // (B_ct, N) signed int32
    const int32_t* __restrict__ slot_to_ntt,
    const uint32_t* __restrict__ psi_br_t,
    const uint32_t* __restrict__ psi_br_t_shoup,
    const uint32_t* __restrict__ psi_inv_br_qp,
    const uint32_t* __restrict__ psi_inv_br_shoup_qp,
    const uint32_t* __restrict__ n_inv_qp,
    const uint32_t* __restrict__ n_inv_shoup_qp,
    const uint32_t* __restrict__ q_hat_inv_q,
    const uint32_t* __restrict__ q_hat_inv_q_shoup,
    const uint32_t* __restrict__ q_hat_mod_t,
    uint32_t q_mod_t
) {
    __shared__ uint32_t smem_v[3][N];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;

    // 1. v_l = iNTT_{q_l}(c0[l] + c1[l]*s[l]) for l = 0, 1, 2
    for (int l = 0; l < NUM_Q; ++l) {
        const uint32_t ql = c_all_primes[l];
        const uint64_t mu_l = c_all_mu[l];
        const uint32_t* c0_l = c0 + ((size_t)b * NUM_Q + l) * N;
        const uint32_t* c1_l = c1 + ((size_t)b * NUM_Q + l) * N;
        const uint32_t* s_l = s_ntt_q + (size_t)l * N;

        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int i = tid + iter * 512;
            smem_v[l][i] = barrett_mod((uint64_t)c0_l[i] + (uint64_t)c1_l[i] * (uint64_t)s_l[i], ql, mu_l);
        }
        __syncthreads();
        ntt_inverse_smem_shoup(
            smem_v[l],
            psi_inv_br_qp + l * N, psi_inv_br_shoup_qp + l * N,
            n_inv_qp[l], n_inv_shoup_qp[l], ql
        );
    }

    // 2. Exact RNS CRT mod T -> store into smem_v[0]
    const double inv_q0 = 1.0 / (double)c_all_primes[0];
    const double inv_q1 = 1.0 / (double)c_all_primes[1];
    const double inv_q2 = 1.0 / (double)c_all_primes[2];
    const uint64_t mu_t = 274978603018ULL;
    const int64_t t_i64 = (int64_t)T_PRIME;
    const int64_t qmt_i64 = (int64_t)q_mod_t;

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int i = tid + iter * 512;
        uint32_t y0 = mul_mod_shoup(smem_v[0][i], q_hat_inv_q[0], q_hat_inv_q_shoup[0], c_all_primes[0]);
        uint32_t y1 = mul_mod_shoup(smem_v[1][i], q_hat_inv_q[1], q_hat_inv_q_shoup[1], c_all_primes[1]);
        uint32_t y2 = mul_mod_shoup(smem_v[2][i], q_hat_inv_q[2], q_hat_inv_q_shoup[2], c_all_primes[2]);
        double k_f = (double)y0 * inv_q0 + (double)y1 * inv_q1 + (double)y2 * inv_q2;
        int64_t k = llrint(k_f);
        uint64_t sum_t = (uint64_t)y0 * (uint64_t)q_hat_mod_t[0]
                       + (uint64_t)y1 * (uint64_t)q_hat_mod_t[1]
                       + (uint64_t)y2 * (uint64_t)q_hat_mod_t[2];
        int64_t acc_t = (int64_t)barrett_mod(sum_t, T_PRIME, mu_t);
        int64_t r = acc_t - k * qmt_i64;
        while (r < 0) r += t_i64;
        while (r >= t_i64) r -= t_i64;
        smem_v[0][i] = (uint32_t)r;
    }
    __syncthreads();

    // 3. Forward NTT_t -> unpack signed SIMD slots
    ntt_forward_smem_shoup(smem_v[0], psi_br_t, psi_br_t_shoup, T_PRIME);

    const int32_t half_t = (int32_t)(T_PRIME >> 1);
    int32_t* dst = out_slots + (size_t)b * N;
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int k = tid + iter * 512;
        int32_t v = (int32_t)smem_v[0][slot_to_ntt[k]];
        dst[k] = (v > half_t) ? (v - (int32_t)T_PRIME) : v;
    }
}

// ============================================================================
// Kernel 9: Half-Ring Zero-Swap BSGS Diagonal Extraction (K<=2048 OR M<=2048)
//   half_mode == 1 (K <= 2048): input CT holds [x, x]; outputs [W_top@x, W_bot@x]
//   half_mode == 2 (M <= 2048): input CT holds [h0, h1]; outputs [sum W0@h0, sum W1@h1]
//   ZERO cross_diags -> 2x fewer NTT lifts, 2x less HBM, 2x fewer baby rotations!
// ============================================================================
__global__ void extract_bsgs_diags_half_kernel(
    const int8_t* __restrict__ W,
    int8_t* __restrict__ same,
    int M,
    int K,
    int n_out,
    int n_in,
    int half_mode
) {
    const int block_idx = blockIdx.x;
    const int g_k = block_idx % G_BABY;
    const int tmp1 = block_idx / G_BABY;
    const int j = tmp1 % B_GIANT;
    const int tmp2 = tmp1 / B_GIANT;
    const int ik = tmp2 % n_in;
    const int om = tmp2 / n_in;

    const int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const int half = HALF_N;
    const int i_mod = i & (half - 1);
    const int r_loc = (i_mod - j * G_BABY) & (half - 1);
    const int c_loc = (i_mod + g_k) & (half - 1);

    int row, col;
    if (half_mode == 1) {
        row = om * N + (i < half ? r_loc : (half + r_loc));
        col = c_loc;
    } else {
        row = r_loc;
        col = ik * N + (i < half ? c_loc : (half + c_loc));
    }

    const size_t out_off = (size_t)block_idx * N + i;
    same[out_off] = (row < M && col < K) ? W[(size_t)row * K + col] : 0;
}

// ============================================================================
// Kernel 10: Half-Ring Zero-Swap BSGS Pointwise MAC (same_only: 2x faster!)
// ============================================================================
__global__ void bsgs_mac_same_b1_kernel(
    const uint32_t* __restrict__ w_same_ntt,
    const uint32_t* __restrict__ baby_c0,
    const uint32_t* __restrict__ baby_c1,
    uint32_t* __restrict__ giant_c0,
    uint32_t* __restrict__ giant_c1,
    int n_out,
    int n_in
) {
    const int ojl = blockIdx.x;
    const int l = ojl % NUM_Q;
    const int oj = ojl / NUM_Q;
    const int om = oj / B_GIANT;
    const int j = oj % B_GIANT;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const uint32_t ql = c_all_primes[l];
    const uint64_t mu_l = c_all_mu[l];
    const size_t stride = (size_t)NUM_Q * N;

    uint64_t acc0 = 0, acc1 = 0;
    for (int ik = 0; ik < n_in; ++ik) {
        const size_t w_base = ((((size_t)om * n_in + ik) * B_GIANT + j) * G_BABY) * stride + (size_t)l * N + idx;
        const size_t x_base = ((size_t)ik * G_BABY) * stride + (size_t)l * N + idx;
        uint64_t s0 = 0, s1 = 0;
        #pragma unroll 8
        for (int k = 0; k < G_BABY; ++k) {
            const size_t w_off = w_base + (size_t)k * stride;
            const size_t x_off = x_base + (size_t)k * stride;
            uint64_t ws = (uint64_t)w_same_ntt[w_off];
            s0 += ws * (uint64_t)baby_c0[x_off];
            s1 += ws * (uint64_t)baby_c1[x_off];
        }
        acc0 += barrett_mod(s0, ql, mu_l);
        acc1 += barrett_mod(s1, ql, mu_l);
    }
    const size_t out_off = (((size_t)om * B_GIANT + j) * NUM_Q + l) * N + idx;
    giant_c0[out_off] = barrett_mod(acc0, ql, mu_l);
    giant_c1[out_off] = barrett_mod(acc1, ql, mu_l);
}

__global__ void bsgs_mac_same_tiled4_kernel(
    const uint32_t* __restrict__ w_same_ntt,
    const uint32_t* __restrict__ baby_c0,
    const uint32_t* __restrict__ baby_c1,
    uint32_t* __restrict__ giant_c0,
    uint32_t* __restrict__ giant_c1,
    int B_tok,
    int n_out,
    int n_in
) {
    const int ojl = blockIdx.x;
    const int l = ojl % NUM_Q;
    const int oj = ojl / NUM_Q;
    const int om = oj / B_GIANT;
    const int j = oj % B_GIANT;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int b0 = blockIdx.z * 4;
    if (idx >= N || b0 >= B_tok) return;

    const int b_cnt = (b0 + 4 <= B_tok) ? 4 : (B_tok - b0);
    const uint32_t ql = c_all_primes[l];
    const uint64_t mu_l = c_all_mu[l];
    const size_t stride_k = (size_t)NUM_Q * N;
    const size_t stride_b = (size_t)n_in * G_BABY * NUM_Q * N;

    uint64_t acc0_0 = 0, acc0_1 = 0, acc0_2 = 0, acc0_3 = 0;
    uint64_t acc1_0 = 0, acc1_1 = 0, acc1_2 = 0, acc1_3 = 0;

    for (int ik = 0; ik < n_in; ++ik) {
        const size_t w_base = ((((size_t)om * n_in + ik) * B_GIANT + j) * G_BABY) * stride_k + (size_t)l * N + idx;
        const size_t x_base0 = (((size_t)b0 * n_in + ik) * G_BABY) * stride_k + (size_t)l * N + idx;

        #pragma unroll 4
        for (int k = 0; k < G_BABY; ++k) {
            const uint64_t ws = (uint64_t)w_same_ntt[w_base + (size_t)k * stride_k];
            const size_t x0 = x_base0 + (size_t)k * stride_k;
            acc0_0 += ws * (uint64_t)baby_c0[x0];
            acc1_0 += ws * (uint64_t)baby_c1[x0];
            if (b_cnt > 1) {
                const size_t x1 = x0 + stride_b;
                acc0_1 += ws * (uint64_t)baby_c0[x1];
                acc1_1 += ws * (uint64_t)baby_c1[x1];
            }
            if (b_cnt > 2) {
                const size_t x2 = x0 + 2 * stride_b;
                acc0_2 += ws * (uint64_t)baby_c0[x2];
                acc1_2 += ws * (uint64_t)baby_c1[x2];
            }
            if (b_cnt > 3) {
                const size_t x3 = x0 + 3 * stride_b;
                acc0_3 += ws * (uint64_t)baby_c0[x3];
                acc1_3 += ws * (uint64_t)baby_c1[x3];
            }
        }
        acc0_0 = barrett_mod(acc0_0, ql, mu_l);
        acc1_0 = barrett_mod(acc1_0, ql, mu_l);
        if (b_cnt > 1) { acc0_1 = barrett_mod(acc0_1, ql, mu_l); acc1_1 = barrett_mod(acc1_1, ql, mu_l); }
        if (b_cnt > 2) { acc0_2 = barrett_mod(acc0_2, ql, mu_l); acc1_2 = barrett_mod(acc1_2, ql, mu_l); }
        if (b_cnt > 3) { acc0_3 = barrett_mod(acc0_3, ql, mu_l); acc1_3 = barrett_mod(acc1_3, ql, mu_l); }
    }

    const size_t out_stride_b = (size_t)n_out * B_GIANT * NUM_Q * N;
    const size_t out0 = (((size_t)b0 * n_out + om) * B_GIANT + j) * (NUM_Q * N) + (size_t)l * N + idx;
    giant_c0[out0] = (uint32_t)acc0_0; giant_c1[out0] = (uint32_t)acc1_0;
    if (b_cnt > 1) { giant_c0[out0 + out_stride_b] = (uint32_t)acc0_1; giant_c1[out0 + out_stride_b] = (uint32_t)acc1_1; }
    if (b_cnt > 2) { giant_c0[out0 + 2 * out_stride_b] = (uint32_t)acc0_2; giant_c1[out0 + 2 * out_stride_b] = (uint32_t)acc1_2; }
    if (b_cnt > 3) { giant_c0[out0 + 3 * out_stride_b] = (uint32_t)acc0_3; giant_c1[out0 + 3 * out_stride_b] = (uint32_t)acc1_3; }
}

__global__ void bsgs_mac_same_packed80_kernel(
    const uint64_t* __restrict__ ws_lo,
    const uint16_t* __restrict__ ws_hi,
    const uint32_t* __restrict__ baby_c0,
    const uint32_t* __restrict__ baby_c1,
    uint32_t* __restrict__ giant_c0,
    uint32_t* __restrict__ giant_c1,
    int B_tok,
    int n_out,
    int n_in
) {
    const int oj = blockIdx.x;
    const int om = oj / B_GIANT;
    const int j = oj % B_GIANT;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int b = blockIdx.z;
    if (idx >= N || b >= B_tok) return;

    const uint32_t q0 = c_all_primes[0], q1 = c_all_primes[1], q2 = c_all_primes[2];
    const uint64_t mu0 = c_all_mu[0], mu1 = c_all_mu[1], mu2 = c_all_mu[2];

    uint64_t a0_0 = 0, a0_1 = 0, a0_2 = 0;
    uint64_t a1_0 = 0, a1_1 = 0, a1_2 = 0;
    const size_t x_stride_k = (size_t)NUM_Q * N;

    for (int ik = 0; ik < n_in; ++ik) {
        const size_t w_base = ((((size_t)om * n_in + ik) * B_GIANT + j) * G_BABY) * N + idx;
        const size_t x_base = (((size_t)b * n_in + ik) * G_BABY) * x_stride_k + idx;
        uint64_t s0_0 = 0, s0_1 = 0, s0_2 = 0;
        uint64_t s1_0 = 0, s1_1 = 0, s1_2 = 0;

        #pragma unroll 4
        for (int k = 0; k < G_BABY; ++k) {
            const size_t w_off = w_base + (size_t)k * N;
            const uint64_t slo = ws_lo[w_off];
            const uint32_t shi = (uint32_t)ws_hi[w_off];
            const uint64_t ws0 = slo & 0x3FFFFFFULL;
            const uint64_t ws1 = (slo >> 26) & 0x3FFFFFFULL;
            const uint64_t ws2 = (slo >> 52) | ((uint64_t)shi << 12);

            const size_t x0 = x_base + (size_t)k * x_stride_k;
            const size_t x1 = x0 + N;
            const size_t x2 = x0 + 2 * N;

            s0_0 += ws0 * (uint64_t)baby_c0[x0]; s1_0 += ws0 * (uint64_t)baby_c1[x0];
            s0_1 += ws1 * (uint64_t)baby_c0[x1]; s1_1 += ws1 * (uint64_t)baby_c1[x1];
            s0_2 += ws2 * (uint64_t)baby_c0[x2]; s1_2 += ws2 * (uint64_t)baby_c1[x2];
        }
        a0_0 += barrett_mod(s0_0, q0, mu0); a1_0 += barrett_mod(s1_0, q0, mu0);
        a0_1 += barrett_mod(s0_1, q1, mu1); a1_1 += barrett_mod(s1_1, q1, mu1);
        a0_2 += barrett_mod(s0_2, q2, mu2); a1_2 += barrett_mod(s1_2, q2, mu2);
    }

    const size_t out_base = (((size_t)b * n_out + om) * B_GIANT + j) * (NUM_Q * N) + idx;
    giant_c0[out_base + 0 * N] = barrett_mod(a0_0, q0, mu0);
    giant_c1[out_base + 0 * N] = barrett_mod(a1_0, q0, mu0);
    giant_c0[out_base + 1 * N] = barrett_mod(a0_1, q1, mu1);
    giant_c1[out_base + 1 * N] = barrett_mod(a1_1, q1, mu1);
    giant_c0[out_base + 2 * N] = barrett_mod(a0_2, q2, mu2);
    giant_c1[out_base + 2 * N] = barrett_mod(a1_2, q2, mu2);
}

} // namespace

// ============================================================================
// PyTorch C++ Bindings
// ============================================================================

torch::Tensor hoist_decompose_cuda(
    torch::Tensor c1,
    torch::Tensor psi_br_qp,
    torch::Tensor psi_br_shoup_qp,
    torch::Tensor psi_inv_br_qp,
    torch::Tensor psi_inv_br_shoup_qp,
    torch::Tensor n_inv_qp,
    torch::Tensor n_inv_shoup_qp
) {
    const int B_ct = c1.size(0);
    auto d_ntt = torch::empty({B_ct, NUM_Q, NUM_QP, N}, c1.options());
    dim3 grid(B_ct, NUM_Q);
    hoist_decompose_kernel<<<grid, 512>>>(
        reinterpret_cast<const uint32_t*>(c1.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(d_ntt.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_br_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_br_shoup_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_inv_br_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_inv_br_shoup_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_inv_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_inv_shoup_qp.data_ptr<int32_t>())
    );
    return d_ntt;
}

std::vector<torch::Tensor> keyswitch_rotate_fused_cuda(
    torch::Tensor c0,
    torch::Tensor d_ntt,
    torch::Tensor key_ids,
    torch::Tensor perms,
    torch::Tensor gk_b,
    torch::Tensor gk_a,
    torch::Tensor psi_br_qp,
    torch::Tensor psi_br_shoup_qp,
    torch::Tensor psi_inv_br_qp,
    torch::Tensor psi_inv_br_shoup_qp,
    torch::Tensor n_inv_qp,
    torch::Tensor n_inv_shoup_qp,
    int64_t t_inv_mod_p,
    int64_t t_inv_mod_p_shoup,
    torch::Tensor p_inv_mod_q,
    torch::Tensor p_inv_mod_q_shoup
) {
    const int B_ct = c0.size(0);
    const int R = key_ids.size(0);
    auto out_c0 = torch::empty({B_ct, R, NUM_Q, N}, c0.options());
    auto out_c1 = torch::empty({B_ct, R, NUM_Q, N}, c0.options());
    dim3 grid(B_ct, R, 2);
    keyswitch_rotate_fused_kernel<<<grid, 512>>>(
        reinterpret_cast<const uint32_t*>(c0.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(d_ntt.data_ptr<int32_t>()),
        key_ids.data_ptr<int32_t>(),
        perms.data_ptr<int32_t>(),
        reinterpret_cast<const uint32_t*>(gk_b.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(gk_a.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(out_c0.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(out_c1.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_br_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_br_shoup_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_inv_br_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_inv_br_shoup_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_inv_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_inv_shoup_qp.data_ptr<int32_t>()),
        static_cast<uint32_t>(t_inv_mod_p),
        static_cast<uint32_t>(t_inv_mod_p_shoup),
        reinterpret_cast<const uint32_t*>(p_inv_mod_q.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(p_inv_mod_q_shoup.data_ptr<int32_t>())
    );
    return {out_c0, out_c1};
}

torch::Tensor lift_int8_diags_to_ntt_cuda(
    torch::Tensor diags_int8,
    torch::Tensor ntt_to_slot,
    torch::Tensor psi_inv_br_t,
    torch::Tensor psi_inv_br_t_shoup,
    int64_t n_inv_t,
    int64_t n_inv_t_shoup,
    torch::Tensor psi_br_qp,
    torch::Tensor psi_br_shoup_qp
) {
    auto flat = diags_int8.contiguous().view({-1, N});
    const int D = flat.size(0);
    auto out = torch::empty({D, NUM_Q, N}, torch::dtype(torch::kInt32).device(diags_int8.device()));
    lift_int8_diags_to_ntt_kernel<<<D, 512>>>(
        flat.data_ptr<int8_t>(),
        reinterpret_cast<uint32_t*>(out.data_ptr<int32_t>()),
        ntt_to_slot.data_ptr<int32_t>(),
        reinterpret_cast<const uint32_t*>(psi_inv_br_t.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_inv_br_t_shoup.data_ptr<int32_t>()),
        static_cast<uint32_t>(n_inv_t),
        static_cast<uint32_t>(n_inv_t_shoup),
        reinterpret_cast<const uint32_t*>(psi_br_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_br_shoup_qp.data_ptr<int32_t>())
    );
    return out;
}

std::vector<torch::Tensor> extract_bsgs_diags_cuda(
    torch::Tensor W_int8, int n_out, int n_in
) {
    const int M = W_int8.size(0);
    const int K = W_int8.size(1);
    auto same = torch::empty({n_out, n_in, B_GIANT, G_BABY, N}, W_int8.options());
    auto cross = torch::empty({n_out, n_in, B_GIANT, G_BABY, N}, W_int8.options());
    dim3 grid(n_out * n_in * B_GIANT * G_BABY, N / 256);
    extract_bsgs_diags_kernel<<<grid, 256>>>(
        W_int8.contiguous().data_ptr<int8_t>(),
        same.data_ptr<int8_t>(),
        cross.data_ptr<int8_t>(),
        M, K, n_out, n_in
    );
    return {same, cross};
}

std::vector<torch::Tensor> bsgs_mac_batched_cuda(
    torch::Tensor w_same_ntt,
    torch::Tensor w_cross_ntt,
    torch::Tensor baby_c0,
    torch::Tensor baby_c1,
    torch::Tensor swap_c0,
    torch::Tensor swap_c1,
    int n_out,
    int n_in
) {
    const int B_tok = baby_c0.size(0);
    auto giant_c0 = torch::empty({B_tok, n_out, B_GIANT, NUM_Q, N}, baby_c0.options());
    auto giant_c1 = torch::empty({B_tok, n_out, B_GIANT, NUM_Q, N}, baby_c0.options());
    if (B_tok == 1) {
        dim3 grid(n_out * B_GIANT * NUM_Q, N / 256);
        bsgs_mac_b1_kernel<<<grid, 256>>>(
            reinterpret_cast<const uint32_t*>(w_same_ntt.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(w_cross_ntt.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(baby_c0.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(baby_c1.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(swap_c0.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(swap_c1.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(giant_c0.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(giant_c1.data_ptr<int32_t>()),
            n_out, n_in
        );
    } else {
        dim3 grid(n_out * B_GIANT * NUM_Q, N / 256, (B_tok + 3) / 4);
        bsgs_mac_tiled4_kernel<<<grid, 256>>>(
            reinterpret_cast<const uint32_t*>(w_same_ntt.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(w_cross_ntt.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(baby_c0.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(baby_c1.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(swap_c0.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(swap_c1.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(giant_c0.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(giant_c1.data_ptr<int32_t>()),
            B_tok, n_out, n_in
        );
    }
    return {giant_c0, giant_c1};
}

std::vector<torch::Tensor> giant_rotate_sum_split_cuda(
    torch::Tensor j0_c0,
    torch::Tensor j0_c1,
    torch::Tensor rest_c0,
    torch::Tensor d_rest,
    torch::Tensor key_ids,
    torch::Tensor perms,
    torch::Tensor gk_b,
    torch::Tensor gk_a,
    torch::Tensor psi_br_qp,
    torch::Tensor psi_br_shoup_qp,
    torch::Tensor psi_inv_br_qp,
    torch::Tensor psi_inv_br_shoup_qp,
    torch::Tensor n_inv_qp,
    torch::Tensor n_inv_shoup_qp,
    int64_t t_inv_mod_p,
    int64_t t_inv_mod_p_shoup,
    torch::Tensor p_inv_mod_q,
    torch::Tensor p_inv_mod_q_shoup
) {
    const int B_out = j0_c0.size(0);
    const int R = rest_c0.size(1);
    auto t0_qp = torch::empty({B_out, NUM_QP, N}, j0_c0.options());
    auto t1_qp = torch::empty({B_out, NUM_QP, N}, j0_c0.options());
    auto c0_rot_sum = torch::empty({B_out, NUM_Q, N}, j0_c0.options());
    auto y_c0 = torch::empty_like(j0_c0);
    auto y_c1 = torch::empty_like(j0_c1);

    // Phase A: 100%-SM-occupancy coalesced R_{QP} accumulation (B_out * 128 blocks!)
    dim3 grid_a(B_out * NUM_QP, N / 256, 2);
    giant_ks_accumulate_qp_kernel<<<grid_a, 256>>>(
        reinterpret_cast<const uint32_t*>(j0_c0.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(rest_c0.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(d_rest.data_ptr<int32_t>()),
        key_ids.data_ptr<int32_t>(),
        perms.data_ptr<int32_t>(),
        reinterpret_cast<const uint32_t*>(gk_b.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(gk_a.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(t0_qp.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(t1_qp.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(c0_rot_sum.data_ptr<int32_t>()),
        R
    );

    // Phase B: Single Shoup-NTT ModDown per output CT (ONLY 4 NTTs instead of 124!)
    dim3 grid_b(B_out, 2);
    moddown_add_kernel<<<grid_b, 512>>>(
        reinterpret_cast<const uint32_t*>(t0_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(t1_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(c0_rot_sum.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(j0_c1.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(y_c0.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(y_c1.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_br_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_br_shoup_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_inv_br_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_inv_br_shoup_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_inv_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_inv_shoup_qp.data_ptr<int32_t>()),
        static_cast<uint32_t>(t_inv_mod_p),
        static_cast<uint32_t>(t_inv_mod_p_shoup),
        reinterpret_cast<const uint32_t*>(p_inv_mod_q.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(p_inv_mod_q_shoup.data_ptr<int32_t>())
    );
    return {y_c0, y_c1};
}

torch::Tensor expand_seeds_chacha20_q_cuda(torch::Tensor seeds) {
    const int B_ct = seeds.size(0);
    auto out = torch::empty({B_ct, NUM_Q, N}, torch::dtype(torch::kInt32).device(seeds.device()));
    dim3 grid(B_ct, NUM_Q, (N / 8) / 64);
    expand_seeds_chacha20_q_kernel<<<grid, 64>>>(
        seeds.contiguous().data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t*>(out.data_ptr<int32_t>())
    );
    return out;
}

std::vector<torch::Tensor> bgv_encrypt_batch_cuda(
    torch::Tensor s_ntt_q,
    torch::Tensor slots,
    torch::Tensor seeds,
    torch::Tensor ntt_to_slot,
    torch::Tensor psi_inv_br_t,
    torch::Tensor psi_inv_br_t_shoup,
    int64_t n_inv_t,
    int64_t n_inv_t_shoup,
    torch::Tensor psi_br_qp,
    torch::Tensor psi_br_shoup_qp,
    pybind11::bytes noise_key_bytes
) {
    const ChaChaKey noise_key = chacha_key_from_bytes(noise_key_bytes, "noise key");
    const int B_ct = slots.size(0);
    auto c1 = expand_seeds_chacha20_q_cuda(seeds);
    auto c0 = torch::empty({B_ct, NUM_Q, N}, torch::dtype(torch::kInt32).device(slots.device()));
    bgv_encrypt_batch_kernel<<<B_ct, 512>>>(
        reinterpret_cast<const uint32_t*>(s_ntt_q.data_ptr<int32_t>()),
        slots.contiguous().data_ptr<int32_t>(),
        reinterpret_cast<const uint32_t*>(c1.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(c0.data_ptr<int32_t>()),
        ntt_to_slot.data_ptr<int32_t>(),
        reinterpret_cast<const uint32_t*>(psi_inv_br_t.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_inv_br_t_shoup.data_ptr<int32_t>()),
        static_cast<uint32_t>(n_inv_t),
        static_cast<uint32_t>(n_inv_t_shoup),
        reinterpret_cast<const uint32_t*>(psi_br_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_br_shoup_qp.data_ptr<int32_t>()),
        noise_key
    );
    return {c0, c1};
}

torch::Tensor bgv_decrypt_batch_cuda(
    torch::Tensor s_ntt_q,
    torch::Tensor c0,
    torch::Tensor c1,
    torch::Tensor slot_to_ntt,
    torch::Tensor psi_br_t,
    torch::Tensor psi_br_t_shoup,
    torch::Tensor psi_inv_br_qp,
    torch::Tensor psi_inv_br_shoup_qp,
    torch::Tensor n_inv_qp,
    torch::Tensor n_inv_shoup_qp,
    torch::Tensor q_hat_inv_q,
    torch::Tensor q_hat_inv_q_shoup,
    torch::Tensor q_hat_mod_t,
    int64_t q_mod_t
) {
    const int B_ct = c0.size(0);
    auto out_slots = torch::empty({B_ct, N}, torch::dtype(torch::kInt32).device(c0.device()));
    bgv_decrypt_batch_kernel<<<B_ct, 512>>>(
        reinterpret_cast<const uint32_t*>(s_ntt_q.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(c0.contiguous().data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(c1.contiguous().data_ptr<int32_t>()),
        out_slots.data_ptr<int32_t>(),
        slot_to_ntt.data_ptr<int32_t>(),
        reinterpret_cast<const uint32_t*>(psi_br_t.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_br_t_shoup.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_inv_br_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_inv_br_shoup_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_inv_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_inv_shoup_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(q_hat_inv_q.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(q_hat_inv_q_shoup.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(q_hat_mod_t.data_ptr<int32_t>()),
        static_cast<uint32_t>(q_mod_t)
    );
    return out_slots;
}

std::vector<torch::Tensor> lift_int8_diags_to_packed80_cuda(
    torch::Tensor diags_int8,
    torch::Tensor ntt_to_slot,
    torch::Tensor psi_inv_br_t,
    torch::Tensor psi_inv_br_t_shoup,
    int64_t n_inv_t,
    int64_t n_inv_t_shoup,
    torch::Tensor psi_br_qp,
    torch::Tensor psi_br_shoup_qp
) {
    auto flat = diags_int8.contiguous().view({-1, N});
    const int D = flat.size(0);
    auto out_lo = torch::empty({D, N}, torch::dtype(torch::kInt64).device(diags_int8.device()));
    auto out_hi = torch::empty({D, N}, torch::dtype(torch::kInt16).device(diags_int8.device()));
    lift_int8_diags_to_packed80_kernel<<<D, 512>>>(
        flat.data_ptr<int8_t>(),
        reinterpret_cast<uint64_t*>(out_lo.data_ptr<int64_t>()),
        reinterpret_cast<uint16_t*>(out_hi.data_ptr<int16_t>()),
        ntt_to_slot.data_ptr<int32_t>(),
        reinterpret_cast<const uint32_t*>(psi_inv_br_t.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_inv_br_t_shoup.data_ptr<int32_t>()),
        static_cast<uint32_t>(n_inv_t),
        static_cast<uint32_t>(n_inv_t_shoup),
        reinterpret_cast<const uint32_t*>(psi_br_qp.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_br_shoup_qp.data_ptr<int32_t>())
    );
    return {out_lo, out_hi};
}

std::vector<torch::Tensor> bsgs_mac_packed80_cuda(
    torch::Tensor ws_lo,
    torch::Tensor ws_hi,
    torch::Tensor wc_lo,
    torch::Tensor wc_hi,
    torch::Tensor baby_c0,
    torch::Tensor baby_c1,
    torch::Tensor swap_c0,
    torch::Tensor swap_c1,
    int n_out,
    int n_in
) {
    const int B_tok = baby_c0.size(0);
    auto giant_c0 = torch::empty({B_tok, n_out, B_GIANT, NUM_Q, N}, baby_c0.options());
    auto giant_c1 = torch::empty({B_tok, n_out, B_GIANT, NUM_Q, N}, baby_c0.options());
    dim3 grid(n_out * B_GIANT, N / 256, B_tok);
    bsgs_mac_packed80_kernel<<<grid, 256>>>(
        reinterpret_cast<const uint64_t*>(ws_lo.data_ptr<int64_t>()),
        reinterpret_cast<const uint16_t*>(ws_hi.data_ptr<int16_t>()),
        reinterpret_cast<const uint64_t*>(wc_lo.data_ptr<int64_t>()),
        reinterpret_cast<const uint16_t*>(wc_hi.data_ptr<int16_t>()),
        reinterpret_cast<const uint32_t*>(baby_c0.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(baby_c1.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(swap_c0.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(swap_c1.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(giant_c0.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(giant_c1.data_ptr<int32_t>()),
        B_tok, n_out, n_in
    );
    return {giant_c0, giant_c1};
}

torch::Tensor extract_bsgs_diags_half_cuda(
    torch::Tensor W_int8, int n_out, int n_in, int half_mode
) {
    const int M = W_int8.size(0);
    const int K = W_int8.size(1);
    auto same = torch::empty({n_out, n_in, B_GIANT, G_BABY, N}, W_int8.options());
    dim3 grid(n_out * n_in * B_GIANT * G_BABY, N / 256);
    extract_bsgs_diags_half_kernel<<<grid, 256>>>(
        W_int8.contiguous().data_ptr<int8_t>(),
        same.data_ptr<int8_t>(),
        M, K, n_out, n_in, half_mode
    );
    return same;
}

std::vector<torch::Tensor> bsgs_mac_same_batched_cuda(
    torch::Tensor w_same_ntt,
    torch::Tensor baby_c0,
    torch::Tensor baby_c1,
    int n_out,
    int n_in
) {
    const int B_tok = baby_c0.size(0);
    auto giant_c0 = torch::empty({B_tok, n_out, B_GIANT, NUM_Q, N}, baby_c0.options());
    auto giant_c1 = torch::empty({B_tok, n_out, B_GIANT, NUM_Q, N}, baby_c0.options());
    if (B_tok == 1) {
        dim3 grid(n_out * B_GIANT * NUM_Q, N / 256);
        bsgs_mac_same_b1_kernel<<<grid, 256>>>(
            reinterpret_cast<const uint32_t*>(w_same_ntt.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(baby_c0.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(baby_c1.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(giant_c0.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(giant_c1.data_ptr<int32_t>()),
            n_out, n_in
        );
    } else {
        dim3 grid(n_out * B_GIANT * NUM_Q, N / 256, (B_tok + 3) / 4);
        bsgs_mac_same_tiled4_kernel<<<grid, 256>>>(
            reinterpret_cast<const uint32_t*>(w_same_ntt.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(baby_c0.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(baby_c1.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(giant_c0.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(giant_c1.data_ptr<int32_t>()),
            B_tok, n_out, n_in
        );
    }
    return {giant_c0, giant_c1};
}

std::vector<torch::Tensor> bsgs_mac_same_packed80_cuda(
    torch::Tensor ws_lo,
    torch::Tensor ws_hi,
    torch::Tensor baby_c0,
    torch::Tensor baby_c1,
    int n_out,
    int n_in
) {
    const int B_tok = baby_c0.size(0);
    auto giant_c0 = torch::empty({B_tok, n_out, B_GIANT, NUM_Q, N}, baby_c0.options());
    auto giant_c1 = torch::empty({B_tok, n_out, B_GIANT, NUM_Q, N}, baby_c0.options());
    dim3 grid(n_out * B_GIANT, N / 256, B_tok);
    bsgs_mac_same_packed80_kernel<<<grid, 256>>>(
        reinterpret_cast<const uint64_t*>(ws_lo.data_ptr<int64_t>()),
        reinterpret_cast<const uint16_t*>(ws_hi.data_ptr<int16_t>()),
        reinterpret_cast<const uint32_t*>(baby_c0.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(baby_c1.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(giant_c0.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(giant_c1.data_ptr<int32_t>()),
        B_tok, n_out, n_in
    );
    return {giant_c0, giant_c1};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("extract_bsgs_diags_half", &extract_bsgs_diags_half_cuda, "Half-Ring Zero-Swap INT8 diagonal extraction");
    m.def("bsgs_mac_same_batched", &bsgs_mac_same_batched_cuda, "Half-Ring Zero-Swap BSGS MAC (B1 + Tiled-4)");
    m.def("bsgs_mac_same_packed80", &bsgs_mac_same_packed80_cuda, "Half-Ring Zero-Swap 80-bit packed BSGS MAC");
    m.def("lift_int8_diags_to_packed80", &lift_int8_diags_to_packed80_cuda, "Lift INT8 diags -> 80-bit packed R_Q NTT");
    m.def("bsgs_mac_packed80", &bsgs_mac_packed80_cuda, "80-bit packed BSGS MAC (all 3 limbs in 1 pass)");
    m.def("expand_seeds_chacha20_q", &expand_seeds_chacha20_q_cuda, "GPU ChaCha20 seed expansion for q0,q1,q2");
    m.def("bgv_encrypt_batch", &bgv_encrypt_batch_cuda, "GPU Shoup-NTT + ChaCha20 client encrypt");
    m.def("bgv_decrypt_batch", &bgv_decrypt_batch_cuda, "GPU Shoup-NTT client decrypt");
    m.def("hoist_decompose", &hoist_decompose_cuda, "Hoisted RNS digit decomposition (Shoup NTT)");
    m.def("keyswitch_rotate_fused", &keyswitch_rotate_fused_cuda, "Single-hoist fused key-switch + ModDown (Shoup NTT)");
    m.def("lift_int8_diags_to_ntt", &lift_int8_diags_to_ntt_cuda, "On-the-fly INT8 diagonal -> R_Q NTT (Shoup NTT)");
    m.def("extract_bsgs_diags", &extract_bsgs_diags_cuda, "Extract BSGS shifted diagonals from INT8 matrix");
    m.def("bsgs_mac_batched", &bsgs_mac_batched_cuda, "Batched BSGS NTT pointwise MAC (B1 + Tiled-4)");
    m.def("giant_rotate_sum_split", &giant_rotate_sum_split_cuda, "Split 100%-SM-occupancy lazy giant rotation + 1-ModDown");
}
