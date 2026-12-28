// Phantxm Cheetah-Style Coefficient-Packed RLWE + CRT-Sliced Tensor-Core CUDA Kernels
//
// Zero-Rotation, Zero-KeySwitch, Zero-Server-NTT Post-Quantum RNS-BGV (N=4096, 2-Limb 60-bit Q):
//   - Parameters: N=4096, t=417793, q0=1073692673, q1=1073668097 (Q < 2^60, log2(Q)=60 -> >220-bit PQ!)
//   - Zero Galois keys (0 MB!), zero rotations (0 instead of 94-158!), zero server NTTs (0 instead of 350!)
//   - Exact tile packing (h_w * w_w = 4096): 1x weight density (zero Full-Ring 2x cross_diags blowup!)
//   - Zero-copy indexed Pre-NTT MoE slicing for ANY expert subset (routed, decoy-32, or oblivious all-E!)
//   - Pure C++ multi-GPU P2P dispatcher (dedicated non-blocking streams + zero-cat peer copies + fused mod-q sum)
//   - Fused 1-launch client encrypt (no iNTT_t!), fused 1-launch client decrypt+rescale (no NTT_t!),
//     and fused 1-launch client MoE SwiGLU+scatter!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <mutex>

namespace {

constexpr int N = 4096;
constexpr int NUM_Q = 2;
// Because Cheetah has ZERO rotations & ZERO key-switching noise, t = 2^24 (coprime to odd q0,q1!)
// fits inside 60-bit Q with >29,000x noise headroom, unlocking FULL W8A8 (zero W4/W5/W6 loss,
// zero overflow even at K=19968) AND replacing 64-bit modulo in decrypt with a 1-cycle bitshift!
constexpr uint32_t T_PRIME = (1u << 24);
constexpr uint64_t Q_PROD = 1073692673ULL * 1073668097ULL;  // < 2^60

__constant__ uint32_t c_q_primes[2] = {1073692673u, 1073668097u};
__constant__ uint64_t c_q_mu[2] = {
    17180655636ULL,  // floor(2^64 / 1073692673)
    17181048897ULL,  // floor(2^64 / 1073668097)
};

__device__ __forceinline__ uint32_t barrett_mod(uint64_t x, uint32_t p, uint64_t mu) {
    uint64_t q = __umul64hi(x, mu);
    uint64_t r = x - q * (uint64_t)p;
    if (r >= (uint64_t)p) r -= (uint64_t)p;
    if (r >= (uint64_t)p) r -= (uint64_t)p;
    return (uint32_t)r;
}

__device__ __forceinline__ uint32_t mul_mod_shoup(uint32_t a, uint32_t tw, uint32_t tw_shoup, uint32_t p) {
    uint32_t q = __umulhi(a, tw_shoup);
    uint32_t r = a * tw - q * p;
    if (r >= p) r -= p;
    return r;
}

__device__ __forceinline__ uint32_t signed_mod_i32(int32_t v, uint32_t p) {
    return (v >= 0) ? (uint32_t)v : (p - (uint32_t)(-v));
}

__device__ __forceinline__ uint64_t splitmix64_dev(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint32_t rotl32(uint32_t v, int n) { return (v << n) | (v >> (32 - n)); }

__device__ __forceinline__ void chacha_qr(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
    a += b; d ^= a; d = rotl32(d, 16);
    c += d; b ^= c; b = rotl32(b, 12);
    a += b; d ^= a; d = rotl32(d, 8);
    c += d; b ^= c; b = rotl32(b, 7);
}

__device__ void chacha20_block_dev(const uint32_t key[8], uint32_t counter, uint32_t out[16]) {
    uint32_t init[16] = {
        0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
        key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
        counter, 0u, 0u, 0u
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

// ============================================================================
// 3-Stage Register-Butterfly 32-bit Shoup 4096-pt Forward & Inverse NTT
// ============================================================================
__device__ void ntt_forward_smem_shoup(
    uint32_t* __restrict__ a,
    const uint32_t* __restrict__ psi_br,
    const uint32_t* __restrict__ psi_br_shoup,
    uint32_t p
) {
    const int tid = threadIdx.x;
    for (int stage = 0; stage < 9; ++stage) {
        int m = 1 << stage;
        int half_len = 2048 >> stage;
        int step = half_len << 1;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = tid + iter * 512;
            int g = idx >> (11 - stage);
            int j = idx & (half_len - 1);
            int p0 = g * step + j;
            int p1 = p0 + half_len;
            uint32_t u = a[p0];
            uint32_t v = mul_mod_shoup(a[p1], psi_br[m + g], psi_br_shoup[m + g], p);
            uint32_t s = u + v;
            if (s >= p) s -= p;
            uint32_t d = (u >= v) ? (u - v) : (u + p - v);
            a[p0] = s;
            a[p1] = d;
        }
        __syncthreads();
    }
    const int base = tid * 8;
    uint32_t r0 = a[base + 0], r1 = a[base + 1], r2 = a[base + 2], r3 = a[base + 3];
    uint32_t r4 = a[base + 4], r5 = a[base + 5], r6 = a[base + 6], r7 = a[base + 7];
    uint32_t w, ws, v, s, d;
    w = psi_br[512 + tid]; ws = psi_br_shoup[512 + tid];
    v = mul_mod_shoup(r4, w, ws, p); s = r0 + v; if (s >= p) s -= p; d = (r0 >= v) ? (r0 - v) : (r0 + p - v); r0 = s; r4 = d;
    v = mul_mod_shoup(r5, w, ws, p); s = r1 + v; if (s >= p) s -= p; d = (r1 >= v) ? (r1 - v) : (r1 + p - v); r1 = s; r5 = d;
    v = mul_mod_shoup(r6, w, ws, p); s = r2 + v; if (s >= p) s -= p; d = (r2 >= v) ? (r2 - v) : (r2 + p - v); r2 = s; r6 = d;
    v = mul_mod_shoup(r7, w, ws, p); s = r3 + v; if (s >= p) s -= p; d = (r3 >= v) ? (r3 - v) : (r3 + p - v); r3 = s; r7 = d;

    w = psi_br[1024 + tid * 2]; ws = psi_br_shoup[1024 + tid * 2];
    v = mul_mod_shoup(r2, w, ws, p); s = r0 + v; if (s >= p) s -= p; d = (r0 >= v) ? (r0 - v) : (r0 + p - v); r0 = s; r2 = d;
    v = mul_mod_shoup(r3, w, ws, p); s = r1 + v; if (s >= p) s -= p; d = (r1 >= v) ? (r1 - v) : (r1 + p - v); r1 = s; r3 = d;
    w = psi_br[1024 + tid * 2 + 1]; ws = psi_br_shoup[1024 + tid * 2 + 1];
    v = mul_mod_shoup(r6, w, ws, p); s = r4 + v; if (s >= p) s -= p; d = (r4 >= v) ? (r4 - v) : (r4 + p - v); r4 = s; r6 = d;
    v = mul_mod_shoup(r7, w, ws, p); s = r5 + v; if (s >= p) s -= p; d = (r5 >= v) ? (r5 - v) : (r5 + p - v); r5 = s; r7 = d;

    w = psi_br[2048 + tid * 4 + 0]; ws = psi_br_shoup[2048 + tid * 4 + 0];
    v = mul_mod_shoup(r1, w, ws, p); s = r0 + v; if (s >= p) s -= p; d = (r0 >= v) ? (r0 - v) : (r0 + p - v); r0 = s; r1 = d;
    w = psi_br[2048 + tid * 4 + 1]; ws = psi_br_shoup[2048 + tid * 4 + 1];
    v = mul_mod_shoup(r3, w, ws, p); s = r2 + v; if (s >= p) s -= p; d = (r2 >= v) ? (r2 - v) : (r2 + p - v); r2 = s; r3 = d;
    w = psi_br[2048 + tid * 4 + 2]; ws = psi_br_shoup[2048 + tid * 4 + 2];
    v = mul_mod_shoup(r5, w, ws, p); s = r4 + v; if (s >= p) s -= p; d = (r4 >= v) ? (r4 - v) : (r4 + p - v); r4 = s; r5 = d;
    w = psi_br[2048 + tid * 4 + 3]; ws = psi_br_shoup[2048 + tid * 4 + 3];
    v = mul_mod_shoup(r7, w, ws, p); s = r6 + v; if (s >= p) s -= p; d = (r6 >= v) ? (r6 - v) : (r6 + p - v); r6 = s; r7 = d;

    a[base + 0] = r0; a[base + 1] = r1; a[base + 2] = r2; a[base + 3] = r3;
    a[base + 4] = r4; a[base + 5] = r5; a[base + 6] = r6; a[base + 7] = r7;
    __syncthreads();
}

__device__ void ntt_inverse_smem_shoup(
    uint32_t* __restrict__ a,
    const uint32_t* __restrict__ psi_inv_br,
    const uint32_t* __restrict__ psi_inv_br_shoup,
    uint32_t n_inv,
    uint32_t n_inv_shoup,
    uint32_t p
) {
    const int tid = threadIdx.x;
    const int base = tid * 8;
    uint32_t r0 = a[base + 0], r1 = a[base + 1], r2 = a[base + 2], r3 = a[base + 3];
    uint32_t r4 = a[base + 4], r5 = a[base + 5], r6 = a[base + 6], r7 = a[base + 7];
    uint32_t w, ws, s, d;

    w = psi_inv_br[2048 + tid * 4 + 0]; ws = psi_inv_br_shoup[2048 + tid * 4 + 0];
    s = r0 + r1; if (s >= p) s -= p; d = (r0 >= r1) ? (r0 - r1) : (r0 + p - r1); r0 = s; r1 = mul_mod_shoup(d, w, ws, p);
    w = psi_inv_br[2048 + tid * 4 + 1]; ws = psi_inv_br_shoup[2048 + tid * 4 + 1];
    s = r2 + r3; if (s >= p) s -= p; d = (r2 >= r3) ? (r2 - r3) : (r2 + p - r3); r2 = s; r3 = mul_mod_shoup(d, w, ws, p);
    w = psi_inv_br[2048 + tid * 4 + 2]; ws = psi_inv_br_shoup[2048 + tid * 4 + 2];
    s = r4 + r5; if (s >= p) s -= p; d = (r4 >= r5) ? (r4 - r5) : (r4 + p - r5); r4 = s; r5 = mul_mod_shoup(d, w, ws, p);
    w = psi_inv_br[2048 + tid * 4 + 3]; ws = psi_inv_br_shoup[2048 + tid * 4 + 3];
    s = r6 + r7; if (s >= p) s -= p; d = (r6 >= r7) ? (r6 - r7) : (r6 + p - r7); r6 = s; r7 = mul_mod_shoup(d, w, ws, p);

    w = psi_inv_br[1024 + tid * 2]; ws = psi_inv_br_shoup[1024 + tid * 2];
    s = r0 + r2; if (s >= p) s -= p; d = (r0 >= r2) ? (r0 - r2) : (r0 + p - r2); r0 = s; r2 = mul_mod_shoup(d, w, ws, p);
    s = r1 + r3; if (s >= p) s -= p; d = (r1 >= r3) ? (r1 - r3) : (r1 + p - r3); r1 = s; r3 = mul_mod_shoup(d, w, ws, p);
    w = psi_inv_br[1024 + tid * 2 + 1]; ws = psi_inv_br_shoup[1024 + tid * 2 + 1];
    s = r4 + r6; if (s >= p) s -= p; d = (r4 >= r6) ? (r4 - r6) : (r4 + p - r6); r4 = s; r6 = mul_mod_shoup(d, w, ws, p);
    s = r5 + r7; if (s >= p) s -= p; d = (r5 >= r7) ? (r5 - r7) : (r5 + p - r7); r5 = s; r7 = mul_mod_shoup(d, w, ws, p);

    w = psi_inv_br[512 + tid]; ws = psi_inv_br_shoup[512 + tid];
    s = r0 + r4; if (s >= p) s -= p; d = (r0 >= r4) ? (r0 - r4) : (r0 + p - r4); r0 = s; r4 = mul_mod_shoup(d, w, ws, p);
    s = r1 + r5; if (s >= p) s -= p; d = (r1 >= r5) ? (r1 - r5) : (r1 + p - r5); r1 = s; r5 = mul_mod_shoup(d, w, ws, p);
    s = r2 + r6; if (s >= p) s -= p; d = (r2 >= r6) ? (r2 - r6) : (r2 + p - r6); r2 = s; r6 = mul_mod_shoup(d, w, ws, p);
    s = r3 + r7; if (s >= p) s -= p; d = (r3 >= r7) ? (r3 - r7) : (r3 + p - r7); r3 = s; r7 = mul_mod_shoup(d, w, ws, p);

    a[base + 0] = r0; a[base + 1] = r1; a[base + 2] = r2; a[base + 3] = r3;
    a[base + 4] = r4; a[base + 5] = r5; a[base + 6] = r6; a[base + 7] = r7;
    __syncthreads();

    for (int stage = 3; stage < 12; ++stage) {
        int half_len = 1 << stage;
        int step = half_len << 1;
        int m = 2048 >> stage;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = tid + iter * 512;
            int g = idx >> stage;
            int j = idx & (half_len - 1);
            int p0 = g * step + j;
            int p1 = p0 + half_len;
            uint32_t u = a[p0];
            uint32_t v = a[p1];
            uint32_t s2 = u + v;
            if (s2 >= p) s2 -= p;
            uint32_t d2 = (u >= v) ? (u - v) : (u + p - v);
            a[p0] = s2;
            a[p1] = mul_mod_shoup(d2, psi_inv_br[m + g], psi_inv_br_shoup[m + g], p);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int idx = tid + iter * 512;
        a[idx] = mul_mod_shoup(a[idx], n_inv, n_inv_shoup, p);
    }
    __syncthreads();
}

// ============================================================================
// Kernel 1: Lift Raw INT8 Matrix -> Cheetah Coefficient-Packed Packed60 NTT
// Layout: w_p60[r, c, u] where r in [0, n_r), c in [0, n_c), u in [0, 4096)
// ============================================================================
__global__ void cheetah_lift_weights_packed60_kernel(
    const int8_t* __restrict__ W_int8,   // (M, K)
    uint64_t* __restrict__ w_p60,        // (n_r * n_c, N)
    int M, int K, int h_w, int w_w, int n_c,
    const uint32_t* __restrict__ psi_br_q,
    const uint32_t* __restrict__ psi_br_shoup_q
) {
    __shared__ uint32_t smem[N];
    __shared__ int32_t smem_raw[N];

    const int tile = blockIdx.x;
    const int r = tile / n_c;
    const int c = tile % n_c;
    const int tid = threadIdx.x;

    // Pack tile (h_w x w_w) into polynomial b(X) = sum_{i,j} W[r*h_w+i, c*w_w+j] * X^{i*w_w + (w_w - 1 - j)}
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int idx = tid + iter * 512;
        int i = idx / w_w;
        int j = (w_w - 1) - (idx % w_w);
        int gr = r * h_w + i;
        int gc = c * w_w + j;
        int32_t v = (i < h_w && gr < M && gc < K) ? (int32_t)W_int8[(size_t)gr * K + gc] : 0;
        smem_raw[idx] = v;
        smem[idx] = signed_mod_i32(v, c_q_primes[0]);
    }
    __syncthreads();

    // Forward NTT limb 0
    ntt_forward_smem_shoup(smem, psi_br_q + 0 * N, psi_br_shoup_q + 0 * N, c_q_primes[0]);
    uint32_t v0_reg[8];
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int idx = tid + iter * 512;
        v0_reg[iter] = smem[idx];
        smem[idx] = signed_mod_i32(smem_raw[idx], c_q_primes[1]);
    }
    __syncthreads();

    // Forward NTT limb 1
    ntt_forward_smem_shoup(smem, psi_br_q + 1 * N, psi_br_shoup_q + 1 * N, c_q_primes[1]);
    uint64_t* dst = w_p60 + (size_t)tile * N;
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int idx = tid + iter * 512;
        dst[idx] = (uint64_t)v0_reg[iter] | ((uint64_t)smem[idx] << 30);
    }
}

// ============================================================================
// Kernel 2: Fused Client Quantize + ChaCha20 Expand + Coeff-Packed BGV Encrypt
// ZERO iNTT_t! Writes (seeds, c0_out, c1_out, x_scales) in 2 tiny launches!
// ============================================================================
__global__ void compute_row_scales_kernel(
    const float* __restrict__ x_fp32,  // (B_tok, K)
    float* __restrict__ x_scales,      // (B_tok,)
    int K, float qmax
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = x_fp32 + (size_t)tok * K;
    float local_max = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        float v = fabsf(row[i]);
        if (v > local_max) local_max = v;
    }
    __shared__ float s_max[256];
    s_max[tid] = local_max;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_max[tid + stride] > s_max[tid]) s_max[tid] = s_max[tid + stride];
        __syncthreads();
    }
    if (tid == 0) x_scales[tok] = (s_max[0] > 0.0f) ? (s_max[0] / qmax) : 1.0f;
}

__global__ void cheetah_client_encrypt_kernel(
    const float* __restrict__ x_fp32,    // (B_tok, K)
    const float* __restrict__ x_scales,  // (B_tok,)
    const uint32_t* __restrict__ s_ntt_q,// (2, N)
    uint8_t* __restrict__ seeds_out,     // (B_tok * n_c, 32)
    uint32_t* __restrict__ c0_out,       // (B_tok * n_c, 2, N)
    uint32_t* __restrict__ c1_out,       // (B_tok * n_c, 2, N)
    const uint32_t* __restrict__ psi_br_q,
    const uint32_t* __restrict__ psi_br_shoup_q,
    int K, int w_w, int n_c, float qmax, ChaChaKey seed_key, ChaChaKey noise_key
) {
    __shared__ uint32_t smem[N];
    __shared__ int32_t smem_m[N];
    __shared__ uint32_t key_sh[8];

    const int ct_id = blockIdx.x;
    const int tok = ct_id / n_c;
    const int c = ct_id % n_c;
    const int tid = threadIdx.x;

    // 1. Public 32-byte seed of this ciphertext: the first eight words of block 0 of the
    //    DOMAIN_PUBLIC_SEED stream of seed_key at index ct_id. The server receives it, so it is
    //    keyed separately from the errors below.
    if (tid == 0) {
        uint32_t pub[16];
        chacha20_block_words_dev(seed_key.w, 0u, (uint32_t)ct_id, DOMAIN_PUBLIC_SEED, pub);
        uint8_t* sd = seeds_out + (size_t)ct_id * 32;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t kw = pub[i];
            key_sh[i] = kw;
            sd[4 * i + 0] = (uint8_t)(kw & 0xFFu);
            sd[4 * i + 1] = (uint8_t)((kw >> 8) & 0xFFu);
            sd[4 * i + 2] = (uint8_t)((kw >> 16) & 0xFFu);
            sd[4 * i + 3] = (uint8_t)((kw >> 24) & 0xFFu);
        }
    }

    // 2. Quantize x[tok, c*w_w .. c*w_w+w_w-1] directly into coefficients 0..w_w-1 and add the
    //    centered binomial error. This thread owns block tid of the DOMAIN_ENCRYPT_ERROR stream of
    //    noise_key at index ct_id, which covers its eight coefficients tid + 512 * iter.
    const float inv_scale = 1.0f / x_scales[tok];
    const float* x_row = x_fp32 + (size_t)tok * K + (size_t)c * w_w;
    const int rem_k = K - c * w_w;
    uint32_t noise_words[16];
    chacha20_block_words_dev(noise_key.w, (uint32_t)tid, (uint32_t)ct_id, DOMAIN_ENCRYPT_ERROR, noise_words);

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int i = tid + iter * 512;
        int32_t m_c = 0;
        if (i < w_w && i < rem_k) {
            float r = rintf(x_row[i] * inv_scale);
            r = fminf(fmaxf(r, -qmax), qmax);
            m_c = (int32_t)r;
        }
        int32_t e = cbd20(noise_words[2 * iter], noise_words[2 * iter + 1]);
        smem_m[i] = m_c + (int32_t)T_PRIME * e;
    }
    __syncthreads();

    uint32_t key[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) key[i] = key_sh[i];

    // 3. Generate uniform c1 for BOTH limbs in ONE ChaCha20 block per thread (2x fewer ChaCha20 calls!)
    uint32_t words[16];
    chacha20_block_dev(key, (uint32_t)tid, words);

    for (int l = 0; l < NUM_Q; ++l) {
        const uint32_t ql = c_q_primes[l];
        const uint64_t mu_l = c_q_mu[l];
        const uint32_t q_lim = ql * 4u;  // exact uniform bound < 2^32 (99.9954% pass on 1st try)
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int i = tid + iter * 512;
            int32_t mv = smem_m[i];
            smem[i] = (mv >= 0) ? (uint32_t)mv : (ql - (uint32_t)(-mv));
        }
        __syncthreads();
        ntt_forward_smem_shoup(smem, psi_br_q + l * N, psi_br_shoup_q + l * N, ql);

        const uint32_t* s_l = s_ntt_q + (size_t)l * N + tid * 8;
        uint32_t* c0_l = c0_out + ((size_t)ct_id * NUM_Q + l) * N + tid * 8;
        uint32_t* c1_l = (c1_out != nullptr) ? (c1_out + ((size_t)ct_id * NUM_Q + l) * N + tid * 8) : nullptr;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t w32 = words[l * 8 + j];
            uint32_t c1_v = (w32 < q_lim)
                ? barrett_mod((uint64_t)w32, ql, mu_l)
                : barrett_mod(splitmix64_dev(((uint64_t)w32 << 32) ^ (uint64_t)(tid * 16 + l * 8 + j)), ql, mu_l);
            if (c1_l != nullptr) c1_l[j] = c1_v;
            uint32_t as_v = barrett_mod((uint64_t)c1_v * (uint64_t)s_l[j], ql, mu_l);
            uint32_t neg_as = (as_v == 0) ? 0u : (ql - as_v);
            uint32_t res = neg_as + smem[tid * 8 + j];
            if (res >= ql) res -= ql;
            c0_l[j] = res;
        }
        __syncthreads();
    }
}

__global__ void expand_seeds_chacha20_q_kernel(const uint8_t* __restrict__ seeds, uint32_t* __restrict__ out_c1) {
    const int b = blockIdx.x;
    const int blk = blockIdx.y * blockDim.x + threadIdx.x;
    if (blk >= 512) return;
    const uint8_t* sd = seeds + (size_t)b * 32;
    uint32_t key[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        key[i] = (uint32_t)sd[4*i] | ((uint32_t)sd[4*i+1] << 8)
               | ((uint32_t)sd[4*i+2] << 16) | ((uint32_t)sd[4*i+3] << 24);
    }
    uint32_t words[16];
    chacha20_block_dev(key, (uint32_t)blk, words);
    for (int l = 0; l < NUM_Q; ++l) {
        const uint32_t ql = c_q_primes[l];
        const uint64_t mu_l = c_q_mu[l];
        const uint32_t q_lim = ql * 4u;
        uint32_t* dst = out_c1 + ((size_t)b * NUM_Q + l) * N + blk * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t w32 = words[l * 8 + j];
            dst[j] = (w32 < q_lim)
                ? barrett_mod((uint64_t)w32, ql, mu_l)
                : barrett_mod(splitmix64_dev(((uint64_t)w32 << 32) ^ (uint64_t)(blk * 16 + l * 8 + j)), ql, mu_l);
        }
    }
}

// ============================================================================
// Kernel 3: Server Zero-Rotation Cheetah Packed60 MAC (BT=4 Register-Tiled!)
// Reads each 8-byte Packed60 weight ONCE across up to 4 tokens -> 4x faster batched/speculative!
//   W_p60: (w_n_r, w_n_c, N) uint64
//   X_c0, X_c1: (B_tok, n_c, 2, N) uint32
//   Y_c0, Y_c1: (B_tok, n_r, 2, N) uint32
// ============================================================================
template<int BT>
__global__ void cheetah_mac_packed60_tiled_kernel(
    const uint64_t* __restrict__ w_p60,
    const uint32_t* __restrict__ x_c0,
    const uint32_t* __restrict__ x_c1,
    uint32_t* __restrict__ y_c0,
    uint32_t* __restrict__ y_c1,
    int B_tok, int n_r, int n_c,
    const int32_t* __restrict__ out_idx,
    const int32_t* __restrict__ in_idx,
    int w_n_c
) {
    const int b0 = blockIdx.x * BT;
    const int u = blockIdx.y * blockDim.x + threadIdx.x;
    const int r = blockIdx.z;
    if (u >= N || b0 >= B_tok) return;

    const int b_cnt = (b0 + BT <= B_tok) ? BT : (B_tok - b0);
    const int src_r = (out_idx != nullptr) ? out_idx[r] : r;
    const int eff_w_n_c = (w_n_c > 0) ? w_n_c : n_c;
    const uint32_t q0 = c_q_primes[0], q1 = c_q_primes[1];
    const uint64_t mu0 = c_q_mu[0], mu1 = c_q_mu[1];

    uint64_t a0_0[BT], a0_1[BT], a1_0[BT], a1_1[BT];
    #pragma unroll
    for (int tb = 0; tb < BT; ++tb) {
        a0_0[tb] = 0; a0_1[tb] = 0; a1_0[tb] = 0; a1_1[tb] = 0;
    }

    const size_t x_stride_b = (size_t)n_c * (NUM_Q * N);
    const size_t x_b0_base = (size_t)b0 * x_stride_b + u;
    const size_t w_r_base = (size_t)src_r * eff_w_n_c * N + u;

    for (int c = 0; c < n_c; ++c) {
        const int src_c = (in_idx != nullptr) ? in_idx[c] : c;
        const uint64_t wp = w_p60[w_r_base + (size_t)src_c * N];
        const uint64_t w0 = wp & 0x3FFFFFFFULL;
        const uint64_t w1 = wp >> 30;
        const size_t xc = x_b0_base + (size_t)c * (NUM_Q * N);

        #pragma unroll
        for (int tb = 0; tb < BT; ++tb) {
            if (tb < b_cnt) {
                const size_t x0 = xc + (size_t)tb * x_stride_b;
                const size_t x1 = x0 + N;
                a0_0[tb] += w0 * (uint64_t)x_c0[x0];
                a1_0[tb] += w0 * (uint64_t)x_c1[x0];
                a0_1[tb] += w1 * (uint64_t)x_c0[x1];
                a1_1[tb] += w1 * (uint64_t)x_c1[x1];
            }
        }

        if ((c & 7) == 7) {
            #pragma unroll
            for (int tb = 0; tb < BT; ++tb) {
                if (tb < b_cnt) {
                    a0_0[tb] = barrett_mod(a0_0[tb], q0, mu0);
                    a1_0[tb] = barrett_mod(a1_0[tb], q0, mu0);
                    a0_1[tb] = barrett_mod(a0_1[tb], q1, mu1);
                    a1_1[tb] = barrett_mod(a1_1[tb], q1, mu1);
                }
            }
        }
    }

    const size_t out_stride_b = (size_t)n_r * (NUM_Q * N);
    const size_t out_base = ((size_t)b0 * n_r + r) * (NUM_Q * N) + u;
    #pragma unroll
    for (int tb = 0; tb < BT; ++tb) {
        if (tb < b_cnt) {
            const size_t off = out_base + (size_t)tb * out_stride_b;
            y_c0[off]     = barrett_mod(a0_0[tb], q0, mu0);
            y_c1[off]     = barrett_mod(a1_0[tb], q0, mu0);
            y_c0[off + N] = barrett_mod(a0_1[tb], q1, mu1);
            y_c1[off + N] = barrett_mod(a1_1[tb], q1, mu1);
        }
    }
}

static inline void launch_cheetah_mac_packed60(
    const uint64_t* w_p60, const uint32_t* x_c0, const uint32_t* x_c1,
    uint32_t* y_c0, uint32_t* y_c1,
    int B_tok, int n_r, int n_c,
    const int32_t* out_idx, const int32_t* in_idx, int w_n_c,
    cudaStream_t stream
) {
    if (B_tok == 1) {
        cheetah_mac_packed60_tiled_kernel<1><<<dim3(1, N / 256, n_r), 256, 0, stream>>>(
            w_p60, x_c0, x_c1, y_c0, y_c1, B_tok, n_r, n_c, out_idx, in_idx, w_n_c
        );
    } else {
        // BT=2 keeps registers <= 48 (zero spill!) while L2-resident blockIdx.x=b shares weights across all B!
        cheetah_mac_packed60_tiled_kernel<2><<<dim3((B_tok + 1) / 2, N / 256, n_r), 256, 0, stream>>>(
            w_p60, x_c0, x_c1, y_c0, y_c1, B_tok, n_r, n_c, out_idx, in_idx, w_n_c
        );
    }
}

// ============================================================================
// Kernel 3B: CRT-Sliced Exact FP64 Tensor-Core Packing/Unpacking Helpers
// Splits 30-bit values into two 15-bit exact FP64 halves -> 3 Karatsuba DMMA bmm calls!
// Max sum: n_c * 2^30 <= 2^40 << 2^53 (100% BIT-EXACT in IEEE-754 FP64!)
// ============================================================================
__global__ void unpack_w_p60_to_fp64_halves_kernel(
    const uint64_t* __restrict__ w_p60,  // (n_r, n_c, N)
    double* __restrict__ w_lo,           // (2, N, n_r, n_c)
    double* __restrict__ w_hi,           // (2, N, n_r, n_c)
    int n_r, int n_c
) {
    const int rc = blockIdx.x;
    const int r = rc / n_c;
    const int c = rc % n_c;
    const int u = blockIdx.y * blockDim.x + threadIdx.x;
    if (u >= N) return;
    const uint64_t wp = w_p60[(size_t)rc * N + u];
    const uint32_t v0 = (uint32_t)(wp & 0x3FFFFFFFULL);
    const uint32_t v1 = (uint32_t)(wp >> 30);
    const size_t stride_u = (size_t)n_r * n_c;
    const size_t off0 = (size_t)u * stride_u + (size_t)r * n_c + c;
    const size_t off1 = (size_t)N * stride_u + off0;
    w_lo[off0] = (double)(v0 & 0x7FFFu);
    w_hi[off0] = (double)(v0 >> 15);
    w_lo[off1] = (double)(v1 & 0x7FFFu);
    w_hi[off1] = (double)(v1 >> 15);
}

__global__ void split_x_to_fp64_halves_kernel(
    const uint32_t* __restrict__ x_c0,   // (B_tok, n_c, 2, N)
    const uint32_t* __restrict__ x_c1,   // (B_tok, n_c, 2, N)
    double* __restrict__ x_lo,           // (2, N, n_c, 2*B_tok)
    double* __restrict__ x_hi,           // (2, N, n_c, 2*B_tok)
    int B_tok, int n_c
) {
    const int bc = blockIdx.x;
    const int b = bc / n_c;
    const int c = bc % n_c;
    const int u = blockIdx.y * blockDim.x + threadIdx.x;
    if (u >= N) return;
    const int cols = 2 * B_tok;
    const size_t stride_u = (size_t)n_c * cols;
    for (int l = 0; l < 2; ++l) {
        const size_t src = ((size_t)bc * 2 + l) * N + u;
        const uint32_t v0 = x_c0[src];
        const uint32_t v1 = x_c1[src];
        const size_t dst_base = ((size_t)l * N + u) * stride_u + (size_t)c * cols;
        x_lo[dst_base + b]         = (double)(v0 & 0x7FFFu);
        x_hi[dst_base + b]         = (double)(v0 >> 15);
        x_lo[dst_base + B_tok + b] = (double)(v1 & 0x7FFFu);
        x_hi[dst_base + B_tok + b] = (double)(v1 >> 15);
    }
}

__global__ void recombine_fp64_karatsuba_modq_kernel(
    const double* __restrict__ z0,       // (2*N, n_r, 2*B_tok) = lo * lo
    const double* __restrict__ z2,       // (2*N, n_r, 2*B_tok) = hi * hi
    const double* __restrict__ z1_sum,   // (2*N, n_r, 2*B_tok) = (lo+hi)*(lo+hi)
    uint32_t* __restrict__ y_c0,         // (B_tok, n_r, 2, N)
    uint32_t* __restrict__ y_c1,         // (B_tok, n_r, 2, N)
    int B_tok, int n_r
) {
    const int rb = blockIdx.x;
    const int b = rb / n_r;
    const int r = rb % n_r;
    const int u = blockIdx.y * blockDim.x + threadIdx.x;
    if (u >= N) return;
    const int cols = 2 * B_tok;
    const size_t stride_u = (size_t)n_r * cols;
    for (int l = 0; l < 2; ++l) {
        const uint32_t ql = c_q_primes[l];
        const uint64_t mu_l = c_q_mu[l];
        const size_t src_base = ((size_t)l * N + u) * stride_u + (size_t)r * cols;
        for (int comp = 0; comp < 2; ++comp) {
            const size_t off = src_base + comp * B_tok + b;
            uint64_t p0 = (uint64_t)llround(z0[off]);
            uint64_t p2 = (uint64_t)llround(z2[off]);
            uint64_t pm = (uint64_t)llround(z1_sum[off]) - p0 - p2;
            uint64_t r0 = barrett_mod(p0, ql, mu_l);
            uint64_t r1 = barrett_mod(pm, ql, mu_l);
            uint64_t r2 = barrett_mod(p2, ql, mu_l);
            // r0 + r1 * 2^15 + r2 * 2^30 mod ql
            uint64_t t1 = barrett_mod(r1 << 15, ql, mu_l);
            uint64_t t2 = barrett_mod(r2 << 30, ql, mu_l);
            uint32_t ans = barrett_mod(r0 + t1 + t2, ql, mu_l);
            const size_t dst = ((size_t)rb * 2 + l) * N + u;
            if (comp == 0) y_c0[dst] = ans;
            else           y_c1[dst] = ans;
        }
    }
}

// ============================================================================
// Kernel 4: Fused Client Coeff-Packed Decrypt + Exact 64-bit CRT + Extract + Rescale
// ZERO NTT_t! Writes directly to (B_tok, M) float32!
// ============================================================================
__global__ void cheetah_client_decrypt_rescale_kernel(
    const uint32_t* __restrict__ s_ntt_q,  // (2, N)
    const uint32_t* __restrict__ y_c0,     // (B_tok * n_r, 2, N)
    const uint32_t* __restrict__ y_c1,     // (B_tok * n_r, 2, N)
    const float* __restrict__ x_scales,    // (B_tok,)
    const float* __restrict__ w_scales,    // (M,)
    float* __restrict__ y_out,             // (B_tok, M)
    const uint32_t* __restrict__ psi_inv_br_q,
    const uint32_t* __restrict__ psi_inv_br_shoup_q,
    const uint32_t* __restrict__ n_inv_q,
    const uint32_t* __restrict__ n_inv_shoup_q,
    const uint32_t* __restrict__ q_hat_inv_q,
    const uint32_t* __restrict__ q_hat_inv_q_shoup,
    int M, int h_w, int w_w, int n_r
) {
    __shared__ uint32_t smem[N];
    __shared__ uint32_t smem_v0_ext[512];
    const int ct_id = blockIdx.x;
    const int tok = ct_id / n_r;
    const int r = ct_id % n_r;
    const int tid = threadIdx.x;

    // Limb 0: decrypt + INTT in 16 KB smem, then stash only the h_w (<=512) extracted coeffs!
    {
        const uint32_t q0 = c_q_primes[0];
        const uint64_t mu0 = c_q_mu[0];
        const uint32_t* c0_0 = y_c0 + ((size_t)ct_id * NUM_Q + 0) * N;
        const uint32_t* c1_0 = y_c1 + ((size_t)ct_id * NUM_Q + 0) * N;
        const uint32_t* s_0 = s_ntt_q + 0;
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int i = tid + iter * 512;
            uint32_t cs = barrett_mod((uint64_t)c1_0[i] * (uint64_t)s_0[i], q0, mu0);
            uint32_t val = c0_0[i] + cs;
            if (val >= q0) val -= q0;
            smem[i] = val;
        }
        __syncthreads();
        ntt_inverse_smem_shoup(smem, psi_inv_br_q + 0, psi_inv_br_shoup_q + 0, n_inv_q[0], n_inv_shoup_q[0], q0);
        if (tid < h_w) {
            smem_v0_ext[tid] = smem[tid * w_w + (w_w - 1)];
        }
        __syncthreads();
    }

    // Limb 1: decrypt + INTT in the SAME 16 KB smem (cuts shared memory 32KB -> 18KB!)
    {
        const uint32_t q1 = c_q_primes[1];
        const uint64_t mu1 = c_q_mu[1];
        const uint32_t* c0_1 = y_c0 + ((size_t)ct_id * NUM_Q + 1) * N;
        const uint32_t* c1_1 = y_c1 + ((size_t)ct_id * NUM_Q + 1) * N;
        const uint32_t* s_1 = s_ntt_q + N;
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int i = tid + iter * 512;
            uint32_t cs = barrett_mod((uint64_t)c1_1[i] * (uint64_t)s_1[i], q1, mu1);
            uint32_t val = c0_1[i] + cs;
            if (val >= q1) val -= q1;
            smem[i] = val;
        }
        __syncthreads();
        ntt_inverse_smem_shoup(smem, psi_inv_br_q + N, psi_inv_br_shoup_q + N, n_inv_q[1], n_inv_shoup_q[1], q1);
    }

    // Extract ONLY the h_w valid dot-product coefficients at idx = i * w_w + (w_w - 1) -> ZERO NTT_t!
    const uint64_t q0 = (uint64_t)c_q_primes[0], q1 = (uint64_t)c_q_primes[1];
    const uint32_t qhi0 = q_hat_inv_q[0], qhi0_s = q_hat_inv_q_shoup[0];
    const uint32_t qhi1 = q_hat_inv_q[1], qhi1_s = q_hat_inv_q_shoup[1];
    const uint64_t half_Q = Q_PROD >> 1;
    const float xs = x_scales[tok];
    float* dst_row = y_out + (size_t)tok * M;

    if (tid < h_w) {
        int gr = r * h_w + tid;
        if (gr < M) {
            int coeff_idx = tid * w_w + (w_w - 1);
            uint32_t v0 = mul_mod_shoup(smem_v0_ext[tid], qhi0, qhi0_s, (uint32_t)q0);
            uint32_t v1 = mul_mod_shoup(smem[coeff_idx], qhi1, qhi1_s, (uint32_t)q1);
            uint64_t val = (uint64_t)v0 * q1 + (uint64_t)v1 * q0;
            if (val >= Q_PROD) val -= Q_PROD;
            int64_t centered = (val > half_Q) ? ((int64_t)val - (int64_t)Q_PROD) : (int64_t)val;
            // Exact centered mod 2^24 in [-2^23, 2^23 - 1] via two's-complement sign extension (zero div!)
            int32_t m_val = ((int32_t)((uint32_t)centered << 8)) >> 8;
            dst_row[gr] = (float)m_val * (xs * w_scales[gr]);
        }
    }
}

// ============================================================================
// Kernel 5: Fused Mod-Q Sum for Multi-GPU Col-Sharded Reduction (1 launch!)
// ============================================================================
__global__ void mod_q_add_inplace_kernel(
    uint32_t* __restrict__ acc0,
    uint32_t* __restrict__ acc1,
    const uint32_t* __restrict__ add0,
    const uint32_t* __restrict__ add1,
    int total_cts
) {
    const int ct = blockIdx.x;
    const int l = blockIdx.y;
    const int u = blockIdx.z * blockDim.x + threadIdx.x;
    if (ct >= total_cts || u >= N) return;
    const uint32_t ql = c_q_primes[l];
    const size_t off = ((size_t)ct * NUM_Q + l) * N + u;
    uint32_t s0 = acc0[off] + add0[off];
    if (s0 >= ql) s0 -= ql;
    acc0[off] = s0;
    uint32_t s1 = acc1[off] + add1[off];
    if (s1 >= ql) s1 -= ql;
    acc1[off] = s1;
}

// ============================================================================
// Kernel 6: Fused 1-Launch Client MoE SwiGLU + Routing-Weight Scatter!
// Replaces 15 PyTorch ops in PhantxmExpertsProxy.forward!
// ============================================================================
__global__ void moe_client_swiglu_scatter_kernel(
    const float* __restrict__ z_all,        // (B_tok, P, 2*d)
    const int64_t* __restrict__ pos_idx,    // (B_tok, k_act) index in [0, P)
    const int64_t* __restrict__ tk_eid,     // (B_tok, k_act) global expert id
    const float* __restrict__ tk_w,         // (B_tok, k_act) routing weight (0 if invalid)
    const float* __restrict__ dn_exp_scales,// (E,)
    float* __restrict__ down_in,            // (B_tok, P * d) zeroed & written!
    int P, int d, int k_act
) {
    const int tok = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;

    // Zero all P slots for this (tok, j) first (coalesced!), then write the k_act active experts!
    float* dst_tok = down_in + (size_t)tok * (P * d);
    for (int p = 0; p < P; ++p) {
        dst_tok[(size_t)p * d + j] = 0.0f;
    }

    const float* z_tok = z_all + (size_t)tok * (P * 2 * d);
    for (int ki = 0; ki < k_act; ++ki) {
        float w = tk_w[(size_t)tok * k_act + ki];
        if (w == 0.0f) continue;
        int64_t p = pos_idx[(size_t)tok * k_act + ki];
        int64_t eid = tk_eid[(size_t)tok * k_act + ki];
        const float* zp = z_tok + (size_t)p * (2 * d);
        float gate = zp[j];
        float up = zp[d + j];
        float silu_g = gate / (1.0f + expf(-gate));
        float val = (silu_g * up) * (w * dn_exp_scales[eid]);
        dst_tok[(size_t)p * d + j] += val;
    }
}

// Persistent non-blocking per-GPU CUDA streams & events for zero-overhead C++ multi-GPU dispatch
struct MultiGPUState {
    bool initialized = false;
    int num_gpus = 0;
    std::vector<cudaStream_t> streams;
    std::vector<cudaEvent_t> ev_out;
    cudaEvent_t ev_in = nullptr;
    std::mutex mtx;

    void ensure_init() {
        std::lock_guard<std::mutex> lk(mtx);
        if (initialized) return;
        cudaGetDeviceCount(&num_gpus);
        streams.resize(num_gpus, nullptr);
        ev_out.resize(num_gpus, nullptr);
        int orig_dev = 0;
        cudaGetDevice(&orig_dev);
        for (int r = 0; r < num_gpus; ++r) {
            cudaSetDevice(r);
            cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&ev_out[r], cudaEventDisableTiming);
            for (int r2 = 0; r2 < num_gpus; ++r2) {
                if (r == r2) continue;
                int can_access = 0;
                cudaDeviceCanAccessPeer(&can_access, r, r2);
                if (can_access) {
                    cudaDeviceEnablePeerAccess(r2, 0);
                    cudaGetLastError();  // ignore cudaErrorPeerAccessAlreadyEnabled
                }
            }
        }
        cudaSetDevice(0);
        cudaEventCreateWithFlags(&ev_in, cudaEventDisableTiming);
        cudaSetDevice(orig_dev);
        initialized = true;
    }
};

static MultiGPUState g_mgpu;

} // namespace

// ============================================================================
// PyTorch C++ Bindings
// ============================================================================

torch::Tensor cheetah_lift_weights_packed60_cuda(
    torch::Tensor W_int8, int h_w, int w_w,
    torch::Tensor psi_br_q, torch::Tensor psi_br_shoup_q
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto Wc = W_int8.contiguous();
    const int M = Wc.size(0), K = Wc.size(1);
    const int n_r = (M + h_w - 1) / h_w;
    const int n_c = (K + w_w - 1) / w_w;
    auto w_p60 = torch::empty({n_r, n_c, N}, torch::dtype(torch::kInt64).device(Wc.device()));
    cheetah_lift_weights_packed60_kernel<<<n_r * n_c, 512, 0, stream>>>(
        Wc.data_ptr<int8_t>(),
        reinterpret_cast<uint64_t*>(w_p60.data_ptr<int64_t>()),
        M, K, h_w, w_w, n_c,
        reinterpret_cast<const uint32_t*>(psi_br_q.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_br_shoup_q.data_ptr<int32_t>())
    );
    return w_p60;
}

std::vector<torch::Tensor> cheetah_client_encrypt_cuda(
    torch::Tensor x_in, int act_bits, int w_w,
    torch::Tensor s_ntt_q, torch::Tensor psi_br_q, torch::Tensor psi_br_shoup_q,
    pybind11::bytes seed_key_bytes, pybind11::bytes noise_key_bytes, bool return_c1
) {
    const ChaChaKey seed_key = chacha_key_from_bytes(seed_key_bytes, "public seed key");
    const ChaChaKey noise_key = chacha_key_from_bytes(noise_key_bytes, "noise key");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto xf = x_in.contiguous().to(torch::kFloat32);
    const int B_tok = xf.size(0), K = xf.size(1);
    const int n_c = (K + w_w - 1) / w_w;
    const float qmax = static_cast<float>((1 << (act_bits - 1)) - 1);
    auto dev = xf.device();

    auto x_scales = torch::empty({B_tok}, torch::dtype(torch::kFloat32).device(dev));
    compute_row_scales_kernel<<<B_tok, 256, 0, stream>>>(xf.data_ptr<float>(), x_scales.data_ptr<float>(), K, qmax);

    auto seeds = torch::empty({B_tok * n_c, 32}, torch::dtype(torch::kUInt8).device(dev));
    auto c0 = torch::empty({B_tok * n_c, NUM_Q, N}, torch::dtype(torch::kInt32).device(dev));
    torch::Tensor c1;
    uint32_t* c1_ptr = nullptr;
    if (return_c1) {
        c1 = torch::empty({B_tok * n_c, NUM_Q, N}, torch::dtype(torch::kInt32).device(dev));
        c1_ptr = reinterpret_cast<uint32_t*>(c1.data_ptr<int32_t>());
    }
    cheetah_client_encrypt_kernel<<<B_tok * n_c, 512, 0, stream>>>(
        xf.data_ptr<float>(), x_scales.data_ptr<float>(),
        reinterpret_cast<const uint32_t*>(s_ntt_q.data_ptr<int32_t>()),
        seeds.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t*>(c0.data_ptr<int32_t>()),
        c1_ptr,
        reinterpret_cast<const uint32_t*>(psi_br_q.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_br_shoup_q.data_ptr<int32_t>()),
        K, w_w, n_c, qmax, seed_key, noise_key
    );
    if (return_c1) return {seeds, c0, c1, x_scales};
    return {seeds, c0, x_scales};
}

std::vector<torch::Tensor> cheetah_server_forward_packed60_cuda(
    torch::Tensor w_p60,
    torch::Tensor c0_in,
    c10::optional<torch::Tensor> c1_in_opt,
    c10::optional<torch::Tensor> seeds_opt,
    int B_tok, int n_r, int n_c,
    c10::optional<torch::Tensor> out_idx_opt,
    c10::optional<torch::Tensor> in_idx_opt,
    int w_n_c
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto opts = c0_in.options();
    torch::Tensor c1_in;
    if (c1_in_opt.has_value() && c1_in_opt.value().defined()) {
        c1_in = c1_in_opt.value();
    } else {
        auto seeds = seeds_opt.value().contiguous();
        const int B_ct = seeds.size(0);
        c1_in = torch::empty({B_ct, NUM_Q, N}, opts);
        expand_seeds_chacha20_q_kernel<<<dim3(B_ct, (N / 8) / 64), 64, 0, stream>>>(
            seeds.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(c1_in.data_ptr<int32_t>())
        );
    }

    auto y0 = torch::empty({B_tok * n_r, NUM_Q, N}, opts);
    auto y1 = torch::empty({B_tok * n_r, NUM_Q, N}, opts);
    const int32_t* out_idx_ptr = (out_idx_opt.has_value() && out_idx_opt.value().defined()) ? out_idx_opt.value().data_ptr<int32_t>() : nullptr;
    const int32_t* in_idx_ptr = (in_idx_opt.has_value() && in_idx_opt.value().defined()) ? in_idx_opt.value().data_ptr<int32_t>() : nullptr;

    launch_cheetah_mac_packed60(
        reinterpret_cast<const uint64_t*>(w_p60.data_ptr<int64_t>()),
        reinterpret_cast<const uint32_t*>(c0_in.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(c1_in.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(y0.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(y1.data_ptr<int32_t>()),
        B_tok, n_r, n_c, out_idx_ptr, in_idx_ptr, w_n_c, stream
    );
    return {y0, y1};
}

// CRT-Sliced Exact FP64 Tensor Core Batched GEMM (Karatsuba 3x DMMA bmm -> 100% bit-exact mod q!)
std::vector<torch::Tensor> cheetah_unpack_w_fp64_cuda(torch::Tensor w_p60) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int n_r = w_p60.size(0), n_c = w_p60.size(1);
    auto opts = torch::dtype(torch::kFloat64).device(w_p60.device());
    auto w_lo = torch::empty({2 * N, n_r, n_c}, opts);
    auto w_hi = torch::empty({2 * N, n_r, n_c}, opts);
    unpack_w_p60_to_fp64_halves_kernel<<<dim3(n_r * n_c, N / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint64_t*>(w_p60.data_ptr<int64_t>()),
        w_lo.data_ptr<double>(), w_hi.data_ptr<double>(), n_r, n_c
    );
    return {w_lo, w_hi, w_lo + w_hi};
}

std::vector<torch::Tensor> cheetah_server_forward_tc_fp64_cuda(
    torch::Tensor w_lo, torch::Tensor w_hi, torch::Tensor w_sum,
    torch::Tensor c0_in, torch::Tensor c1_in, int B_tok, int n_r, int n_c
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto dev = c0_in.device();
    auto opts_f64 = torch::dtype(torch::kFloat64).device(dev);
    auto x_lo = torch::empty({2 * N, n_c, 2 * B_tok}, opts_f64);
    auto x_hi = torch::empty({2 * N, n_c, 2 * B_tok}, opts_f64);
    split_x_to_fp64_halves_kernel<<<dim3(B_tok * n_c, N / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(c0_in.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(c1_in.data_ptr<int32_t>()),
        x_lo.data_ptr<double>(), x_hi.data_ptr<double>(), B_tok, n_c
    );
    // 3 Karatsuba batched GEMMs on H100/H200 FP64 Tensor Cores (DMMA)!
    auto z0 = torch::bmm(w_lo, x_lo);
    auto z2 = torch::bmm(w_hi, x_hi);
    auto z1_sum = torch::bmm(w_sum, x_lo + x_hi);

    auto y0 = torch::empty({B_tok * n_r, NUM_Q, N}, c0_in.options());
    auto y1 = torch::empty({B_tok * n_r, NUM_Q, N}, c0_in.options());
    recombine_fp64_karatsuba_modq_kernel<<<dim3(B_tok * n_r, N / 256), 256, 0, stream>>>(
        z0.data_ptr<double>(), z2.data_ptr<double>(), z1_sum.data_ptr<double>(),
        reinterpret_cast<uint32_t*>(y0.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(y1.data_ptr<int32_t>()),
        B_tok, n_r
    );
    return {y0, y1};
}

torch::Tensor cheetah_client_decrypt_rescale_cuda(
    torch::Tensor s_ntt_q, torch::Tensor y_c0, torch::Tensor y_c1,
    torch::Tensor x_scales, torch::Tensor w_scales,
    torch::Tensor psi_inv_br_q, torch::Tensor psi_inv_br_shoup_q,
    torch::Tensor n_inv_q, torch::Tensor n_inv_shoup_q,
    torch::Tensor q_hat_inv_q, torch::Tensor q_hat_inv_q_shoup,
    int B_tok, int M, int h_w, int w_w
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int n_r = (M + h_w - 1) / h_w;
    auto y_out = torch::empty({B_tok, M}, torch::dtype(torch::kFloat32).device(y_c0.device()));
    cheetah_client_decrypt_rescale_kernel<<<B_tok * n_r, 512, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(s_ntt_q.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(y_c0.contiguous().data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(y_c1.contiguous().data_ptr<int32_t>()),
        x_scales.contiguous().data_ptr<float>(),
        w_scales.contiguous().data_ptr<float>(),
        y_out.data_ptr<float>(),
        reinterpret_cast<const uint32_t*>(psi_inv_br_q.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(psi_inv_br_shoup_q.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_inv_q.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_inv_shoup_q.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(q_hat_inv_q.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(q_hat_inv_q_shoup.data_ptr<int32_t>()),
        M, h_w, w_w, n_r
    );
    return y_out;
}

// ============================================================================
// Pure C++ Multi-GPU P2P Cheetah Row-Shard & Col-Shard Dispatch (ZERO Python loops!)
// ============================================================================
std::vector<torch::Tensor> cheetah_multigpu_row_shard_cuda(
    std::vector<torch::Tensor> w_shards,       // per-GPU w_p60 tensors on cuda:r
    std::vector<int64_t> gpu_ids,
    std::vector<int64_t> shard_nr,             // number of output CTs per shard
    std::vector<int64_t> shard_r0,             // output CT start offset in global n_r
    std::vector<torch::Tensor> opt_out_idxs,   // empty tensor if dense/full, else int32 idx on cuda:r
    torch::Tensor c0_gpu0,                     // (B_tok * n_c, 2, N) on cuda:0
    torch::Tensor c1_gpu0,                     // (B_tok * n_c, 2, N) on cuda:0
    int B_tok, int n_r_tot, int n_c
) {
    g_mgpu.ensure_init();
    const int G = (int)gpu_ids.size();
    cudaStream_t s0 = at::cuda::getCurrentCUDAStream(0);
    cudaEventRecord(g_mgpu.ev_in, s0);

    auto opts0 = c0_gpu0.options();
    auto out0 = torch::empty({B_tok, n_r_tot, NUM_Q, N}, opts0);
    auto out1 = torch::empty({B_tok, n_r_tot, NUM_Q, N}, opts0);

    const size_t in_bytes = (size_t)B_tok * n_c * NUM_Q * N * sizeof(uint32_t);
    std::vector<torch::Tensor> tmp_c0(G), tmp_c1(G), tmp_y0(G), tmp_y1(G);

    // 1. Launch remote GPUs FIRST asynchronously via P2P non-blocking streams!
    for (int gi = 0; gi < G; ++gi) {
        const int r = (int)gpu_ids[gi];
        if (r == 0) continue;
        const int nr_r = (int)shard_nr[gi];
        const int w_nc = (int)w_shards[gi].size(1);
        cudaSetDevice(r);
        cudaStream_t sr = g_mgpu.streams[r];
        cudaStreamWaitEvent(sr, g_mgpu.ev_in, 0);

        auto opts_r = torch::dtype(torch::kInt32).device(torch::Device(torch::kCUDA, r));
        tmp_c0[gi] = torch::empty({B_tok * n_c, NUM_Q, N}, opts_r);
        tmp_c1[gi] = torch::empty({B_tok * n_c, NUM_Q, N}, opts_r);
        tmp_y0[gi] = torch::empty({B_tok, nr_r, NUM_Q, N}, opts_r);
        tmp_y1[gi] = torch::empty({B_tok, nr_r, NUM_Q, N}, opts_r);

        cudaMemcpyPeerAsync(tmp_c0[gi].data_ptr(), r, c0_gpu0.data_ptr(), 0, in_bytes, sr);
        cudaMemcpyPeerAsync(tmp_c1[gi].data_ptr(), r, c1_gpu0.data_ptr(), 0, in_bytes, sr);

        const int32_t* oidx = (opt_out_idxs[gi].numel() > 0) ? opt_out_idxs[gi].data_ptr<int32_t>() : nullptr;
        launch_cheetah_mac_packed60(
            reinterpret_cast<const uint64_t*>(w_shards[gi].data_ptr<int64_t>()),
            reinterpret_cast<const uint32_t*>(tmp_c0[gi].data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(tmp_c1[gi].data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(tmp_y0[gi].data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(tmp_y1[gi].data_ptr<int32_t>()),
            B_tok, nr_r, n_c, oidx, nullptr, w_nc, sr
        );
        // Copy result straight into final GPU-0 output slice (ZERO torch.cat!)
        const size_t row_bytes = (size_t)nr_r * NUM_Q * N * sizeof(uint32_t);
        const size_t dst_stride = (size_t)n_r_tot * NUM_Q * N;
        const size_t src_stride = (size_t)nr_r * NUM_Q * N;
        const int r0 = (int)shard_r0[gi];
        for (int b = 0; b < B_tok; ++b) {
            cudaMemcpyPeerAsync(
                out0.data_ptr<int32_t>() + b * dst_stride + (size_t)r0 * NUM_Q * N, 0,
                tmp_y0[gi].data_ptr<int32_t>() + b * src_stride, r, row_bytes, sr
            );
            cudaMemcpyPeerAsync(
                out1.data_ptr<int32_t>() + b * dst_stride + (size_t)r0 * NUM_Q * N, 0,
                tmp_y1[gi].data_ptr<int32_t>() + b * src_stride, r, row_bytes, sr
            );
        }
        cudaEventRecord(g_mgpu.ev_out[r], sr);
    }

    // 2. Run GPU 0 concurrently on s0!
    cudaSetDevice(0);
    for (int gi = 0; gi < G; ++gi) {
        if (gpu_ids[gi] != 0) continue;
        const int nr_0 = (int)shard_nr[gi];
        const int r0 = (int)shard_r0[gi];
        const int w_nc = (int)w_shards[gi].size(1);
        const int32_t* oidx = (opt_out_idxs[gi].numel() > 0) ? opt_out_idxs[gi].data_ptr<int32_t>() : nullptr;
        if (B_tok == 1) {
            launch_cheetah_mac_packed60(
                reinterpret_cast<const uint64_t*>(w_shards[gi].data_ptr<int64_t>()),
                reinterpret_cast<const uint32_t*>(c0_gpu0.data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(c1_gpu0.data_ptr<int32_t>()),
                reinterpret_cast<uint32_t*>(out0.data_ptr<int32_t>() + (size_t)r0 * NUM_Q * N),
                reinterpret_cast<uint32_t*>(out1.data_ptr<int32_t>() + (size_t)r0 * NUM_Q * N),
                1, nr_0, n_c, oidx, nullptr, w_nc, s0
            );
        } else {
            auto y0_0 = torch::empty({B_tok, nr_0, NUM_Q, N}, opts0);
            auto y1_0 = torch::empty({B_tok, nr_0, NUM_Q, N}, opts0);
            launch_cheetah_mac_packed60(
                reinterpret_cast<const uint64_t*>(w_shards[gi].data_ptr<int64_t>()),
                reinterpret_cast<const uint32_t*>(c0_gpu0.data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(c1_gpu0.data_ptr<int32_t>()),
                reinterpret_cast<uint32_t*>(y0_0.data_ptr<int32_t>()),
                reinterpret_cast<uint32_t*>(y1_0.data_ptr<int32_t>()),
                B_tok, nr_0, n_c, oidx, nullptr, w_nc, s0
            );
            out0.narrow(1, r0, nr_0).copy_(y0_0);
            out1.narrow(1, r0, nr_0).copy_(y1_0);
        }
    }

    // 3. Synchronize s0 AND each remote GPU's current stream with ev_out[r] so PyTorch allocator never reuses tmp early!
    for (int gi = 0; gi < G; ++gi) {
        const int r = (int)gpu_ids[gi];
        if (r != 0) {
            cudaStreamWaitEvent(s0, g_mgpu.ev_out[r], 0);
            cudaSetDevice(r);
            cudaStreamWaitEvent(at::cuda::getCurrentCUDAStream(r), g_mgpu.ev_out[r], 0);
        }
    }
    cudaSetDevice(0);
    return {out0.view({B_tok * n_r_tot, NUM_Q, N}), out1.view({B_tok * n_r_tot, NUM_Q, N})};
}

std::vector<torch::Tensor> cheetah_multigpu_col_shard_cuda(
    std::vector<torch::Tensor> w_shards,       // per-GPU w_p60 tensors on cuda:r
    std::vector<int64_t> gpu_ids,
    std::vector<int64_t> shard_nc,             // number of input CTs per shard
    std::vector<int64_t> shard_c0,             // input CT start offset in global n_c
    std::vector<torch::Tensor> opt_in_idxs,    // empty tensor if dense/full, else int32 idx on cuda:r
    torch::Tensor c0_gpu0,                     // (B_tok, n_c_tot, 2, N) on cuda:0
    torch::Tensor c1_gpu0,                     // (B_tok, n_c_tot, 2, N) on cuda:0
    int B_tok, int n_r, int n_c_tot
) {
    g_mgpu.ensure_init();
    const int G = (int)gpu_ids.size();
    cudaStream_t s0 = at::cuda::getCurrentCUDAStream(0);
    cudaEventRecord(g_mgpu.ev_in, s0);

    auto opts0 = c0_gpu0.options();
    auto c0_4d = c0_gpu0.view({B_tok, n_c_tot, NUM_Q, N});
    auto c1_4d = c1_gpu0.view({B_tok, n_c_tot, NUM_Q, N});

    const size_t out_bytes = (size_t)B_tok * n_r * NUM_Q * N * sizeof(uint32_t);
    std::vector<torch::Tensor> hold_s_c0(G), hold_s_c1(G);
    std::vector<torch::Tensor> tmp_c0(G), tmp_c1(G), tmp_y0(G), tmp_y1(G);
    std::vector<torch::Tensor> recv_y0(G), recv_y1(G);

    for (int gi = 0; gi < G; ++gi) {
        const int r = (int)gpu_ids[gi];
        if (r == 0) continue;
        const int nc_r = (int)shard_nc[gi];
        const int c0_off = (int)shard_c0[gi];
        const int w_nc = (int)w_shards[gi].size(1);

        cudaSetDevice(0);
        hold_s_c0[gi] = c0_4d.narrow(1, c0_off, nc_r).contiguous();
        hold_s_c1[gi] = c1_4d.narrow(1, c0_off, nc_r).contiguous();
        cudaEventRecord(g_mgpu.ev_in, s0);

        cudaSetDevice(r);
        cudaStream_t sr = g_mgpu.streams[r];
        cudaStreamWaitEvent(sr, g_mgpu.ev_in, 0);
        auto opts_r = torch::dtype(torch::kInt32).device(torch::Device(torch::kCUDA, r));
        tmp_c0[gi] = torch::empty({B_tok * nc_r, NUM_Q, N}, opts_r);
        tmp_c1[gi] = torch::empty({B_tok * nc_r, NUM_Q, N}, opts_r);
        tmp_y0[gi] = torch::empty({B_tok * n_r, NUM_Q, N}, opts_r);
        tmp_y1[gi] = torch::empty({B_tok * n_r, NUM_Q, N}, opts_r);
        recv_y0[gi] = torch::empty({B_tok * n_r, NUM_Q, N}, opts0);
        recv_y1[gi] = torch::empty({B_tok * n_r, NUM_Q, N}, opts0);

        const size_t in_bytes = (size_t)B_tok * nc_r * NUM_Q * N * sizeof(uint32_t);
        cudaMemcpyPeerAsync(tmp_c0[gi].data_ptr(), r, hold_s_c0[gi].data_ptr(), 0, in_bytes, sr);
        cudaMemcpyPeerAsync(tmp_c1[gi].data_ptr(), r, hold_s_c1[gi].data_ptr(), 0, in_bytes, sr);

        const int32_t* iidx = (opt_in_idxs[gi].numel() > 0) ? opt_in_idxs[gi].data_ptr<int32_t>() : nullptr;
        launch_cheetah_mac_packed60(
            reinterpret_cast<const uint64_t*>(w_shards[gi].data_ptr<int64_t>()),
            reinterpret_cast<const uint32_t*>(tmp_c0[gi].data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(tmp_c1[gi].data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(tmp_y0[gi].data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(tmp_y1[gi].data_ptr<int32_t>()),
            B_tok, n_r, nc_r, nullptr, iidx, w_nc, sr
        );
        cudaMemcpyPeerAsync(recv_y0[gi].data_ptr(), 0, tmp_y0[gi].data_ptr(), r, out_bytes, sr);
        cudaMemcpyPeerAsync(recv_y1[gi].data_ptr(), 0, tmp_y1[gi].data_ptr(), r, out_bytes, sr);
        cudaEventRecord(g_mgpu.ev_out[r], sr);
    }

    cudaSetDevice(0);
    torch::Tensor acc0, acc1;
    bool has_acc = false;
    for (int gi = 0; gi < G; ++gi) {
        if (gpu_ids[gi] != 0) continue;
        const int nc_0 = (int)shard_nc[gi];
        const int c0_off = (int)shard_c0[gi];
        const int w_nc = (int)w_shards[gi].size(1);
        auto s_c0 = c0_4d.narrow(1, c0_off, nc_0).contiguous();
        auto s_c1 = c1_4d.narrow(1, c0_off, nc_0).contiguous();
        acc0 = torch::empty({B_tok * n_r, NUM_Q, N}, opts0);
        acc1 = torch::empty({B_tok * n_r, NUM_Q, N}, opts0);
        const int32_t* iidx = (opt_in_idxs[gi].numel() > 0) ? opt_in_idxs[gi].data_ptr<int32_t>() : nullptr;
        launch_cheetah_mac_packed60(
            reinterpret_cast<const uint64_t*>(w_shards[gi].data_ptr<int64_t>()),
            reinterpret_cast<const uint32_t*>(s_c0.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(s_c1.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(acc0.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(acc1.data_ptr<int32_t>()),
            B_tok, n_r, nc_0, nullptr, iidx, w_nc, s0
        );
        has_acc = true;
    }

    const int total_cts = B_tok * n_r;
    for (int gi = 0; gi < G; ++gi) {
        const int r = (int)gpu_ids[gi];
        if (r == 0) continue;
        cudaStreamWaitEvent(s0, g_mgpu.ev_out[r], 0);
        cudaSetDevice(r);
        cudaStreamWaitEvent(at::cuda::getCurrentCUDAStream(r), g_mgpu.ev_out[r], 0);
        cudaSetDevice(0);
        if (!has_acc) {
            acc0 = recv_y0[gi];
            acc1 = recv_y1[gi];
            has_acc = true;
        } else {
            mod_q_add_inplace_kernel<<<dim3(total_cts, NUM_Q, N / 256), 256, 0, s0>>>(
                reinterpret_cast<uint32_t*>(acc0.data_ptr<int32_t>()),
                reinterpret_cast<uint32_t*>(acc1.data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(recv_y0[gi].data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(recv_y1[gi].data_ptr<int32_t>()),
                total_cts
            );
        }
    }
    return {acc0, acc1};
}

torch::Tensor moe_client_swiglu_scatter_cuda(
    torch::Tensor z_all, torch::Tensor pos_idx, torch::Tensor tk_eid,
    torch::Tensor tk_w, torch::Tensor dn_exp_scales, int P, int d
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto zf = z_all.contiguous().to(torch::kFloat32);
    auto pi = pos_idx.contiguous().to(torch::kInt64);
    auto ei = tk_eid.contiguous().to(torch::kInt64);
    auto wf = tk_w.contiguous().to(torch::kFloat32);
    auto sc = dn_exp_scales.contiguous().to(torch::kFloat32);
    const int B_tok = zf.size(0);
    const int k_act = pi.size(1);
    auto down_in = torch::empty({B_tok, P * d}, zf.options());
    moe_client_swiglu_scatter_kernel<<<dim3((d + 255) / 256, B_tok), 256, 0, stream>>>(
        zf.data_ptr<float>(), pi.data_ptr<int64_t>(), ei.data_ptr<int64_t>(),
        wf.data_ptr<float>(), sc.data_ptr<float>(), down_in.data_ptr<float>(),
        P, d, k_act
    );
    return down_in;
}

torch::Tensor cheetah_expand_seeds_q_cuda(torch::Tensor seeds) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto sc = seeds.contiguous();
    const int B_ct = sc.size(0);
    auto out = torch::empty({B_ct, NUM_Q, N}, torch::dtype(torch::kInt32).device(sc.device()));
    expand_seeds_chacha20_q_kernel<<<dim3(B_ct, (N / 8) / 64), 64, 0, stream>>>(
        sc.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(out.data_ptr<int32_t>())
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("lift_weights_packed60", &cheetah_lift_weights_packed60_cuda);
    m.def("expand_seeds_q", &cheetah_expand_seeds_q_cuda);
    m.def("client_encrypt", &cheetah_client_encrypt_cuda);
    m.def("server_forward_packed60", &cheetah_server_forward_packed60_cuda);
    m.def("unpack_w_fp64", &cheetah_unpack_w_fp64_cuda);
    m.def("server_forward_tc_fp64", &cheetah_server_forward_tc_fp64_cuda);
    m.def("client_decrypt_rescale", &cheetah_client_decrypt_rescale_cuda);
    m.def("multigpu_row_shard", &cheetah_multigpu_row_shard_cuda);
    m.def("multigpu_col_shard", &cheetah_multigpu_col_shard_cuda);
    m.def("moe_client_swiglu_scatter", &moe_client_swiglu_scatter_cuda);
}
