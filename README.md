# phantxm

**A homomorphic compiler to run any LLM e2e encrypted.**

**[Interactive Research Post](https://artifacts.jklo.dev/phantxm)** · **[Technical Report (PDF)](https://artifacts.jklo.dev/phantxm.pdf)**

phantxm compiles off-the-shelf Hugging Face models of **any size** *(verified from 4B up to 37B Dense & MoE)* into a **blind GPU server** and a **thin local client** so you can run models on untrusted cloud GPUs without the server ever seeing your prompt, activations, or generated tokens. It requires **zero model retraining**, **zero FHE bootstrapping**, and with our **Cheetah Zero-Rotation RLWE** backend (`--scheme cheetah`) needs **0.00 MB of Galois keys** (`2-16 ms` keygen), **zero server NTTs**, and **>220-bit post-quantum security** at full **`W8A8`** precision.

```bash
# 1. Compile any Hugging Face Dense or MoE checkpoint into blind server + thin client bundles
phantxm build Qwen/Qwen3.6-35B-A3B

# 2. Launch the blind GPU server (--downlink-modswitch cuts 2-limb WAN responses 2.13x to 30 KB/CT)
phantxm serve ./bundles/Qwen3.6-35B-A3B --preset 2limb --scheme bsgs --downlink-modswitch

# 3. Run an end-to-end encrypted prompt over binary WebSocket (OP_LINEAR_RPC + OP_MOE_RPC + OP_BATCH_RPC)
phantxm run   ./bundles/Qwen3.6-35B-A3B --server ws://gpu-host:8765/ws --preset 2limb --moe-mode oblivious --prompt "Your private prompt"
```

---

## How It Works

phantxm splits every transformer layer along its natural cryptographic boundary:

```mermaid
flowchart LR
    subgraph Client["Your Machine / Trusted Thin Client"]
        P["Prompt & Embeddings"]
        NL["Exact Nonlinearities\nAttention, KV/DeltaNet Cache,\nRMSNorm, SiLU, MoE Router"]
        ENC["Encrypt (RLWE / RNS-BGV)\nSecret Key Never Leaves"]
        DEC["Decrypt & Rescale"]
        P --> NL --> ENC
        DEC --> NL
    end

    subgraph Server["Cloud GPU Server (Blind / Untrusted)"]
        W["Pre-NTT Packed60 Weights\nDense Linears + Aligned MoE Experts"]
        MAC["Depth-1 Homomorphic MatMul\n(Cheetah Zero-Rotation or SIMD BSGS)"]
        W --> MAC
    end

    ENC -- "Encrypted Ciphertexts\n(ChaCha20 Seeded, >150–220-bit PQ)" --> MAC
    MAC -- "Encrypted Results\n(Server Sees Zero Plaintext)" --> DEC
```

- **What stays on the trusted client:** Your secret key, prompt, token IDs, embeddings, KV/DeltaNet/ShortConv cache, attention, norms, activation functions, and the tiny MoE router.
- **What runs blindly on the cloud GPU:** Every heavy linear projection and MoE expert matrix multiplication (`QKV`, `O`, `Gate/Up`, `Down`, all `E` MoE experts, and even the full 65K–248K `lm_head`). The server only ever computes on encrypted polynomials.
- **Model size scalability:** There is no architectural parameter cap (even 70B–671B models with `K = 32,768` stay ~38× below overflow at `t = 2²⁴` full `W8A8`). The only scaling constraint is server GPU VRAM: Pre-NTT caching uses **8 bytes per weight** (60-bit Packed60 NTT bins — `8×` raw INT8 size, regardless of whether original weights were INT8 or INT4/NVFP4), while on-the-fly MoE lifting uses **1 byte per weight** (`raw INT8`) at the cost of running forward NTTs per token.

### MoE Routing Privacy Tiers (`oblivious` vs. `decoy` vs. `routed`)

In **all three modes**, your text, activations, and expert outputs are **100% encrypted** — the server never sees plaintext data. The only difference is whether the server learns *which* expert indices were evaluated:

| Privacy Tier | What the Server Sees | What the Server Computes | Output Parity |
| :--- | :--- | :--- | :--- |
| **`oblivious`** *(strongest)* | **0 bits leaked** — not even which experts fired | Evaluates **all `E` experts** (e.g., all 32 or all 256); client decrypts & keeps top-*k* | Exact match |
| **`decoy-M`** *(k-anonymous)* | Only a **shuffled pool of `M` expert IDs** (active top-*k* + random decoys) | Evaluates only those `M` experts | Exact match |
| **`routed`** *(fastest on 1 GPU)* | Only the **active top-*k* expert indices** (activations still encrypted) | Evaluates only the top-*k* experts | Exact match |

Every MoE model below was verified to produce **character-for-character identical decrypted output** across `oblivious`, `decoy`, and `routed` modes.

---

## Verified Benchmarks (NVIDIA H100 / H200)

> **Measurement notes:**
> - All decode speeds in Tables 1 & 2 are **single-stream (`batch_size = 1` live user streaming one response)**, measured end-to-end with verified coherent decrypted text using a **co-located GPU enclave client** over zero-copy GPU ciphertext channels (`DirectGPUCipherTransport`). See **Physically Isolated Two-Process WebSocket Proof** and **Live Cross-Internet Proof** below for strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) and physical Apple M5 Pro MacBook client speeds.
> - **Cheetah `v4` (`scheme="cheetah"`):** `N = 4096`, 2-limb 60-bit `Q`, `t = 2²⁴` (**full `W8A8`**, zero overflow), **>220-bit post-quantum security**, **`0.00 MB` Galois keys**, `0.4–16 ms` keygen, zero rotations, zero server NTTs, 1× Pre-NTT weight density.
> - **BSGS `v12` (`scheme="bsgs"`):** `N = 4096`, 2-limb 60-bit `Q` + 31-bit `P`, **>150-bit post-quantum security**, `14.82 MB` Galois keys, `~0.4 s` keygen, GPU-fused `30 KB/CT` 1-limb downlink modulus switching (**15×–30× smaller wire traffic per token** than Cheetah).

### 1. Mixture-of-Experts (MoE) Models

| Model | Architecture | Backend & Hardware | Pre-NTT HBM | `oblivious` (All `E`, 0-bit Leak) | `decoy` (`M=16/32`) | `routed` (`top-k`) | TTFT |
| :--- | :--- | :--- | --: | --: | --: | --: | --: |
| **`LiquidAI/LFM2-8B-A1B`** | 8B, 24L, 32E (`k=4`), ShortConv+GQA, **0 client Linears** | **Cheetah `v4` (`W8A8`), 1× H100 80GB** | **62.1 GB (100%)** | **20.51 tok/s** *(20.64 `v2`)* | **28.35 tok/s** *(30.57 `v2`, `M=16`)* | **34.89 tok/s** *(38.92 `v2`)* | **0.28 s** |
| **`Qwen/Qwen3.6-35B-A3B`** | 35B, 40L, 256E (`k=8`), DeltaNet+GQA | **Cheetah `v4` (`W8A8`), 1× H100 80GB** | 14.3 GB + OTF MoE | *see projections* | **7.83 tok/s** (`M=32`) | **12.99 tok/s** *(13.09 `v3`)* | **0.87 s** |
| **`Qwen/Qwen3.6-35B-A3B`** | 35B, 40L, 256E (`k=8`), DeltaNet+GQA | BSGS `v11`, **4× H200** | 260.7 GB (100%) | **7.56 tok/s** *(Spec)* / **5.82** *(AR)* | **6.68** *(Spec)* / **4.85** *(AR)* | 6.05 tok/s | **0.68 s** |
| **`RecursiveSI/flint`** | 37B, 49L, 256E (`k=6`), **0 client Linears** | **Cheetah `v4` (`W8A8`), 1× H100 80GB** | 12.0 GB + OTF MoE | *see projections* | **6.50 tok/s** (`M=32`) | **9.88 tok/s** | **0.80 s** |
| **`RecursiveSI/flint`** | 37B, 49L, 256E (`k=6`), **0 client Linears** | BSGS `v11`, **4× H200** | 300.0 GB (100%) | **4.50 tok/s** | 3.94 tok/s | 4.74 tok/s | **0.82 s** |
| **`thinkingmachines/Inkling-2-Mini`** | 26B Looped (48 passes), 128E (`k=8`), NVFP4+MXFP8 | **Cheetah `v4` (`W8A8`), 1× H100 80GB** | 4.8 GB + OTF MoE | *see projections* | **2.88 tok/s** (`M=32`) | **4.57 tok/s** | **1.71 s** |
| **`thinkingmachines/Inkling-2-Mini`** | 26B Looped (48 passes), 128E (`k=8`), NVFP4+MXFP8 | BSGS `v11`, **4× H200** | 336.0 GB (100%) | **2.96 tok/s** | 2.39 tok/s | 2.76 tok/s | **1.68 s** |

*Key takeaways:*
- **Cheetah on ONE H100 80GB beats BSGS on 4× H200:** `LFM2-8B-A1B` 100%-oblivious hits **20.51 tok/s on 1× H100** (vs. `17.19 tok/s` on 2× H200 BSGS); `Qwen3.6-35B` routed hits **12.99 tok/s** (vs. `6.05` on 4× H200 BSGS); `Flint` 37B routed hits **9.88 tok/s** (vs. `4.74` on 4× H200 BSGS); `Inkling-2-Mini` routed hits **4.57 tok/s** (vs. `2.96` on 4× H200 BSGS) at **full `W8A8`** with **`0.00 MB` Galois keys**.

### 2. Dense Models (vs. Non-Interactive Bootstrapped FHE)

| System / Model | Hardware | Crypto / Mode | Single-Stream Decode | TTFT | Eval Keys | Client `nn.Linear`s |
| :--- | :--- | :--- | --: | --: | --: | --: |
| *Best Non-Interactive FHE Baseline (Bel-0, custom poly 8B, 513-tok / 128-prompt cap)* | **8× NVIDIA B200** | Pure FHE | 1.70 tok/s | 4.80 s | ~45 GiB | 0 |
| **phantxm (`Qwen/Qwen3.5-4B`, 32L, encrypted 248K `lm_head`)** | **1× H100 80GB** | **Cheetah `v4` (`W8A8`, 100% Pre-NTT, AR)** | **29.45 tok/s** *(33.54 step)* | **0.24 s** | **0.00 MB** | **0** |
| **phantxm (`Qwen/Qwen3.5-9B`, 32L, encrypted 248K `lm_head`)** | **1× H100 80GB** | **Cheetah `v4` (`W8A8`, 100% Pre-NTT, AR)** | **20.04 tok/s** *(24.87 step)* | **0.54 s** | **0.00 MB** | **0** |
| **phantxm (`meta-models/Muse-Glimmer-30B`, 30B, 52L)** | **4× H200** | BSGS `v11` (100% Pre-NTT, AR) | **4.50 tok/s** | **0.80 s** | 14.82 MB | **0** |
| **phantxm (`meta-models/Muse-Glimmer-30B`, 30B, 52L)** | **1× H100 80GB** | **Cheetah `v4` (`W8A8`, hybrid Pre-NTT+OTF, AR)** | **2.10 tok/s** *(2.3× vs BSGS 1×)* | **2.49 s** | **0.00 MB** | **0** |
| **phantxm (`Qwen/Qwen3.5-4B`, 32L, Coding Spec, exact AR)** | 4× H100 (DP) | BSGS `v11` Spec (`k=7`, 63% acc) | 22.96 tok/s | 0.33 s | 14.82 MB | 1 |
| **phantxm (`Qwen/Qwen3.5-4B / 9B`, wire-serialized, 3-Limb)** | 1× H100 80GB | BSGS 3-Limb 78-bit (AR / Spec) | 4.48-5.74 / 4.82-5.27 tok/s | 2.11 s | 29.64 MB | 0 / 1 |

---

## Projected Scaling Across Hardware & Clusters *(Analytical Estimates)*

> **Note:** The table below contains **analytical projections** (not yet measured on hardware) derived from our measured Cheetah `v4` H100 component profile for **`Qwen/Qwen3.6-35B-A3B`** (`254 GB` Pre-NTT total, `24 GB` active per token in `routed`, `~15–18 ms` unoptimized client NTT + 40-layer Python glue floor, `~1.0–1.5 GB/tok` inter-GPU ciphertext traffic in `oblivious`, `~0.2–0.3 GB/tok` in `routed`).

| Hardware / Cluster | Total VRAM | Total Mem BW | Interconnect | Fits 35B 100% Pre-NTT? | Proj. `routed` (AR) | Proj. `100%-oblivious` (AR) | Proj. `100%-oblivious` (Spec `B=6` + Client Graph) |
| :--- | --: | --: | :--- | :--- | --: | --: | --: |
| **`8× RTX 4090`** | 192 GB | 8.0 TB/s | PCIe 4.0 (no NVLink) | No (OTF MoE) | ~12–16 tok/s | ~2–3 tok/s | ~5–8 tok/s |
| **`8× RTX 5090`** | 256 GB | 14.3 TB/s | PCIe 5.0 (no NVLink) | Barely *(needs 10× for headroom)* | ~25–35 tok/s | ~12–18 tok/s *(PCIe-limited)* | ~25–40 tok/s |
| **`4× RTX PRO 6000 Blackwell`** | **384 GB** | 7.2 TB/s | PCIe 5.0 x16 (no NVLink) | **Yes (100%)** | **~30–40 tok/s** | ~13–16 tok/s | ~25–35 tok/s |
| **`4× H100`** | 320 GB | 13.4 TB/s | **NVLink 4 (900 GB/s)** | **Yes (100%)** | **~35–45 tok/s** | ~24–28 tok/s | ~45–60 tok/s |
| **`2× H200`** | 282 GB | 9.6 TB/s | **NVLink 4 (900 GB/s)** | **Yes (100%)** | ~35–45 tok/s | ~20–24 tok/s | ~40–50 tok/s |
| **`4× H200`** | 564 GB | 19.2 TB/s | **NVLink 4 (900 GB/s)** | **Yes (100%)** | **~45–55 tok/s** | **~30–35 tok/s** | **~55–75 tok/s** |
| **`8× H200`** | 1.13 TB | 38.4 TB/s | **NVLink 4 (900 GB/s)** | **Yes (100%)** | ~50–60 tok/s | ~38–42 tok/s *(client-bound)* | **~70–100 tok/s** |
| **`2× B200`** | 384 GB | 16.0 TB/s | **NVLink 5 (1.8 TB/s)** | **Yes (100%)** | ~45–55 tok/s | ~28–33 tok/s | ~55–75 tok/s |
| **`4× B200`** | 768 GB | **32.0 TB/s** | **NVLink 5 (1.8 TB/s)** | **Yes (100%)** | **~55–70 tok/s** | **~45–50 tok/s** | **~80–110+ tok/s** |

**Key hardware takeaways:**
- **Why Blackwell (`B200` / `RTX PRO 6000` / `5090`) speeds up FHE:** Not from NVFP4/FP8 Tensor Cores (RLWE requires exact 30-bit modular integer arithmetic on INT32/64 cores), but from **8.0 TB/s HBM3e** (`2.4×` H100), **192 GB VRAM/GPU** (fits 35B on 2 GPUs), **96–128 MB L2 cache** (`2.5×` H100, boosting `B=4..8` reuse), and **1.8 TB/s NVLink 5**.
- **Why NVLink matters for `100%-oblivious`:** `routed` moves only ~0.2–0.3 GB/tok across GPUs (fine over PCIe Gen5 x16), whereas `100%-oblivious` moves ~1.0–1.5 GB/tok across 40 layers (~1.5 ms on NVLink vs. ~25–30 ms on PCIe Gen5 x16 and 100+ ms on x8/host-staged PCIe).
- **How to cross `50+ tok/s` on 35B `100%-oblivious`:** Scaling GPUs alone plateaus at ~35–42 tok/s pure AR due to Amdahl's Law on non-sharded client NTTs + Python glue (~15–18 ms). Crossing `50–100+ tok/s` combines high HBM bandwidth (`4× H200` / `4× B200`) with **speculative decoding (`B=5..6`)** + **CUDA-Graphed/sharded client nonlinearities & NTTs**.

---

## Batch Scaling, Context Windows & Prefix Caching

### Single-Stream vs. Batch Size Scaling (Real End-to-End Encrypted Decode)

At `batch_size = 1`, encrypted linear layers are **HBM weight-bandwidth bound**. Batching `B` tokens reads each Packed60 weight tile once and reuses it across `B` tokens via our L2-resident `BT=2` grid ordering (`blockIdx.x = b`, `blockIdx.z = row`):

| Model & Hardware (All End-to-End Encrypted) | `B = 1` (Single Stream) | `B = 2` (Agg / Per-Stream) | `B = 4` (Agg / Per-Stream) | `B = 8` (Agg / Per-Stream) | Aggregate Gain |
| :--- | --: | --: | --: | --: | --: |
| **`Qwen/Qwen3.5-4B`** *(Cheetah `v4` `W8A8`, 1× H100)* | **33.54 tok/s** (`29.8 ms`) | **45.32** / `22.66 tok/s` | **54.26** / `13.57 tok/s` | **58.25** / `7.28 tok/s` | **1.74×** |
| **`Qwen/Qwen3.6-35B-A3B`** *(Cheetah `v4` `W8A8` routed, 1× H100)* | **12.71 tok/s** (`78.7 ms`) | **21.83** / `10.91 tok/s` | **31.97** / `7.99 tok/s` | **36.91** / `4.61 tok/s` | **2.90×** |
| **`LiquidAI/LFM2-8B-A1B`** *(Cheetah `v4` `W8A8` 100%-oblivious, 1× H100)* | **23.90 tok/s** (`41.8 ms`) | **27.42** / `13.71 tok/s` | **32.88** / `8.22 tok/s` | **34.55** / `4.32 tok/s` | **1.45×** |
| **`Qwen/Qwen3.5-9B`** *(Cheetah `v4` `W8A8`, 1× H100)* | **24.87 tok/s** (`40.2 ms`) | **28.77** / `14.39 tok/s` | **32.06** / `8.01 tok/s` | **32.26** / `4.03 tok/s` | **1.30×** |
| **`Qwen/Qwen3.6-35B-A3B`** *(BSGS 100%-oblivious all 256E, 4× H200, server)* | 9.40 tok/s (`106.0 ms`) | — | — | **`B=6`: 37.30 tok/s** | **3.97×** |

*(Batch scaling for `Flint`, `Inkling-2-Mini`, and `Muse-30B` follows the same weight-reuse curve and will be added once multi-GPU Pre-NTT slots are benchmarked.)*
- **In practice:** Per-stream latency rises when sharing one GPU across `B` streams (ciphertext NTT work scales with `B`), **but aggregate throughput rises 1.3×–4.0×** up to `B = 6–8`. With Data Parallelism (`--parallel-mode dp`), `G` GPUs serve `G×` concurrent users at full single-stream speed.

### Supported Context Windows

- **Full native context window of every model** (up to **262K** on Qwen 3.5 / 3.6 and **32K–128K** on LFM2 / Flint / Inkling / Muse-Glimmer), bounded only by client KV-cache RAM.
- **Why:** Because all attention, KV cache, Gated DeltaNet, and ShortConv states live on the trusted client, **the encrypted server is completely stateless across sequence length** — **zero FHE noise growth** with length and **O(1)** server compute per token.

### Client-Side Prefix Caching (Zero Server State)

Caching a shared system prompt or document prefix snapshots the client's local KV / DeltaNet / ShortConv state via `client.build_prefix_cache(prefix)` and passes `prefix_cache=` to `client.generate(...)`, skipping **100% of server FHE prefill RPCs**:

| Model (Hardware & Backend) | Cached Prefix | Cold TTFT | Warm Prefix-Cached TTFT | Speedup |
| :--- | --: | --: | --: | --: |
| **`LiquidAI/LFM2-8B-A1B`** *(1× H100, Cheetah `v4` oblivious)* | 265 / 278 tokens | 5.157 s | **0.243 s** | **21.3× faster** |
| **`LiquidAI/LFM2-8B-A1B`** *(4× H200, BSGS oblivious)* | 265 / 281 tokens | 5.243 s | **0.261 s** | **20.1× faster** |
| **`Qwen/Qwen3.6-35B-A3B`** *(4× H200, BSGS oblivious)* | 236 / 249 tokens | 76.389 s *(incl. first Triton JIT)* | **0.611 s** *(100% exact parity)* | **>100×** |

---

## Client Footprint, Network Traffic & Deployment Topology

### Thin Client Footprint & Server Weights (Measured)

| Model | Server Weights (Raw INT8) | Server Pre-NTT HBM (Cheetah `v4`) | Client Weights (Embeddings + Norms + Routers) | Client `nn.Linear`s (Why) | RPCs / Token |
| :--- | --: | --: | --: | :--- | --: |
| **`LiquidAI/LFM2-8B-A1B`** | 7.95 GB | 62.1 GB | **270 MB** | **0** *(100% encrypted, incl. `lm_head`)* | 98 |
| **`RecursiveSI/flint`** *(37B)* | 37.63 GB | ~296 GB | **684 MB** | **0** *(100% encrypted, incl. `lm_head`)* | 296 |
| **`Qwen/Qwen3.6-35B-A3B`** | 32.55 GB | ~254 GB | **1.06 GB** | **40** *(tiny 2048→256 MoE routers only)* | 245 |
| **`Qwen/Qwen3.5-4B`** | 4.01 GB | 31.3 GB | **1.22 GB** | **0** *(100% encrypted, incl. 248K `lm_head`)* | 129 |
| **`thinkingmachines/Inkling-2-Mini`** | 23.94 GB | ~193 GB | **1.87 GB** | **153** *(tiny MoE routers & loop gates only)* | 293 |
| **`Qwen/Qwen3.5-9B`** | 7.57 GB | 59.1 GB | **1.95 GB** | **0** *(100% encrypted, incl. 248K `lm_head`)* | 129 |
| **`meta-models/Muse-Glimmer-30B`** | 25.28 GB | ~237 GB | **2.71 GB** | **0** *(100% encrypted, incl. `lm_head`)* | 213 |

*Client hardware & memory notes:*
- **Without a local drafter (co-located / `B=1` AR):** Client holds deduplicated BF16 `Client Weights` (`259 MB` on `LFM2-8B-A1B`, `1.21 GB` on `Qwen3.5-4B`, up to `2.50 GB` on 30B) + standard KV/DeltaNet cache (`~50–300 MB` per 8K context).
- **With a local `0.8B–2B` speculative drafter over WAN:** Adds **`+1.44 GB`** (`Qwen3.5-0.8B` FP16/BF16), **`+2.23 GB`** (`LFM2-1.2B` BF16), up to **`+4.0 GB`** in BF16 (or `~0.5–1.2 GB` INT4-quantized) on the client (`2.65 GB` total model tensors for `Qwen3.5-4B + 0.8B`; `2.49 GB` total for `LFM2-8B + 1.2B`).
- **Client compute:** Runs either on a lightweight co-located GPU enclave (for `20–35 tok/s` Cheetah), strictly on CPU / Apple Silicon via our multi-core SIMD Rust `phantxm_native` extension, or inside an **attested cloud CPU TEE gateway** (AWS Nitro Enclaves / AMD SEV-SNP / Intel TDX) fanning encrypted RPCs out across **multiple untrusted GPU servers** on providers that do not support GPU TEEs (giving end-user phones/laptops a kilobyte-scale TLS stream with `0` local weights and `0 GB` key uploads).
- **Client tradeoff vs. 1-RTT non-interactive FHE (Bel-0):**
  - **1-RTT non-interactive FHE:** `~45 GB` one-time client evaluation-key upload + `45 GB/user` server storage, then **tens of MB client RAM and `~1.4 MB` wire** per 100-token query (`0` model weights on client).
  - **`phantxm`:** **`0` to `14.8 MB`** ephemeral session keys (`<1 s` keygen), then **`259 MB` to `2.5 GB`** client skeleton RAM (`+1.4` to `4.0 GB` with a local BF16 drafter) and **hundreds of MB** of ciphertext wire traffic per query.

### Choosing Cheetah vs. BSGS: Ciphertext Traffic & Network RTT (Measured)

Because **Cheetah** coefficient-packs tiles (`h_w` rows per ciphertext) while **BSGS** SIMD-packs up to `4,096` slots per ciphertext, they optimize opposite deployment topologies:

| Model & Mode | **BSGS `2limb`** Wire Traffic *(Up / Down per tok, incl. prefill)* | **Cheetah `v4`** Ciphertext Traffic *(Up / Down per tok, incl. prefill)* | Recommended Deployment |
| :--- | --: | --: | :--- |
| **`LFM2-8B-A1B`** *(oblivious)* | **15.4 / 58.2 MB** | 513 / 791 MB | **BSGS** for WAN; **Cheetah** for LAN / Co-located GPU |
| **`Qwen3.6-35B-A3B`** *(routed / oblivious)* | **12.6 / 46.4 MB** *(routed)* · **60.8 / 239 MB** *(obliv)* | 666 / 1,631 MB *(routed)* | **BSGS** for WAN; **Cheetah** for LAN / Co-located GPU |
| **`RecursiveSI/flint`** *(routed / oblivious)* | **14.7 / 44.9 MB** *(routed)* · **70.7 / 269 MB** *(obliv)* | 851 / 1,566 MB *(routed)* | **BSGS** for WAN; **Cheetah** for LAN / Co-located GPU |
| **`Muse-Glimmer-30B`** | **21.4 / 75.7 MB** | 1,142 / 3,343 MB | **BSGS** for WAN; **Cheetah** for LAN / Co-located GPU |

- **Critical WAN latency reality & non-colocated scaling (Measured on `1× H100`):** Every unbatched token executes **97–198 sequential encrypted RPC round-trips** (after `OP_BATCH_RPC` fuses parallel `shared_expert` + `MoE` branches from `245 → 165` RTTs on `Qwen3.6-35B` and `296 → 198` on `Flint 37B`).
  - **Co-located GPU Enclave Client (`0.1 ms` RTT, 100 Gbps):** Network overhead is negligible — achieves **`20.51–34.89 tok/s`** (`LFM2-8B`), **`20.04–30.28 tok/s`** (`Qwen3.5-9B`), and **`12.99–17.59 tok/s`** (`Qwen3.6-35B`).
  - **Non-Colocated WAN with GPU Enclave Client + `CUDAGraphDrafter` + `30 KB/CT` 1-Limb Downlink ModSwitch (`2.13×` smaller responses, `0` slot error):**
    - **`1 ms` Same-Region Cloud (10 Gbps):** **`12.94 tok/s`** (`LFM2-8B`), **`12.90 tok/s`** (`Qwen3.5-9B`), **`10.13 tok/s`** (`Qwen3.6-35B`).
    - **`5 ms` Metro Fiber (2 Gbps):** **`4.40 tok/s`** (`LFM2-8B`), **`3.91 tok/s`** (`Qwen3.5-9B`), **`3.37 tok/s`** (`Qwen3.6-35B`) — **all beating `8× B200` non-interactive FHE (`1.70 tok/s`) from a single H100**.
    - **`10 ms` Intercity WAN (1 Gbps):** **`2.41 tok/s`** (`LFM2-8B`), **`2.09 tok/s`** (`Qwen3.5-9B`), **`1.84 tok/s`** (`Qwen3.6-35B`) — **still ahead of `8× B200` non-interactive FHE (`1.70 tok/s`) even on a 35B MoE**.
    - **`20 ms` Cross-Country WAN (1 Gbps, 1× H100):** **`1.56 tok/s`** (`LFM2-8B`, `K=10`), **`1.48 tok/s`** (`Qwen3.5-9B`, `K=10`), **`1.20 tok/s`** (`Qwen3.6-35B`, `K=6`).

### Physically Isolated Two-Process WebSocket Benchmark (`CUDA_VISIBLE_DEVICES=""` 16-Core CPU Client ↔ H100 Server)

`bench_live_two_process_websocket` (`phantxm/bench_paper.py`) spawns an isolated `uvicorn` GPU server process (`cuda:0`, GPU-fused 1-limb modswitch) alongside a **strictly CPU-only client OS process (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`, 16 CPU threads)** running both `PhantxmClient` and the local BF16 speculative drafter on CPU over live `ws://127.0.0.1/ws` binary frames:

| Target + CPU Drafter (`CUDA_VISIBLE_DEVICES=""`) | Client Tensors (Skeleton + Drafter) | `0.1 ms` Loopback | `1.0 ms` Same-AZ | `5.0 ms` Metro | `10.0 ms` Intercity | `20.0 ms` WAN |
| :--- | --: | --: | --: | --: | --: | --: |
| **`Qwen/Qwen3.5-4B` + `Qwen3.5-0.8B`** *(Spec `K=5`, 84.4% accept)* | `1.21 GB + 1.44 GB` (`2.65 GB`) | **2.67 tok/s** | **2.77 tok/s** | **2.18 tok/s** | **1.76 tok/s** | **1.25 tok/s** |
| **`Qwen/Qwen3.5-4B`** *(Unbatched `B=1` AR, no drafter)* | `1.21 GB` | **1.31 tok/s** | **1.33 tok/s** | 0.75 tok/s | — | — |
| **`LiquidAI/LFM2-8B-A1B`** *(Unbatched `B=1` AR, no drafter)* | `259 MB` | **1.40 tok/s** | **1.39 tok/s** | 0.86 tok/s | — | — |

Even with **zero client GPU**, `Qwen3.5-4B + Qwen3.5-0.8B` over live WebSockets beats `8× B200` non-interactive FHE (`1.70 tok/s`) across `0.1 ms` (`2.67 tok/s`), `1 ms` (`2.77 tok/s`), `5 ms` (`2.18 tok/s`), and `10 ms` (`1.76 tok/s`) links (`paper/bench_paper_h100.json`).

### Live Cross-Internet Benchmark (Apple M5 Pro MacBook → US-East H100)

Verified end-to-end on a physical **Apple M5 Pro MacBook** (`0` server weights on disk; `1.21 GB` BF16 `Qwen3.5-4B` skeleton on CPU + `1.44 GB` FP16 `Qwen3.5-0.8B` drafter running at **`32.0 tok/s`** on the laptop's Metal `mps` GPU) over residential Wi-Fi and a `58.9 ms` Keep-Alive HTTPS cloud ingress proxy to a blind US-East H100 (`preset="2limb"`, GPU-fused `30 KB/CT` 1-limb modswitch):

- **Unbatched `B=1` AR (`8` tokens, `1,152` RPCs):** `0.09 tok/s` (`1.72 ms/RPC` H100 compute, `92.8 ms/RPC` Wi-Fi + proxy RTT) — *"Homomorphic encryption keeps data private by math..."*
- **Speculative `K=8` (`48` tokens in `7` passes, `78.8%` accept = `6.86` tok/pass, `1,024` RPCs):** **`0.28 tok/s`** (**`3.1×` faster** than unbatched AR; `3.86 ms/RPC` H100 compute, `150.1 ms/RPC` residential Wi-Fi upload/download across `552.6 MB` up / `927.2 MB` modswitched down), decoding exact valid Python `merge_intervals` code.

---

## Security Threat Model, Supported Architectures & Accuracy Status

### Threat Model

| Property | Status | Details |
| :--- | :--- | :--- |
| **Prompt, activations, KV cache & output confidentiality** | **Protected (Cryptographic)** | Honest-but-curious or compromised GPU server only ever observes IND-CPA RNS-BGV / RLWE ciphertexts (**>150-bit** BSGS / **>220-bit** Cheetah PQ security). Secret key never leaves the client. |
| **MoE expert routing privacy** | **Configurable (`oblivious` = 0-bit leak)** | `oblivious` hides all routing decisions (evaluates all `E` experts); `decoy-M` provides *k*-anonymity; `routed` reveals active top-*k* indices (activations remain encrypted). |
| **Token count & request timing (metadata)** | **Not hidden** | Server observes total RPC count (proportional to sequence length) and inter-token timing unless padded by the client. |
| **Active / malicious server integrity** | **Not enforced** | Standard FHE guarantees confidentiality, not verifiable execution — a malicious server could return corrupted ciphertexts (detectable only with ZK proofs or spot-check auditing). |

### Accuracy & Perplexity Verification (Measured vs. Unquantized BF16)
- **Teacher-forced Perplexity & Logit Fidelity (`249–255` token multi-domain passage on `1× H100`, Cheetah `v4` `W8A8` with encrypted `lm_head`):**

| Model Checkpoint | Plaintext BF16 PPL (↓) | Encrypted `W8A8` PPL (↓) | Δ PPL | Mean Logit Cosine Sim | Top-1 Agreement | Encrypted Top-1 in BF16 Top-5 |
| :--- | --: | --: | --: | --: | --: | --: |
| **`LiquidAI/LFM2-8B-A1B`** *(32E MoE, oblivious)* | 14.896 | **14.207** | -0.689 | **0.98794** | 93.70% | **100.0%** |
| **`Qwen/Qwen3.5-4B`** *(Dense)* | 7.492 | **7.656** | +0.164 | **0.98987** | 96.37% | **100.0%** |
| **`Qwen/Qwen3.5-9B`** *(Dense)* | 6.225 | **6.513** | +0.289 | **0.98679** | 89.92% | **100.0%** |
| **`Qwen/Qwen3.6-35B-A3B`** *(256E MoE, routed)* | 6.053 | **6.007** | -0.047 | **0.99144** | 94.35% | **100.0%** |

- **Bit-exact kernel & 1-limb modulus-switching parity:** All 20 Dense & MoE shapes verified `np.testing.assert_array_equal` (0-bit integer error) on H100; 2-limb → 1-limb BGV downlink modulus switching (`64 KB → 30 KB/CT`) verified **`512/512` (`100.0%`) exact slot matches with `0` slot error**.

### Verified Hugging Face Architectures
- **Qwen 3.5 / 3.6 Dense & MoE** (`Qwen/Qwen3.5-4B`, `Qwen3.5-9B`, `Qwen3.6-35B-A3B` — Gated DeltaNet + GQA)
- **LiquidAI LFM2 Dense & MoE** (`LiquidAI/LFM2-8B-A1B`, `LFM2-1.2B` — ShortConv + GQA, implicit tied embeddings)
- **Flint / DeepSeek-style MoE** (`RecursiveSI/flint` 37B, 256E)
- **Looped NVFP4/MXFP8 MoE** (`thinkingmachines/Inkling-2-Mini` 26B, 128E)
- **Standard Llama / Dense Transformers** (`meta-models/Muse-Glimmer-30B`, 52L)

---

## Technical Details

### Cryptographic Parameter Presets

| Scheme / Preset | Ring `N` | Plaintext `t` | Ciphertext Modulus `Q` | Aux `P` | Security | Galois Keys | Weight / Act Precision |
| :--- | --: | --: | :--- | --: | :--- | --: | :--- |
| **`cheetah` (`v4`)** | 4096 | **2²⁴ = 16,777,216** | 60-bit (`q₀·q₁`, 1 `uint64`) | **None** | **>220-bit PQ** | **0.00 MB** | **Full `W8A8`** (zero overflow) |
| **`bsgs` `2limb`** | 4096 | 417,793 | 60-bit (`q₀·q₁`, 1 `uint64`) | 31-bit | **>150-bit PQ** | 14.82 MB | Selective `W6A8`/`W5A8`/`W4A8` |
| **`bsgs` `3limb`** | 4096 | 536,870,913 | 78-bit (`q₀·q₁·q₂`, 80-bit) | 28-bit | **>128-bit PQ** | 29.64 MB | `W8A10` (exact INT8×INT10) |

### Key Architecture & Kernel Optimizations

1. **Cheetah Zero-Rotation Coeff-Packed RLWE (`phantxm/cuda/kernels_cheetah.cu`, `cheetah_engine.py`):**
   - **Zero rotations & zero server NTTs:** Packs input tiles into `a(X) = Σ x[j] X^j` and weight tiles `(h_w × w_w = 4096)` into `b(X) = Σ W[i,j] X^{i·w_w + (w_w - 1 - j)}`. Wraparound terms mod `(X^N + 1)` land strictly in `[0, w_w - 2]`, 100% disjoint from dot-product outputs at `i·w_w + (w_w - 1)`.
   - **Full `W8A8` inside 60-bit `Q` (`t = 2²⁴`):** Eliminating key-switching noise leaves `>29,000×` noise headroom at `t = 2²⁴` (coprime to odd `q₀, q₁`), unlocking full `W8A8` across all models and replacing 64-bit modulo in encrypt/decrypt with a 1-cycle two's-complement sign extension.
   - **1× weight density & per-expert tile alignment:** Eliminates BSGS's 2× Full-Ring `cross_diags` blowup and aligns every MoE expert (`M_e`, `d_e`) to integer tile counts so `routed`, `decoy`, and `oblivious` slice directly out of Pre-NTT HBM with zero lifting.
   - **Fused client & C++ multi-GPU P2P kernels:** 1-launch client encrypt (2× fewer ChaCha20 calls, zero bias), 18 KB shared-memory decrypt, fused 1-launch `moe_client_swiglu_scatter`, and a pure C++ multi-GPU P2P dispatcher (dedicated non-blocking `cudaStream_t` per GPU + `cudaMemcpyPeerAsync` + fused `mod_q_add_inplace_kernel`).
   - **Empirical Packed60 vs. FP64 Tensor Core (Karatsuba DMMA) finding:** We implemented and verified 100% bit-exact CRT-sliced 15-bit FP64 Tensor Core Karatsuba `bmm` (`cheetah_server_forward_tc_fp64_cuda`). On H100 (`B = 1..32`), coalesced `cheetah_mac_packed60` beat FP64 Tensor Cores by **2.5×–7×** (`0.124 ms` vs `0.941 ms` at `B=1`; `3.49 ms` vs `11.69 ms` at `B=32`) because Packed60 reads **8 bytes/weight** from HBM vs. FP64 Karatsuba's **48 bytes/weight** (6× HBM overhead).
2. **Universal Dense + MoE Compiler (`phantxm/compiler/`):** Fuses sibling projections (`Q/K/V`, `Gate/Up`), unpacks NVFP4/MXFP8 MoE checkpoints (`Inkling-2-Mini`), handles factorized MoE `down_proj` scales (`exp_scale[e]` folded client-side + `row_scale[r]` post-sum), and resolves implicit tied embeddings (`LFM2-8B-A1B`).
3. **Fused Client Nonlinearity & CUDA-Graphed Speculative Kernels:**
   - 1-launch CUDA `causal_conv1d_update` and `gated_delta_rule_recurrent` (200× faster than Python loops, zero Triton JIT recompiles).
   - Static-buffer `CUDAGraphDrafter` (`phantxm/runtime/fast_draft.py`): **`LiquidAI/LFM2-1.2B` at 509 tok/s (`1.97 ms/tok`, 26.6× faster)** and **`Qwen/Qwen3.5-0.8B` at 224 tok/s (`4.46 ms/tok`, 7.7× faster)** with **32/32 exact token parity** and exact zero-RPC hybrid cache rollback.

---

## Quickstart & Testing

```bash
# 1. Install Python package + dev dependencies
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# 2. Build native Rust RNS-BGV extension
cd rust_crypto && maturin develop --release && cd ..

# 3. Run unit & end-to-end tests
pytest -q tests/
```
