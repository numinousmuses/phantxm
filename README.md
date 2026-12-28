# phantxm

**[Research Post]([https://artifacts.jklo.dev/phantxm](https://x.com/joshuaokolo_/status/2135786602765201581))**

When you send prompts to an AI model today, those prompts run on third-party inference providers, like when you route requests through OpenRouter or any hosted API. Even when a provider promises zero data retention, breaches and logging leaks still happen, so your data is never fully safe once it hits someone else's server in plaintext.

We asked a simple question. Is there a way to make LLMs end-to-end encrypted, so even if a server gets compromised or logged, both your prompt and the response look like numerical garbage to everyone except you?

To test that, we built **phantxm**, a homomorphic compiler and runtime that turns any open-weight LLM into an end-to-end encrypted model without retraining it. On a single NVIDIA H100, phantxm runs dense Qwen3-8B at 20.53 tokens per second and LFM2-8B (a mixture-of-experts model) at up to 34.89 tokens per second. For comparison, Belfort Labs released Bel-0, which reports 1.70 tokens per second on eight NVIDIA B200 GPUs, though their approach to encryption differs from ours.

```bash
# 1. Compile any Hugging Face Dense or MoE checkpoint into server + client bundles
phantxm build Qwen/Qwen3-8B -o ./bundles/Qwen3-8B

# 2. Launch the encrypted GPU server (--downlink-modswitch shrinks 2-limb responses 2.13x to 30 KB/CT)
phantxm serve ./bundles/Qwen3-8B --preset 2limb --scheme bsgs --downlink-modswitch

# 3. Run an end-to-end encrypted prompt over binary WebSocket
phantxm run ./bundles/Qwen3-8B \
  --server ws://gpu-host:8765/ws \
  --preset 2limb \
  --moe-mode oblivious \
  --prompt "Explain how RLWE protects prompt confidentiality."
```

## How Bel-0 and phantxm handle privacy

Every transformer bounces between two kinds of math. Huge matrix multiplications make up over 97% of the compute, and nonlinear functions like RMSNorm, Softmax, and SwiGLU sit between them.

Bel-0 runs the entire model on the server in one round trip. Because homomorphic encryption can only add and multiply, Bel-0 approximates every nonlinear layer in Llama 3.1 8B with polynomials while keeping the original weights intact. Doing that across 32 layers builds up encryption noise, so the server has to repeatedly run a slow reset step called bootstrapping to keep the math accurate. That lets a user send one encrypted prompt and disconnect with zero local weights, at the cost of eight B200 GPUs for 1.70 tokens per second, around 45 GB of evaluation keys per user, and a 513-token cap in the preview.

phantxm splits the work instead. The untrusted GPU handles the heavy matrix multiplications on encrypted data, while a lightweight trusted runtime keeps the small nonlinear layers, token embeddings, and KV cache. That trusted runtime can run directly on the user's device, inside a company's own servers, or inside an attested cloud CPU enclave (AWS Nitro Enclaves, AMD SEV-SNP, Intel TDX). Either way, the encryption key stays inside your trust boundary, so the third-party GPU servers running the model never see plaintext prompts or answers.

Every time the GPU finishes a layer's matrix math, the trusted runtime decrypts the result, runs the nonlinear step in normal math, and encrypts it again for the next layer. That fresh encryption wipes out the noise automatically, so we never need bootstrapping or polynomial approximations at all.

## Inside the repository

- `phantxm/compiler/` splits unmodified Hugging Face safetensors checkpoints into client and server bundles while quantizing linear projections and fusing sibling ops (`Q/K/V`, `qkv/z/b/a`, `Gate/Up`).
- `phantxm/cuda/` holds the custom CUDA kernels (`kernels_cheetah.cu`, `kernels_2limb.cu`, `kernels.cu`), the Cheetah v4 zero-rotation `Packed60` engine, GPU-fused 1-limb downlink modulus switching, and multi-GPU P2P sharding (`multi_gpu.py`).
- `phantxm/crypto/` and `rust_crypto/` (`phantxm_native`) implement RLWE parameter presets, Rayon/Shoup-NTT multithreaded client crypto, ChaCha20 key and error sampling (`sampling.py`), ChaCha20 seeded encryption, and binary wire serialization.
- `phantxm/runtime/` holds the blind GPU server (`server.py`), the trusted client (`client.py`), binary WebSocket and Keep-Alive HTTP transports (`transport.py`), MoE routing privacy modes (`oblivious`, `decoy`, `routed`), and local speculative decoding (`speculative.py`, `fast_draft.py`).
- `tests/` covers crypto correctness, key and error sampling, MoE parity across privacy modes, 1-limb modulus switching, and end-to-end encrypted generation.

## Encrypted matrix multiplication and crypto specs

We built two encrypted matrix multiplication backends because datacenter links and wide-area networks bottleneck on different things. Both backends share the same compiler and client runtime.

| Backend / Preset | Ring `N` | Plaintext `t` | Ciphertext `Q` | Aux `P` | Security | Eval Keys | Precision |
| :--- | --: | --: | :--- | --: | :--- | --: | :--- |
| `cheetah` (`v4`, datacenter) | 4096 | `2^24` (16,777,216) | 60-bit (`q0 * q1`) | None | >220-bit PQ | 0.00 MB | Full `W8A8` |
| `bsgs` `2limb` (WAN) | 4096 | 417,793 | 60-bit (`q0 * q1`) | 31-bit | >150-bit PQ | 14.82 MB | Selective `W4A8` to `W6A8` |
| `bsgs` `3limb` | 4096 | 536,870,913 | 78-bit (`q0 * q1 * q2`) | 28-bit | >128-bit PQ | 29.64 MB | `W8A10` |

Both 60-bit presets operate over $R_Q = \mathbb{Z}_Q[X]/(X^{4096} + 1)$ with two 30-bit NTT-friendly primes $q_0 = 1{,}073{,}692{,}673$ and $q_1 = 1{,}073{,}668{,}097$ ($\log_2 Q = 59.9998$), ternary secret $s \in \{-1, 0, 1\}^{4096}$, and centered binomial error ($\sigma \approx 3.16$). Standard lattice estimator bounds place security above 220 bits in Cheetah mode (well above the 128-bit NIST threshold at $N = 4096, \log_2 Q \le 109$), with measured ciphertext Shannon entropy of 7.999 bits/byte.

**Cheetah v4 (zero rotations, zero evaluation keys).** Normally, multiplying encrypted matrices requires shuffling numbers around inside ciphertexts (rotations), which is slow and needs large evaluation keys. Cheetah v4 packs input tiles into $a(X) = \sum_j x_j X^j$ and weight tiles $(h_w \times w_w = 4096)$ in reverse order $b(X) = \sum W[i,j]\, X^{i\cdot w_w + (w_w - 1 - j)}$ so each dot product lands at stride $w_w$ of $a(X)\cdot b(X) \bmod (X^{4096} + 1)$ while wraparound terms stay inside $[0, w_w - 2]$. Removing key-switching noise bounds worst-case decrypted magnitude at $K = 19{,}968$ by $|m + t e| < 2^{44.8} \ll Q/2 \approx 2^{59}$ (>29,000x headroom), unlocking $t = 2^{24}$ for full lossless W8A8. On H100 (`B = 1..32`), our coalesced `Packed60` kernel reads 8 bytes per weight from HBM and outperforms CRT-sliced FP64 Tensor Core Karatsuba `bmm` (48 bytes per weight) by 2.5x to 7x.

**SIMD BSGS (bandwidth-optimized WAN mode).** Over wider networks, SIMD BSGS packs up to 4,096 numbers into a single ciphertext and shrinks traffic in both directions. On the way up, the client sends a 32-byte ChaCha20 seed instead of half the ciphertext so the GPU regenerates $c_1$, cutting uploads roughly 2x. On the way back down, the GPU picks centered $\delta_i \in (-q_1/2, q_1/2]$ so $c_{i,\text{coeff}}^{(1)} + t\delta_i \equiv 0 \pmod{q_1}$ and sends the 1-limb quotient $c'_i = (c_{i,\text{coeff}}^{(0)} + t\delta_i)\cdot q_1^{-1} \bmod q_0$ bit-packed into 30-bit integers, shrinking downlink responses 2.13x from 64 KB to 30 KB with zero slot error (512/512 exact slot matches, $6\sigma_{\text{ms}} = 3.78 \times 10^7 \ll q_0/2 = 5.37 \times 10^8$).

**Sibling projection fusion and `OP_BATCH_RPC`.** Dense layers fuse `(q, k, v)`, `(qkv, z, b, a)`, and `(gate, up)` into 4 RPCs per layer. On MoE models with parallel shared and routed experts (`Qwen3.6-35B-A3B` and `Flint 37B`), `OP_BATCH_RPC` wraps both branches in one binary WebSocket frame per stage, reducing round trips from 245 to 165 on Qwen3.6-35B and from 296 to 198 on Flint 37B.

### Key, error and seed sampling

Every secret value comes from ChaCha20 (20 rounds) keyed by 32 bytes read from the operating system with `os.urandom`. `phantxm/crypto/sampling.py` specifies the streams and is the NumPy reference. `rust_crypto` and the three CUDA kernel files produce the same bits.

- **Secret key.** Key generation reads a 256-bit seed from the OS and expands it into a uniform ternary polynomial. It skips a keystream word equal to `0xFFFFFFFF` and maps every other word to `word % 3 - 1`, so the three values are exactly equally likely.
- **Errors.** Each encrypt call reads a fresh 256-bit noise key from the OS. The error polynomial of ciphertext `i` is the keystream of that key at stream index `i`, turned into a centered binomial with $\eta = 20$ ($\sigma = \sqrt{10} \approx 3.16$, range $[-20, 20]$). Galois key generation draws its errors the same way under its own domain tag. On the GPU each of the 512 threads of an encrypt block computes one ChaCha20 block and takes its eight coefficients from it.
- **Public seeds.** The 32-byte seed a ciphertext sends in place of $c_1$ comes from a separate OS read: raw OS bytes on the BSGS paths, or a ChaCha20 stream under a second key on the Cheetah and fused CPU paths. The noise key stays on the client, and nothing the server receives is derived from it.

`tests/test_secure_sampling.py` checks this against a scalar ChaCha20 written for the test and validated on the RFC 8439 vector. It changes one OS read at a time and asserts that no read feeds both a public seed and an error, that the recovered error of every ciphertext equals the reference stream of the 32-byte noise key, and that a single-bit flip at each of five positions above bit 63 of the 256-bit key generation seed changes the key. The CUDA cases need a GPU: `modal run phantxm/modal_app.py --action test_gpu`.

Not covered: the samplers are not constant-time, key material is not zeroized after use, and decoy expert selection in `decoy` mode uses Python's `random` module. The alternative-scheme benchmarks in `phantxm/ckks_1srv/` and `phantxm/fss_2pc/` still use fixed seeds and `torch.randint`, so treat them as timing harnesses only. An explicit `rng` passed to `BGVContext.keygen`, `encrypt` or `keygen_galois` replaces the OS reads to make tests reproducible, and a key made that way is only as unpredictable as that generator.

## Encrypted mixture-of-experts inference

Mixture-of-experts models add a second privacy leak. Even when activations stay encrypted, letting the GPU see which experts fire for a token can leak information about what the user asked. We built three MoE execution modes that all return bit-identical outputs, so you can choose how much routing privacy to pay for.

- `oblivious` evaluates every expert on the server so zero routing bits leak; the client keeps top-k after decryption.
- `decoy` hides the active experts inside a larger random shuffled pool (`--decoy-pool`).
- `routed` evaluates only the active expert indices while prompts, activations, routing scores, and outputs remain encrypted.

## Benchmarks and model fidelity

We ran all eight unmodified checkpoints on a single NVIDIA H100 80GB (3.35 TB/s HBM3) with the trusted runtime on a co-located GPU to measure the server kernel ceiling. Because Cheetah v4 is memory-bandwidth-bound, moving from one H100 to one B200 (8.0 TB/s HBM3e) projects roughly 45 to 50 tokens per second on dense Qwen3-8B and up to 75 tokens per second on LFM2-8B. On eight B200s, a single tensor-parallel stream could hit roughly 70 to 100 tokens per second before client crypto and interconnect latency take over, while running one replica per GPU scales to roughly 360 to 400 aggregate tokens per second across eight concurrent users.

### Single-GPU H100 throughput and fidelity

| Model | Params | Architecture | Client Skeleton (BF16) | 1x H100 B=1 (tok/s) | 1x H100 B=8 (tok/s) | BF16 / Enc PPL | Logit Cos Sim |
| :--- | --: | :--- | --: | --: | --: | --: | --: |
| `LiquidAI/LFM2-8B-A1B` | 8B | ShortConv + 32E MoE | 0.26 GB | 34.89 routed / 20.51 obliv | 34.55 (obliv) | 14.896 / 14.207 | 98.79% |
| `Qwen/Qwen3.5-4B` | 4B | DeltaNet + GQA Dense | 1.21 GB | 29.45 | 58.25 | 7.492 / 7.656 | 98.99% |
| `Qwen/Qwen3-8B` | 8.2B | Dense Transformer | 1.16 GB | 20.53 | 35.22 | 9.946 / 9.987 | 97.56% |
| `Qwen/Qwen3.5-9B` | 9B | DeltaNet + GQA Dense | 1.95 GB | 20.04 | 32.26 | 6.225 / 6.513 | 98.68% |
| `Qwen/Qwen3.6-35B-A3B` | 35B | DeltaNet + 256E MoE | 1.06 GB | 12.99 routed / 7.83 decoy-32 | 36.91 (routed) | 6.053 / 6.007 | 99.14% |
| `RecursiveSI/flint` | 37B | Sink-Attn + 256E MoE | 0.68 GB | 9.88 routed | Not measured | Not measured | Not measured |
| `thinkingmachines/Inkling-2-Mini` | 26.4B | Looped 128E MoE | 1.87 GB | 4.57 routed | Not measured | Not measured | Not measured |
| `meta-models/Muse-Glimmer-30B` | 30B | Gated-Attn Dense | 2.71 GB | 2.10 | Not measured | Not measured | Not measured |

Perplexity evaluations ran teacher-forced across 243 to 255 tokens (99.2% to 100% top-five token containment). Adding a local 0.6B to 2B speculative drafter adds 1.1 to 4.0 GB in BF16 on the client. Full raw numbers live in `paper/bench_paper_h100.json`.

### Network latency and isolated 16-core CPU client

| Environment | RTT | Qwen3-8B GPU (tok/s) | LFM2-8B GPU (tok/s) | Qwen3-8B 16c CPU WS (tok/s) |
| :--- | --: | --: | --: | --: |
| Same rack / same zone | 0.1 ms | 20.53 | 34.89 | 3.19 |
| Same VPC / cross-AZ | 1 ms | 9.93 | 12.94 | 3.11 |
| Metropolitan fiber | 5 ms | 3.43 | 4.40 | 2.23 |
| Regional intercity | 10 ms | 1.88 | 2.41 | 1.77 |
| AWS us-east-1 <-> us-east-2 | 16 ms | 1.43 | 1.77* | 1.40 |
| Home broadband | 20 ms | 1.23 | 1.56 | 1.19 |
| Tokyo <-> Virginia | 150 ms | 0.22 | 0.26* | 0.21* |

GPU-client 0.1 ms uses Cheetah v4 AR and 1 to 150 ms uses measured GPU compute with modeled fiber links on aligned speculative workloads (code for Qwen3-8B, summarization for LFM2-8B). The 16-core CPU column measures a live two-process WebSocket client with zero GPU (`CUDA_VISIBLE_DEVICES=""`) running Qwen3-8B with a Qwen3-0.6B drafter at 0.1 to 20 ms; asterisked cells are extrapolated from the latency model.

We also ran Qwen3.5-4B from a physical Apple M5 Pro MacBook over home Wi-Fi (58.9 ms proxied HTTPS RTT) to a remote H100. Adding a local Qwen3.5-0.8B drafter improved speed 3.1x, from 0.09 to 0.28 tokens per second, showing the exact regime where round trips take over and single-round-trip FHE wins.

## Installation and testing

```bash
# 1. Install Python package and dev dependencies
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# 2. Build the native Rust SIMD RLWE extension
cd rust_crypto && maturin develop --release && cd ..

# 3. Run unit and protocol tests
pytest -q tests/
```

## Limitations

phantxm is a research proof of concept, and network round trips between the trusted runtime and untrusted GPUs (97 to 293 per pass) remain its main bottleneck. It runs well on low-latency datacenter and regional fiber links, while home Wi-Fi round trips pull throughput below 1 token per second. The current implementation assumes an honest-but-curious GPU server; verifiable execution proofs against active tampering and constant-length request padding are not built yet.

## Acknowledgements

This project was sponsored by [@BrainbaseHQ](https://x.com/BrainbaseHQ).

## License

Apache 2.0
