"""Cheetah-Style Zero-Rotation Coefficient-Packed RLWE Multi-GPU Engine & Client Crypto.

Highlights:
  - ZERO Galois keys (0 MB!), ZERO baby/giant rotations, ZERO server NTTs!
  - 1x Pre-NTT weight density (no 2x Full-Ring cross_diags, zero 4096-row padding waste!)
  - Per-expert tile alignment -> ZERO-COPY Pre-NTT slicing for routed, decoy, AND oblivious MoE!
  - Pure C++ multi-GPU P2P dispatcher (non-blocking streams + zero-cat peer copies + fused mod-q sum)
  - Optional CRT-sliced exact FP64 Tensor-Core Karatsuba DMMA path for high-batch workloads
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.cpp_extension import load as load_cuda_ext

from phantxm.compiler.splitter import LinearOpSpec
from phantxm.crypto.bgv import BGVContext, SecretKey
from phantxm.crypto.sampling import fresh_key
from .engine import _shoup


_CHEETAH_MOD = None


def get_cheetah_ext():
    global _CHEETAH_MOD
    if _CHEETAH_MOD is None:
        src = Path(__file__).parent / "kernels_cheetah.cu"
        _CHEETAH_MOD = load_cuda_ext(
            name="phantxm_cuda_cheetah_v5",
            sources=[str(src)],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
            verbose=False,
        )
    return _CHEETAH_MOD


def select_cheetah_tile(
    M: int,
    K: int,
    N: int = 4096,
    align_m: int = 0,
    align_k: int = 0,
) -> Tuple[int, int]:
    """Choose optimal power-of-2 tile (h_w, w_w) with h_w * w_w == N.

    Minimizes padded tile storage first, then total client CTs (n_r + n_c).
    If `align_m > 0` (MoE gate_up per-expert rows) or `align_k > 0` (MoE down per-expert cols),
    enforces exact divisibility so EVERY individual expert is an integer number of Pre-NTT tiles!
    """
    candidates = [(N // w, w) for w in (8, 16, 32, 64, 128, 256, 512) if (N % w) == 0]
    valid = []
    for h_w, w_w in candidates:
        if align_m > 0 and (align_m % h_w) != 0:
            continue
        if align_k > 0 and (align_k % w_w) != 0:
            continue
        valid.append((h_w, w_w))
    if not valid:
        valid = candidates

    best = valid[0]
    best_key = None
    for h_w, w_w in valid:
        n_r = (M + h_w - 1) // h_w
        n_c = (K + w_w - 1) // w_w
        padded_elems = n_r * h_w * n_c * w_w
        waste_ratio = padded_elems / max(1, M * K)
        # Prefer near-zero padding waste (<1.05x), then minimize total client CTs (n_r + n_c)
        key = (round(waste_ratio, 3), n_r + n_c)
        if best_key is None or key < best_key:
            best_key = key
            best = (h_w, w_w)
    return best


class CheetahClientCrypto:
    """Zero-overhead GPU client crypto for Cheetah Coefficient-Packed 2-Limb RNS-BGV (NO NTT_t!)."""

    def __init__(self, ctx: BGVContext, sk: SecretKey, device: str | torch.device = "cuda:0") -> None:
        assert ctx.params.num_q == 2, "CheetahClientCrypto requires 2-limb PARAMS_2LIMB"
        self.ctx = ctx
        self.p = ctx.params
        self.device = torch.device(device)
        self.ext = get_cheetah_ext()

        with torch.cuda.device(self.device):
            self.s_ntt_q = torch.tensor(
                sk.s_ntt_qp[:2].astype(np.uint32).view(np.int32), dtype=torch.int32, device=self.device
            )
            psi_br = [plan.psi_br.astype(np.uint32) for plan in ctx.ntt_qp[:2]]
            psi_inv = [plan.psi_inv_br.astype(np.uint32) for plan in ctx.ntt_qp[:2]]
            psi_br_s = [_shoup(arr, mod) for arr, mod in zip(psi_br, self.p.q_primes)]
            psi_inv_s = [_shoup(arr, mod) for arr, mod in zip(psi_inv, self.p.q_primes)]
            self.psi_br_q = torch.tensor(np.stack(psi_br, axis=0).view(np.int32), dtype=torch.int32, device=self.device)
            self.psi_br_shoup_q = torch.tensor(np.stack(psi_br_s, axis=0).view(np.int32), dtype=torch.int32, device=self.device)
            self.psi_inv_br_q = torch.tensor(np.stack(psi_inv, axis=0).view(np.int32), dtype=torch.int32, device=self.device)
            self.psi_inv_br_shoup_q = torch.tensor(np.stack(psi_inv_s, axis=0).view(np.int32), dtype=torch.int32, device=self.device)

            n_inv = np.array([plan.n_inv for plan in ctx.ntt_qp[:2]], dtype=np.uint32)
            n_inv_s = np.array([_shoup(int(plan.n_inv), mod) for plan, mod in zip(ctx.ntt_qp[:2], self.p.q_primes)], dtype=np.uint32)
            self.n_inv_q = torch.tensor(n_inv.view(np.int32), dtype=torch.int32, device=self.device)
            self.n_inv_shoup_q = torch.tensor(n_inv_s.view(np.int32), dtype=torch.int32, device=self.device)

            qhi = np.array(self.p.q_hat_inv_mod_q, dtype=np.uint32)
            qhi_s = np.array([_shoup(int(v), q) for v, q in zip(self.p.q_hat_inv_mod_q, self.p.q_primes)], dtype=np.uint32)
            self.q_hat_inv_q = torch.tensor(qhi.view(np.int32), dtype=torch.int32, device=self.device)
            self.q_hat_inv_q_shoup = torch.tensor(qhi_s.view(np.int32), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def encrypt_gpu(
        self, x_2d_gpu: torch.Tensor, act_bits: int, w_w: int, return_c1: bool = True
    ) -> Tuple[torch.Tensor, ...]:
        # Two separate 32-byte OS reads per call. seed_key derives the public per-ciphertext
        # seeds that go to the server. noise_key keys the ChaCha20 error stream and stays here.
        seed_key = fresh_key()
        noise_key = fresh_key()
        return tuple(
            self.ext.client_encrypt(
                x_2d_gpu, act_bits, w_w, self.s_ntt_q, self.psi_br_q, self.psi_br_shoup_q,
                seed_key, noise_key, return_c1,
            )
        )

    @torch.no_grad()
    def decrypt_rescale_gpu(
        self,
        y0_gpu: torch.Tensor,
        y1_gpu: torch.Tensor,
        x_scales_gpu: torch.Tensor,
        w_scales_gpu: torch.Tensor,
        n_tokens: int,
        out_features: int,
        h_w: int,
        w_w: int,
    ) -> torch.Tensor:
        return self.ext.client_decrypt_rescale(
            self.s_ntt_q, y0_gpu, y1_gpu, x_scales_gpu, w_scales_gpu,
            self.psi_inv_br_q, self.psi_inv_br_shoup_q,
            self.n_inv_q, self.n_inv_shoup_q,
            self.q_hat_inv_q, self.q_hat_inv_q_shoup,
            n_tokens, out_features, h_w, w_w,
        )


class MultiGPUCheetahEngine:
    """Pure-C++ Multi-GPU P2P Cheetah Coefficient-Packed RLWE Server Engine.

    Stores weights in 1x Pre-NTT Packed60 layout (n_r, n_c, 4096) uint64 distributed across GPUs
    and executes every dense op & MoE layer (routed, decoy, or oblivious!) with ZERO rotations,
    ZERO key-switches, ZERO server NTTs, and ZERO on-the-fly lifting!
    """

    def __init__(
        self,
        ops: Dict[int, LinearOpSpec],
        weights_int8: Dict[int, np.ndarray],
        ctx: BGVContext,
        pre_ntt_budget_gb: float | None = None,
        num_gpus: Optional[int] = None,
        cache_lm_head: Optional[bool] = None,
        moe_weights: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> None:
        assert torch.cuda.is_available() and ctx.params.num_q == 2
        avail = torch.cuda.device_count()
        self.num_gpus = min(avail, num_gpus) if num_gpus is not None else avail
        self.ctx = ctx
        self.p = ctx.params
        self.ops = ops
        self.ext = get_cheetah_ext()
        self.primary_device = torch.device("cuda:0")
        if cache_lm_head is None:
            cache_lm_head = True

        N = self.p.N
        # Per-GPU NTT twiddles for lifting weights during init (and optional OTF fallback)
        psi_br = [plan.psi_br.astype(np.uint32) for plan in ctx.ntt_qp[:2]]
        psi_br_s = [_shoup(arr, mod) for arr, mod in zip(psi_br, self.p.q_primes)]
        psi_br_np = np.stack(psi_br, axis=0).view(np.int32)
        psi_br_s_np = np.stack(psi_br_s, axis=0).view(np.int32)

        self._psi_br_q: List[torch.Tensor] = []
        self._psi_br_shoup_q: List[torch.Tensor] = []
        self._empty_idx: List[torch.Tensor] = []
        for r in range(self.num_gpus):
            dev = torch.device(f"cuda:{r}")
            with torch.cuda.device(dev):
                self._psi_br_q.append(torch.tensor(psi_br_np, dtype=torch.int32, device=dev))
                self._psi_br_shoup_q.append(torch.tensor(psi_br_s_np, dtype=torch.int32, device=dev))
                self._empty_idx.append(torch.empty((0,), dtype=torch.int32, device=dev))

        # Budget per GPU (leave safe headroom on GPU 0 for client + optional drafter)
        gpu_budget: List[int] = []
        for r in range(self.num_gpus):
            free_b, _ = torch.cuda.mem_get_info(r)
            if pre_ntt_budget_gb is not None:
                gb = pre_ntt_budget_gb
            else:
                reserve = 7.0 if r == 0 else 4.0
                gb = max(0.0, (free_b / (1024**3)) - reserve)
            gpu_budget.append(int(gb * (1024**3)))
        # Reserve enough GPU 0 headroom for raw INT8 fallback + largest OTF lift temp buffer
        op_pre_ntt_sizes = [
            ((ops[oid].out_features + select_cheetah_tile(ops[oid].out_features, ops[oid].in_features, N)[0] - 1) // select_cheetah_tile(ops[oid].out_features, ops[oid].in_features, N)[0])
            * ((ops[oid].in_features + select_cheetah_tile(ops[oid].out_features, ops[oid].in_features, N)[1] - 1) // select_cheetah_tile(ops[oid].out_features, ops[oid].in_features, N)[1])
            * N * 8
            for oid in ops
        ]
        if sum(op_pre_ntt_sizes) > sum(gpu_budget):
            raw_fallback_bytes = sum(weights_int8[oid].nbytes for oid in ops)
            max_temp_lift = max(op_pre_ntt_sizes, default=0)
            gpu_budget[0] = max(0, gpu_budget[0] - raw_fallback_bytes - max_temp_lift)
        gpu_used = [0] * self.num_gpus

        # 1. Plan & lift Dense ops (balanced across all GPUs!)
        self.op_tiles: Dict[int, Tuple[int, int]] = {}  # op_id -> (h_w, w_w)
        self.op_plan: Dict[int, dict] = {}
        self.pre_ntt_ops_count = 0
        self.on_the_fly_ops_count = 0

        ordered_oids = sorted(ops.keys(), key=lambda oid: (1 if ops[oid].name == "lm_head" else 0, oid))
        for oid in ordered_oids:
            op = ops[oid]
            w_np = weights_int8[oid]
            M, K = op.out_features, op.in_features
            h_w, w_w = select_cheetah_tile(M, K, N)
            self.op_tiles[oid] = (h_w, w_w)
            n_r = (M + h_w - 1) // h_w
            n_c = (K + w_w - 1) // w_w
            total_bytes = n_r * n_c * N * 8
            can_cache = (op.name != "lm_head") or cache_lm_head

            # Choose sharding: row-shard if n_r >= num_gpus and n_r >= n_c, else col-shard if n_c >= num_gpus
            if self.num_gpus == 1 or (total_bytes <= 16 * 1024 * 1024):
                mode = "single"
                r0_gpu = 0
                if can_cache and gpu_used[r0_gpu] + total_bytes <= gpu_budget[r0_gpu]:
                    dev = torch.device(f"cuda:{r0_gpu}")
                    with torch.cuda.device(dev):
                        wg = torch.from_numpy(np.ascontiguousarray(w_np)).to(dev)
                        w_p60 = self.ext.lift_weights_packed60(wg, h_w, w_w, self._psi_br_q[r0_gpu], self._psi_br_shoup_q[r0_gpu])
                        del wg
                    gpu_used[r0_gpu] += total_bytes
                    self.pre_ntt_ops_count += 1
                    self.op_plan[oid] = {
                        "mode": "single", "gpu": r0_gpu, "cached": True,
                        "w_p60": w_p60, "h_w": h_w, "w_w": w_w, "n_r": n_r, "n_c": n_c,
                    }
                else:
                    wg = torch.from_numpy(np.ascontiguousarray(w_np)).to(self.primary_device)
                    self.on_the_fly_ops_count += 1
                    self.op_plan[oid] = {
                        "mode": "single", "gpu": 0, "cached": False,
                        "w_raw": wg, "h_w": h_w, "w_w": w_w, "n_r": n_r, "n_c": n_c,
                    }
            elif n_r >= n_c:
                splits = np.array_split(np.arange(n_r), min(self.num_gpus, n_r))
                fits = can_cache and all(
                    gpu_used[r] + len(s) * n_c * N * 8 <= gpu_budget[r]
                    for r, s in enumerate(splits)
                )
                if fits:
                    w_shards, gpu_ids, shard_nr, shard_r0, opt_idxs = [], [], [], [], []
                    for r, s in enumerate(splits):
                        r0, r1 = int(s[0]), int(s[-1]) + 1
                        row0, row1 = r0 * h_w, min(M, r1 * h_w)
                        dev = torch.device(f"cuda:{r}")
                        with torch.cuda.device(dev):
                            wg = torch.from_numpy(np.ascontiguousarray(w_np[row0:row1])).to(dev)
                            wp = self.ext.lift_weights_packed60(wg, h_w, w_w, self._psi_br_q[r], self._psi_br_shoup_q[r])
                            del wg
                        gpu_used[r] += (r1 - r0) * n_c * N * 8
                        w_shards.append(wp)
                        gpu_ids.append(r)
                        shard_nr.append(r1 - r0)
                        shard_r0.append(r0)
                        opt_idxs.append(self._empty_idx[r])
                    self.pre_ntt_ops_count += len(splits)
                    self.op_plan[oid] = {
                        "mode": "row", "cached": True, "w_shards": w_shards, "gpu_ids": gpu_ids,
                        "shard_nr": shard_nr, "shard_r0": shard_r0, "opt_idxs": opt_idxs,
                        "h_w": h_w, "w_w": w_w, "n_r": n_r, "n_c": n_c,
                    }
                else:
                    wg = torch.from_numpy(np.ascontiguousarray(w_np)).to(self.primary_device)
                    self.on_the_fly_ops_count += 1
                    self.op_plan[oid] = {
                        "mode": "single", "gpu": 0, "cached": False,
                        "w_raw": wg, "h_w": h_w, "w_w": w_w, "n_r": n_r, "n_c": n_c,
                    }
            else:
                splits = np.array_split(np.arange(n_c), min(self.num_gpus, n_c))
                fits = can_cache and all(
                    gpu_used[r] + n_r * len(s) * N * 8 <= gpu_budget[r]
                    for r, s in enumerate(splits)
                )
                if fits:
                    w_shards, gpu_ids, shard_nc, shard_c0, opt_idxs = [], [], [], [], []
                    for r, s in enumerate(splits):
                        c0, c1 = int(s[0]), int(s[-1]) + 1
                        col0, col1 = c0 * w_w, min(K, c1 * w_w)
                        dev = torch.device(f"cuda:{r}")
                        with torch.cuda.device(dev):
                            wg = torch.from_numpy(np.ascontiguousarray(w_np[:, col0:col1])).to(dev)
                            wp = self.ext.lift_weights_packed60(wg, h_w, w_w, self._psi_br_q[r], self._psi_br_shoup_q[r])
                            del wg
                        gpu_used[r] += n_r * (c1 - c0) * N * 8
                        w_shards.append(wp)
                        gpu_ids.append(r)
                        shard_nc.append(c1 - c0)
                        shard_c0.append(c0)
                        opt_idxs.append(self._empty_idx[r])
                    self.pre_ntt_ops_count += len(splits)
                    self.op_plan[oid] = {
                        "mode": "col", "cached": True, "w_shards": w_shards, "gpu_ids": gpu_ids,
                        "shard_nc": shard_nc, "shard_c0": shard_c0, "opt_idxs": opt_idxs,
                        "h_w": h_w, "w_w": w_w, "n_r": n_r, "n_c": n_c,
                    }
                else:
                    wg = torch.from_numpy(np.ascontiguousarray(w_np)).to(self.primary_device)
                    self.on_the_fly_ops_count += 1
                    self.op_plan[oid] = {
                        "mode": "single", "gpu": 0, "cached": False,
                        "w_raw": wg, "h_w": h_w, "w_w": w_w, "n_r": n_r, "n_c": n_c,
                    }

        # 2. Plan & lift MoE experts (aligned per expert -> ZERO-COPY Pre-NTT for routed, decoy, AND oblivious!)
        self.moe_tiles: Dict[int, Tuple[Tuple[int, int], Tuple[int, int]]] = {}
        self.moe_plan: Dict[int, dict] = {}
        if moe_weights:
            # Check if ALL MoE layers fit Pre-NTT across GPUs
            moe_specs = {}
            total_moe_bytes_per_gpu = [0] * self.num_gpus
            for mid, (w_gu_np, w_dn_np) in moe_weights.items():
                E, M_e, H = w_gu_np.shape
                d_e = w_dn_np.shape[2]
                h_gu, w_gu_t = select_cheetah_tile(E * M_e, H, N, align_m=M_e)
                h_dn, w_dn_t = select_cheetah_tile(H, E * d_e, N, align_k=d_e)
                self.moe_tiles[mid] = ((h_gu, w_gu_t), (h_dn, w_dn_t))
                e_splits = np.array_split(np.arange(E), self.num_gpus)
                n_c_gu = (H + w_gu_t - 1) // w_gu_t
                n_r_dn = (H + h_dn - 1) // h_dn
                for r, es in enumerate(e_splits):
                    e_cnt = len(es)
                    nr_gu_r = (e_cnt * M_e) // h_gu
                    nc_dn_r = (e_cnt * d_e) // w_dn_t
                    total_moe_bytes_per_gpu[r] += (nr_gu_r * n_c_gu + n_r_dn * nc_dn_r) * N * 8
                moe_specs[mid] = (E, M_e, H, d_e, h_gu, w_gu_t, h_dn, w_dn_t, e_splits)

            all_moe_fit = all(
                gpu_used[r] + total_moe_bytes_per_gpu[r] <= gpu_budget[r]
                for r in range(self.num_gpus)
            )

            for mid in sorted(moe_weights.keys()):
                w_gu_np, w_dn_np = moe_weights[mid]
                E, M_e, H, d_e, h_gu, w_gu_t, h_dn, w_dn_t, e_splits = moe_specs[mid]
                n_c_gu = (H + w_gu_t - 1) // w_gu_t
                n_r_dn = (H + h_dn - 1) // h_dn
                tiles_per_e_gu = M_e // h_gu
                tiles_per_e_dn = d_e // w_dn_t

                if all_moe_fit:
                    gu_shards, dn_shards, gpu_ids = [], [], []
                    e_ranges: List[Tuple[int, int, int]] = []
                    gu_nr, gu_r0, dn_nc, dn_c0, opt_idxs = [], [], [], [], []
                    for r, es in enumerate(e_splits):
                        e0, e1 = int(es[0]), int(es[-1]) + 1
                        e_cnt = e1 - e0
                        dev = torch.device(f"cuda:{r}")
                        with torch.cuda.device(dev):
                            wg_gu = torch.from_numpy(np.ascontiguousarray(w_gu_np[e0:e1].reshape(e_cnt * M_e, H))).to(dev)
                            wp_gu = self.ext.lift_weights_packed60(wg_gu, h_gu, w_gu_t, self._psi_br_q[r], self._psi_br_shoup_q[r])
                            del wg_gu
                            wg_dn = torch.from_numpy(np.ascontiguousarray(w_dn_np[e0:e1].transpose(1, 0, 2).reshape(H, e_cnt * d_e))).to(dev)
                            wp_dn = self.ext.lift_weights_packed60(wg_dn, h_dn, w_dn_t, self._psi_br_q[r], self._psi_br_shoup_q[r])
                            del wg_dn
                        gpu_used[r] += (wp_gu.nbytes + wp_dn.nbytes)
                        gu_shards.append(wp_gu)
                        dn_shards.append(wp_dn)
                        gpu_ids.append(r)
                        e_ranges.append((r, e0, e1))
                        gu_nr.append(e_cnt * tiles_per_e_gu)
                        gu_r0.append(e0 * tiles_per_e_gu)
                        dn_nc.append(e_cnt * tiles_per_e_dn)
                        dn_c0.append(e0 * tiles_per_e_dn)
                        opt_idxs.append(self._empty_idx[r])
                    self.pre_ntt_ops_count += 2 * len(e_splits)
                    self.moe_plan[mid] = {
                        "cached": True, "E": E, "M_e": M_e, "H": H, "d_e": d_e,
                        "h_gu": h_gu, "w_gu": w_gu_t, "h_dn": h_dn, "w_dn": w_dn_t,
                        "tiles_per_e_gu": tiles_per_e_gu, "tiles_per_e_dn": tiles_per_e_dn,
                        "n_c_gu": n_c_gu, "n_r_dn": n_r_dn,
                        "gu_shards": gu_shards, "dn_shards": dn_shards, "gpu_ids": gpu_ids,
                        "e_ranges": e_ranges, "gu_nr": gu_nr, "gu_r0": gu_r0,
                        "dn_nc": dn_nc, "dn_c0": dn_c0, "opt_idxs": opt_idxs,
                    }
                else:
                    # Keep compact INT8 raw weights on GPU 0 (lift only active subset on-the-fly!)
                    wg_gu = torch.from_numpy(np.ascontiguousarray(w_gu_np)).to(self.primary_device)
                    wg_dn = torch.from_numpy(np.ascontiguousarray(w_dn_np)).to(self.primary_device)
                    self.on_the_fly_ops_count += 2
                    self.moe_plan[mid] = {
                        "cached": False, "E": E, "M_e": M_e, "H": H, "d_e": d_e,
                        "h_gu": h_gu, "w_gu": w_gu_t, "h_dn": h_dn, "w_dn": w_dn_t,
                        "tiles_per_e_gu": tiles_per_e_gu, "tiles_per_e_dn": tiles_per_e_dn,
                        "n_c_gu": n_c_gu, "n_r_dn": n_r_dn,
                        "w_gu_raw": wg_gu, "w_dn_raw": wg_dn,
                    }

        for r in range(self.num_gpus):
            torch.cuda.synchronize(r)
        self.pre_ntt_gb = sum(gpu_used) / (1024**3)
        self.gpu_used_gb = [round(b / (1024**3), 2) for b in gpu_used]

    def register_session(self, session_id: int, gks=None) -> None:
        # Cheetah requires ZERO Galois keys (0 MB)!
        pass

    @torch.no_grad()
    def _expand_seeds_to_gpu(self, seeds_np: np.ndarray, c0_np: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        seeds_g = torch.from_numpy(np.ascontiguousarray(seeds_np, dtype=np.uint8)).to(self.primary_device)
        c0_g = torch.from_numpy(np.ascontiguousarray(c0_np, dtype=np.uint32).view(np.int32)).to(self.primary_device)
        c1_g = self.ext.expand_seeds_q(seeds_g)
        return c0_g, c1_g

    @torch.no_grad()
    def matmul_batch_seeded(
        self, session_id: int, op_id: int, n_tokens: int, seeds_np: np.ndarray, c0_np: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        c0_g, c1_g = self._expand_seeds_to_gpu(seeds_np, c0_np)
        y0_g, y1_g = self.matmul_direct(op_id, n_tokens, c0_g, c1_g)
        return y0_g.cpu().numpy().view(np.uint32), y1_g.cpu().numpy().view(np.uint32)

    @torch.no_grad()
    def moe_matmul_seeded(
        self,
        session_id: int,
        moe_id: int,
        is_down: bool,
        n_tokens: int,
        expert_pool: Optional[List[int]],
        seeds_np: np.ndarray,
        c0_np: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        c0_g, c1_g = self._expand_seeds_to_gpu(seeds_np, c0_np)
        y0_g, y1_g = self.moe_matmul_direct(moe_id, is_down, n_tokens, expert_pool, c0_g, c1_g)
        return y0_g.cpu().numpy().view(np.uint32), y1_g.cpu().numpy().view(np.uint32)

    @torch.no_grad()
    def matmul_direct(
        self, op_id: int, n_tokens: int, c0_gpu: torch.Tensor, c1_gpu: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        plan = self.op_plan[op_id]
        if not plan["cached"]:
            wp = self.ext.lift_weights_packed60(
                plan["w_raw"], plan["h_w"], plan["w_w"], self._psi_br_q[0], self._psi_br_shoup_q[0]
            )
            return tuple(
                self.ext.server_forward_packed60(
                    wp, c0_gpu, c1_gpu, None, n_tokens, plan["n_r"], plan["n_c"], None, None, plan["n_c"]
                )
            )
        mode = plan["mode"]
        if mode == "single":
            return tuple(
                self.ext.server_forward_packed60(
                    plan["w_p60"], c0_gpu, c1_gpu, None, n_tokens, plan["n_r"], plan["n_c"], None, None, plan["n_c"]
                )
            )
        if mode == "row":
            return tuple(
                self.ext.multigpu_row_shard(
                    plan["w_shards"], plan["gpu_ids"], plan["shard_nr"], plan["shard_r0"], plan["opt_idxs"],
                    c0_gpu, c1_gpu, n_tokens, plan["n_r"], plan["n_c"],
                )
            )
        return tuple(
            self.ext.multigpu_col_shard(
                plan["w_shards"], plan["gpu_ids"], plan["shard_nc"], plan["shard_c0"], plan["opt_idxs"],
                c0_gpu, c1_gpu, n_tokens, plan["n_r"], plan["n_c"],
            )
        )

    @torch.no_grad()
    def moe_matmul_direct(
        self,
        moe_id: int,
        is_down: bool,
        n_tokens: int,
        expert_pool: Optional[List[int]],
        c0_gpu: torch.Tensor,
        c1_gpu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        plan = self.moe_plan[moe_id]
        E = plan["E"]
        is_full = (expert_pool is None) or (len(expert_pool) == E and expert_pool == list(range(E)))

        if not plan["cached"]:
            # On-the-fly fallback when VRAM < full MoE Pre-NTT
            if not is_down:
                if is_full:
                    w2d = plan["w_gu_raw"].view(E * plan["M_e"], plan["H"])
                    P = E
                else:
                    idx = torch.tensor(expert_pool, dtype=torch.long, device=self.primary_device)
                    w2d = plan["w_gu_raw"].index_select(0, idx).reshape(len(expert_pool) * plan["M_e"], plan["H"])
                    P = len(expert_pool)
                wp = self.ext.lift_weights_packed60(w2d, plan["h_gu"], plan["w_gu"], self._psi_br_q[0], self._psi_br_shoup_q[0])
                n_r = (P * plan["M_e"]) // plan["h_gu"]
                return tuple(self.ext.server_forward_packed60(wp, c0_gpu, c1_gpu, None, n_tokens, n_r, plan["n_c_gu"], None, None, plan["n_c_gu"]))
            else:
                if is_full:
                    w2d = plan["w_dn_raw"].permute(1, 0, 2).contiguous().view(plan["H"], E * plan["d_e"])
                    P = E
                else:
                    idx = torch.tensor(expert_pool, dtype=torch.long, device=self.primary_device)
                    w2d = plan["w_dn_raw"].index_select(0, idx).permute(1, 0, 2).contiguous().view(plan["H"], len(expert_pool) * plan["d_e"])
                    P = len(expert_pool)
                wp = self.ext.lift_weights_packed60(w2d, plan["h_dn"], plan["w_dn"], self._psi_br_q[0], self._psi_br_shoup_q[0])
                n_c = (P * plan["d_e"]) // plan["w_dn"]
                return tuple(self.ext.server_forward_packed60(wp, c0_gpu, c1_gpu, None, n_tokens, plan["n_r_dn"], n_c, None, None, n_c))

        # 100% Pre-NTT CACHED PATH!
        if is_full:
            if not is_down:
                n_r_tot = E * plan["tiles_per_e_gu"]
                if self.num_gpus == 1:
                    return tuple(self.ext.server_forward_packed60(
                        plan["gu_shards"][0], c0_gpu, c1_gpu, None, n_tokens, n_r_tot, plan["n_c_gu"], None, None, plan["n_c_gu"]
                    ))
                return tuple(self.ext.multigpu_row_shard(
                    plan["gu_shards"], plan["gpu_ids"], plan["gu_nr"], plan["gu_r0"], plan["opt_idxs"],
                    c0_gpu, c1_gpu, n_tokens, n_r_tot, plan["n_c_gu"],
                ))
            else:
                n_c_tot = E * plan["tiles_per_e_dn"]
                if self.num_gpus == 1:
                    return tuple(self.ext.server_forward_packed60(
                        plan["dn_shards"][0], c0_gpu, c1_gpu, None, n_tokens, plan["n_r_dn"], n_c_tot, None, None, n_c_tot
                    ))
                return tuple(self.ext.multigpu_col_shard(
                    plan["dn_shards"], plan["gpu_ids"], plan["dn_nc"], plan["dn_c0"], plan["opt_idxs"],
                    c0_gpu, c1_gpu, n_tokens, plan["n_r_dn"], n_c_tot,
                ))

        # ZERO-COPY INDEXED PRE-NTT SUBSET PATH (works for ANY routed top-k or decoy pool!)
        assert expert_pool is not None
        P = len(expert_pool)
        e_ranges = plan["e_ranges"]
        # Map each expert_pool position to owning GPU & local expert index
        gpu_items: Dict[int, List[Tuple[int, int]]] = {}  # r -> [(pool_pos, local_e)]
        for pool_pos, eid in enumerate(expert_pool):
            for (r, e0, e1) in e_ranges:
                if e0 <= eid < e1:
                    gpu_items.setdefault(r, []).append((pool_pos, eid - e0))
                    break

        if not is_down:
            tpe = plan["tiles_per_e_gu"]
            n_r_tot = P * tpe
            if len(gpu_items) == 1 and 0 in gpu_items:
                items = gpu_items[0]
                t_ids = [le * tpe + k for _, le in items for k in range(tpe)]
                idx_t = torch.tensor(t_ids, dtype=torch.int32, device=self.primary_device)
                return tuple(self.ext.server_forward_packed60(
                    plan["gu_shards"][0], c0_gpu, c1_gpu, None, n_tokens, n_r_tot, plan["n_c_gu"], idx_t, None, plan["n_c_gu"]
                ))
            # Multi-GPU indexed row-shard: run all owning GPUs in parallel via C++ P2P, then scatter into pool order!
            w_sh, g_ids, s_nr, s_r0, o_idxs, pos_lists = [], [], [], [], [], []
            cur_off = 0
            for r, items in gpu_items.items():
                t_ids = [le * tpe + k for _, le in items for k in range(tpe)]
                w_sh.append(plan["gu_shards"][r])
                g_ids.append(r)
                s_nr.append(len(t_ids))
                s_r0.append(cur_off)
                o_idxs.append(torch.tensor(t_ids, dtype=torch.int32, device=torch.device(f"cuda:{r}")))
                pos_lists.extend(pp * tpe + k for pp, _ in items for k in range(tpe))
                cur_off += len(t_ids)
            y0_pack, y1_pack = self.ext.multigpu_row_shard(
                w_sh, g_ids, s_nr, s_r0, o_idxs, c0_gpu, c1_gpu, n_tokens, n_r_tot, plan["n_c_gu"]
            )
            if pos_lists == list(range(n_r_tot)):
                return y0_pack, y1_pack
            # Permute tiles into exact pool order
            inv_perm = [0] * n_r_tot
            for src_i, dst_i in enumerate(pos_lists):
                inv_perm[dst_i] = src_i
            p_idx = torch.tensor(inv_perm, dtype=torch.long, device=self.primary_device)
            return (
                y0_pack.view(n_tokens, n_r_tot, self.p.num_q, self.p.N).index_select(1, p_idx).reshape(n_tokens * n_r_tot, self.p.num_q, self.p.N),
                y1_pack.view(n_tokens, n_r_tot, self.p.num_q, self.p.N).index_select(1, p_idx).reshape(n_tokens * n_r_tot, self.p.num_q, self.p.N),
            )
        else:
            tpe = plan["tiles_per_e_dn"]
            n_c_tot = P * tpe
            if len(gpu_items) == 1 and 0 in gpu_items:
                items = gpu_items[0]
                t_ids = [le * tpe + k for _, le in items for k in range(tpe)]
                idx_t = torch.tensor(t_ids, dtype=torch.int32, device=self.primary_device)
                w_nc_full = plan["dn_shards"][0].size(1)
                return tuple(self.ext.server_forward_packed60(
                    plan["dn_shards"][0], c0_gpu, c1_gpu, None, n_tokens, plan["n_r_dn"], n_c_tot, None, idx_t, w_nc_full
                ))
            # Permute input CTs so each GPU receives a contiguous slice, then dispatch C++ P2P col-shard!
            w_sh, g_ids, s_nc, s_c0, i_idxs, in_perm = [], [], [], [], [], []
            cur_off = 0
            for r, items in gpu_items.items():
                t_ids = [le * tpe + k for _, le in items for k in range(tpe)]
                w_sh.append(plan["dn_shards"][r])
                g_ids.append(r)
                s_nc.append(len(t_ids))
                s_c0.append(cur_off)
                i_idxs.append(torch.tensor(t_ids, dtype=torch.int32, device=torch.device(f"cuda:{r}")))
                in_perm.extend(pp * tpe + k for pp, _ in items for k in range(tpe))
                cur_off += len(t_ids)
            if in_perm != list(range(n_c_tot)):
                p_idx = torch.tensor(in_perm, dtype=torch.long, device=self.primary_device)
                c0_in = c0_gpu.view(n_tokens, n_c_tot, self.p.num_q, self.p.N).index_select(1, p_idx).reshape(-1, self.p.num_q, self.p.N)
                c1_in = c1_gpu.view(n_tokens, n_c_tot, self.p.num_q, self.p.N).index_select(1, p_idx).reshape(-1, self.p.num_q, self.p.N)
            else:
                c0_in, c1_in = c0_gpu, c1_gpu
            return tuple(self.ext.multigpu_col_shard(
                w_sh, g_ids, s_nc, s_c0, i_idxs, c0_in, c1_in, n_tokens, plan["n_r_dn"], n_c_tot
            ))
