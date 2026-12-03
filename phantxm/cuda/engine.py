"""Perfmaxxed NVIDIA H100/H200 RNS-BGV BSGS Engine (3-Limb & 2-Limb + Half-Ring Zero-Swap + MoE)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.cpp_extension import load as load_cuda_ext

from phantxm.compiler.splitter import LinearOpSpec
from phantxm.crypto.bgv import BGVContext, Ciphertext, GaloisKeySet
from phantxm.crypto.bsgs import get_half_mode


_CUDA_MODS: Dict[int, object] = {}


def _shoup(val: np.ndarray | int, p: int):
    if isinstance(val, int):
        return (val << 32) // p
    return ((val.astype(np.uint64) << 32) // np.uint64(p)).astype(np.uint32)


def get_cuda_ext(num_q: int = 3):
    if num_q not in _CUDA_MODS:
        if num_q == 2:
            src = Path(__file__).parent / "kernels_2limb.cu"
            name = "phantxm_cuda_kernels_2limb_v12"
        else:
            src = Path(__file__).parent / "kernels.cu"
            name = "phantxm_cuda_kernels_v6"
        _CUDA_MODS[num_q] = load_cuda_ext(
            name=name,
            sources=[str(src)],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
            verbose=False,
        )
    return _CUDA_MODS[num_q]


class CUDABSGSEngine:
    """High-throughput single-GPU NVIDIA H100/H200 RNS-BGV BSGS Engine.

    Supports:
      - 3-Limb 78-bit (INT8xINT10, 80-bit packed Pre-NTT) AND 2-Limb 60-bit (W4/5/6xA8, 64-bit Packed60!)
      - Half-Ring Zero-Swap BSGS (K<=2048 or M<=2048 -> 63 baby rots, ZERO cross_diags, 2x faster!)
      - Dynamic Expert-Pool MoE (oblivious all-E, decoy pool M, or routed top-k!)
      - Zero-copy Direct GPU ciphertext tensor path + pinned host staging
    """

    def __init__(
        self,
        ops: Dict[int, LinearOpSpec],
        weights_int8: Dict[int, np.ndarray],
        ctx: BGVContext,
        pre_ntt_budget_gb: float | None = None,
        device: torch.device | str | int = "cuda:0",
        use_half_ring: bool = True,
        cache_lm_head: bool = False,
        moe_weights: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
        forced_half_mode: Optional[Dict[int, int]] = None,
    ) -> None:
        assert torch.cuda.is_available(), "CUDA device required for CUDABSGSEngine"
        self.device = torch.device(device)
        self.ctx = ctx
        self.p = ctx.params
        self.num_q = self.p.num_q
        self.ext = get_cuda_ext(self.num_q)
        self.ops = ops
        self.use_half_ring = use_half_ring

        with torch.cuda.device(self.device):
            is_gpu0 = (self.device.index in (None, 0))
            if pre_ntt_budget_gb is None:
                free_b, _ = torch.cuda.mem_get_info(self.device)
                reserve = (5.5 if is_gpu0 else 4.0) if self.num_q == 2 else 9.0
                pre_ntt_budget_gb = max(0.0, (free_b / (1024**3)) - reserve)

            # Upload NTT twiddle & 32-bit Shoup tables
            psi_br_list = [plan.psi_br.astype(np.uint32) for plan in ctx.ntt_qp]
            psi_inv_list = [plan.psi_inv_br.astype(np.uint32) for plan in ctx.ntt_qp]
            psi_br_s_list = [_shoup(arr, mod) for arr, mod in zip(psi_br_list, self.p.all_primes)]
            psi_inv_s_list = [_shoup(arr, mod) for arr, mod in zip(psi_inv_list, self.p.all_primes)]

            self.psi_br_qp = torch.tensor(
                np.stack(psi_br_list, axis=0).view(np.int32), dtype=torch.int32, device=self.device
            )
            self.psi_br_shoup_qp = torch.tensor(
                np.stack(psi_br_s_list, axis=0).view(np.int32), dtype=torch.int32, device=self.device
            )
            self.psi_inv_br_qp = torch.tensor(
                np.stack(psi_inv_list, axis=0).view(np.int32), dtype=torch.int32, device=self.device
            )
            self.psi_inv_br_shoup_qp = torch.tensor(
                np.stack(psi_inv_s_list, axis=0).view(np.int32), dtype=torch.int32, device=self.device
            )

            n_inv_arr = np.array([plan.n_inv for plan in ctx.ntt_qp], dtype=np.uint32)
            n_inv_s_arr = np.array(
                [_shoup(int(plan.n_inv), mod) for plan, mod in zip(ctx.ntt_qp, self.p.all_primes)],
                dtype=np.uint32,
            )
            self.n_inv_qp = torch.tensor(n_inv_arr.view(np.int32), dtype=torch.int32, device=self.device)
            self.n_inv_shoup_qp = torch.tensor(n_inv_s_arr.view(np.int32), dtype=torch.int32, device=self.device)

            psi_inv_t = ctx.encoder.ntt_t.psi_inv_br.astype(np.uint32)
            self.psi_inv_br_t = torch.tensor(psi_inv_t.view(np.int32), dtype=torch.int32, device=self.device)
            self.psi_inv_br_t_shoup = torch.tensor(
                _shoup(psi_inv_t, self.p.t).view(np.int32), dtype=torch.int32, device=self.device
            )
            self.n_inv_t = int(ctx.encoder.ntt_t.n_inv)
            self.n_inv_t_shoup = int(_shoup(self.n_inv_t, self.p.t))
            self.ntt_to_slot = torch.tensor(
                ctx.encoder.ntt_to_slot.astype(np.int32), dtype=torch.int32, device=self.device
            )

            p_inv_arr = np.array(self.p.p_inv_mod_q, dtype=np.uint32)
            p_inv_s_arr = np.array(
                [_shoup(int(v), q) for v, q in zip(self.p.p_inv_mod_q, self.p.q_primes)],
                dtype=np.uint32,
            )
            self.p_inv_mod_q = torch.tensor(p_inv_arr.view(np.int32), dtype=torch.int32, device=self.device)
            self.p_inv_mod_q_shoup = torch.tensor(p_inv_s_arr.view(np.int32), dtype=torch.int32, device=self.device)
            self.t_inv_mod_p = int(self.p.t_inv_mod_p)
            self.t_inv_mod_p_shoup = int(_shoup(self.t_inv_mod_p, self.p.p_prime))
            if self.num_q == 2:
                q0_i, q1_i = int(self.p.q_primes[0]), int(self.p.q_primes[1])
                self.t_inv_q1 = pow(int(self.p.t) % q1_i, -1, q1_i)
                self.t_inv_q1_shoup = int(_shoup(self.t_inv_q1, q1_i))
                self.q1_inv_q0 = pow(q1_i % q0_i, -1, q0_i)
                self.q1_inv_q0_shoup = int(_shoup(self.q1_inv_q0, q0_i))
            else:
                self.t_inv_q1 = self.t_inv_q1_shoup = self.q1_inv_q0 = self.q1_inv_q0_shoup = 0

            # Canonical ordering of all 158 single-hoist Galois keys
            baby_steps = list(range(1, self.p.baby_steps))
            swap_baby_steps = [-(k + 1) for k in range(self.p.baby_steps)]
            giant_steps = [j * self.p.baby_steps for j in range(1, self.p.giant_steps)]
            self.step_order = baby_steps + swap_baby_steps + giant_steps

            self.perms_gpu = torch.tensor(
                np.stack([ctx.get_perm(s) for s in self.step_order], axis=0).astype(np.int32),
                dtype=torch.int32,
                device=self.device,
            )
            n_b = len(baby_steps)
            n_sb = len(swap_baby_steps)
            self.baby_only_kids = torch.arange(0, n_b, dtype=torch.int32, device=self.device)
            self.all_baby_kids = torch.arange(0, n_b + n_sb, dtype=torch.int32, device=self.device)
            self.giant_kids = torch.arange(
                n_b + n_sb, len(self.step_order), dtype=torch.int32, device=self.device
            )

            self.session_gks: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            self.op_half_mode: Dict[int, int] = {}
            self.op_diags_int8: Dict[int, tuple] = {}
            self.op_raw_int8: Dict[int, torch.Tensor] = {}
            self.op_ntt_cache: Dict[int, tuple] = {}
            # MoE storage: moe_id -> (w_gu_gpu [E, 2*d, H] int8, w_down_gpu [E, H, d] int8)
            self.moe_raw: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            self.moe_ntt_cache_gu: Dict[int, tuple] = {}
            self.moe_ntt_cache_down: Dict[int, tuple] = {}
            self.moe_half_mode_gu: Dict[int, int] = {}
            self.moe_half_mode_down: Dict[int, int] = {}

            bytes_per_elem = 8 if self.num_q == 2 else 10
            budget_bytes = int(pre_ntt_budget_gb * (1024**3))
            used_bytes = 0
            min_free_bytes = int((5.0 if is_gpu0 else 3.5) * (1024**3)) if self.num_q == 2 else int(9.0 * (1024**3))

            # 0. Keep MoE raw weights on CPU initially if full Pre-NTT will fit (saves 8+ GB/GPU on 35B MoE!)
            raw_moe_bytes = 0
            moe_will_cache_all = False
            if moe_weights:
                total_moe_ntt = 0
                for mid in sorted(moe_weights.keys()):
                    w_gu_np, w_dn_np = moe_weights[mid]
                    E, M_e, H = w_gu_np.shape
                    d_e = w_dn_np.shape[2]
                    hm_gu = get_half_mode(E * M_e, H, self.p.half_N) if self.use_half_ring else 0
                    hm_dn = get_half_mode(H, E * d_e, self.p.half_N) if self.use_half_ring else 0
                    self.moe_half_mode_gu[mid] = hm_gu
                    self.moe_half_mode_down[mid] = hm_dn
                    n_out_gu, n_in_gu = (E * M_e + self.p.N - 1) // self.p.N, (H + self.p.N - 1) // self.p.N
                    n_out_dn, n_in_dn = (H + self.p.N - 1) // self.p.N, (E * d_e + self.p.N - 1) // self.p.N
                    total_moe_ntt += (1 if hm_gu != 0 else 2) * n_out_gu * n_in_gu * self.p.giant_steps * self.p.baby_steps * self.p.N * bytes_per_elem
                    total_moe_ntt += (1 if hm_dn != 0 else 2) * n_out_dn * n_in_dn * self.p.giant_steps * self.p.baby_steps * self.p.N * bytes_per_elem
                    raw_moe_bytes += w_gu_np.nbytes + w_dn_np.nbytes

                # Estimate dense Pre-NTT bytes so we know whether full MoE Pre-NTT fits
                est_dense_ntt = 0
                for oid, op in ops.items():
                    if op.name == "lm_head" and not cache_lm_head:
                        continue
                    hm = forced_half_mode[oid] if (forced_half_mode is not None and oid in forced_half_mode) else (get_half_mode(op.out_features, op.in_features, self.p.half_N) if self.use_half_ring else 0)
                    no, ni = (op.out_features + self.p.N - 1) // self.p.N, (op.in_features + self.p.N - 1) // self.p.N
                    est_dense_ntt += (1 if hm != 0 else 2) * no * ni * self.p.giant_steps * self.p.baby_steps * self.p.N * bytes_per_elem

                free_start, _ = torch.cuda.mem_get_info(self.device)
                moe_will_cache_all = (est_dense_ntt + total_moe_ntt <= budget_bytes) and (free_start - est_dense_ntt - total_moe_ntt >= min_free_bytes)
                keep_raw_on_gpu = (not moe_will_cache_all) or ((free_start - est_dense_ntt - total_moe_ntt - raw_moe_bytes) >= int(16.0 * (1024**3)))

                for mid in sorted(moe_weights.keys()):
                    w_gu_np, w_dn_np = moe_weights[mid]
                    if not keep_raw_on_gpu:
                        # Keep raw INT8 on CPU when VRAM is tight (saves 8+ GB/GPU on 2x H200 / 4x H100!)
                        self.moe_raw[mid] = (
                            torch.from_numpy(np.ascontiguousarray(w_gu_np)),
                            torch.from_numpy(np.ascontiguousarray(w_dn_np)),
                        )
                    else:
                        self.moe_raw[mid] = (
                            torch.from_numpy(np.ascontiguousarray(w_gu_np)).to(self.device),
                            torch.from_numpy(np.ascontiguousarray(w_dn_np)).to(self.device),
                        )
                if not moe_will_cache_all:
                    budget_bytes = max(0, budget_bytes - raw_moe_bytes)

            remaining_dense_raw = sum(w.nbytes for w in weights_int8.values())

            def _can_fit_ntt(ntt_bytes: int, future_raw: int = 0) -> bool:
                if used_bytes + ntt_bytes > budget_bytes:
                    return False
                free_now, _ = torch.cuda.mem_get_info(self.device)
                return (free_now - ntt_bytes - future_raw) >= min_free_bytes

            # 1. Load dense linear ops (cache non-lm_head first, then lm_head if cache_lm_head=True)
            ordered_oids = sorted(
                weights_int8.keys(),
                key=lambda oid: (1 if ops[oid].name == "lm_head" else 0, oid),
            )
            for oid in ordered_oids:
                w_np = weights_int8[oid]
                remaining_dense_raw -= w_np.nbytes
                op = ops[oid]
                M, K = op.out_features, op.in_features
                if forced_half_mode is not None and oid in forced_half_mode:
                    hm = forced_half_mode[oid]
                else:
                    hm = get_half_mode(M, K, self.p.half_N) if self.use_half_ring else 0
                self.op_half_mode[oid] = hm
                n_out = (M + self.p.N - 1) // self.p.N
                n_in = (K + self.p.N - 1) // self.p.N

                w_gpu = torch.from_numpy(np.ascontiguousarray(w_np)).to(self.device)
                can_cache = (op.name != "lm_head") or cache_lm_head
                mult = 1 if hm != 0 else 2
                ntt_bytes = mult * n_out * n_in * self.p.giant_steps * self.p.baby_steps * self.p.N * bytes_per_elem
                if can_cache and _can_fit_ntt(ntt_bytes, future_raw=remaining_dense_raw):
                    if hm != 0:
                        same_i8 = self.ext.extract_bsgs_diags_half(w_gpu, n_out, n_in, hm)
                        del w_gpu
                        self.op_ntt_cache[oid] = self._lift_packed(same_i8, None)
                        del same_i8
                    else:
                        same_i8, cross_i8 = self.ext.extract_bsgs_diags(w_gpu, n_out, n_in)
                        del w_gpu
                        self.op_ntt_cache[oid] = self._lift_packed(same_i8, cross_i8)
                        del same_i8, cross_i8
                    used_bytes += ntt_bytes
                else:
                    # Keep compact raw INT8 on GPU (2.5x smaller than padded BSGS diagonals -> fits 30B+ easily!)
                    self.op_raw_int8[oid] = w_gpu

            # 2. Pre-NTT cache all-E MoE ops ONLY when the full MoE stack fits in remaining VRAM
            # (e.g. LFM2-8B-A1B on 1x GPU or larger MoEs on multi-GPU). Avoids 250s partial-cache cold starts!
            if moe_weights:
                total_moe_ntt = 0
                for mid, (w_gu, w_dn) in self.moe_raw.items():
                    E, M_e, H = w_gu.shape
                    d_e = w_dn.shape[2]
                    hm_gu, hm_dn = self.moe_half_mode_gu[mid], self.moe_half_mode_down[mid]
                    n_out_gu, n_in_gu = (E * M_e + self.p.N - 1) // self.p.N, (H + self.p.N - 1) // self.p.N
                    n_out_dn, n_in_dn = (H + self.p.N - 1) // self.p.N, (E * d_e + self.p.N - 1) // self.p.N
                    total_moe_ntt += (1 if hm_gu != 0 else 2) * n_out_gu * n_in_gu * self.p.giant_steps * self.p.baby_steps * self.p.N * bytes_per_elem
                    total_moe_ntt += (1 if hm_dn != 0 else 2) * n_out_dn * n_in_dn * self.p.giant_steps * self.p.baby_steps * self.p.N * bytes_per_elem

                if moe_will_cache_all or _can_fit_ntt(total_moe_ntt):
                    for mid in sorted(self.moe_raw.keys()):
                        w_gu_src, w_dn_src = self.moe_raw[mid]
                        w_gu = w_gu_src if w_gu_src.device == self.device else w_gu_src.to(self.device)
                        w_dn = w_dn_src if w_dn_src.device == self.device else w_dn_src.to(self.device)
                        E, M_e, H = w_gu.shape
                        d_e = w_dn.shape[2]
                        M_all_gu = E * M_e
                        K_all_dn = E * d_e
                        hm_gu = self.moe_half_mode_gu[mid]
                        hm_dn = self.moe_half_mode_down[mid]

                        n_out_gu = (M_all_gu + self.p.N - 1) // self.p.N
                        n_in_gu = (H + self.p.N - 1) // self.p.N
                        mult_gu = 1 if hm_gu != 0 else 2
                        gu_bytes = mult_gu * n_out_gu * n_in_gu * self.p.giant_steps * self.p.baby_steps * self.p.N * bytes_per_elem

                        n_out_dn = (H + self.p.N - 1) // self.p.N
                        n_in_dn = (K_all_dn + self.p.N - 1) // self.p.N
                        mult_dn = 1 if hm_dn != 0 else 2
                        dn_bytes = mult_dn * n_out_dn * n_in_dn * self.p.giant_steps * self.p.baby_steps * self.p.N * bytes_per_elem

                        w_gu_2d = w_gu.view(M_all_gu, H)
                        if hm_gu != 0:
                            s_gu = self.ext.extract_bsgs_diags_half(w_gu_2d, n_out_gu, n_in_gu, hm_gu)
                            self.moe_ntt_cache_gu[mid] = self._lift_packed(s_gu, None)
                            del s_gu
                        else:
                            s_gu, c_gu = self.ext.extract_bsgs_diags(w_gu_2d, n_out_gu, n_in_gu)
                            self.moe_ntt_cache_gu[mid] = self._lift_packed(s_gu, c_gu)
                            del s_gu, c_gu
                        used_bytes += gu_bytes

                        w_dn_2d = w_dn.permute(1, 0, 2).contiguous().view(H, K_all_dn)
                        if hm_dn != 0:
                            s_dn = self.ext.extract_bsgs_diags_half(w_dn_2d, n_out_dn, n_in_dn, hm_dn)
                            self.moe_ntt_cache_down[mid] = self._lift_packed(s_dn, None)
                            del s_dn
                        else:
                            s_dn, c_dn = self.ext.extract_bsgs_diags(w_dn_2d, n_out_dn, n_in_dn)
                            self.moe_ntt_cache_down[mid] = self._lift_packed(s_dn, c_dn)
                            del s_dn, c_dn
                        used_bytes += dn_bytes
                        del w_gu, w_dn, w_gu_2d, w_dn_2d
                    if moe_will_cache_all:
                        torch.cuda.empty_cache()

            torch.cuda.synchronize(self.device)
            self.pre_ntt_ops_count = len(self.op_ntt_cache) + len(self.moe_ntt_cache_gu) + len(self.moe_ntt_cache_down)
            self.on_the_fly_ops_count = len(self.op_diags_int8) + len(self.op_raw_int8) + 2 * (len(self.moe_raw) - len(self.moe_ntt_cache_gu))
            self.pre_ntt_gb = used_bytes / (1024**3)
            self._pin_in: dict[int, torch.Tensor] = {}
            self._pin_out0: dict[int, torch.Tensor] = {}
            self._pin_out1: dict[int, torch.Tensor] = {}
            self._pin_ms1: dict[int, torch.Tensor] = {}

    def _lift_packed(self, same_i8: torch.Tensor, cross_i8: Optional[torch.Tensor]) -> tuple:
        if self.num_q == 2:
            ws = self.ext.lift_int8_diags_to_packed60(
                same_i8, self.ntt_to_slot, self.psi_inv_br_t, self.psi_inv_br_t_shoup,
                self.n_inv_t, self.n_inv_t_shoup, self.psi_br_qp, self.psi_br_shoup_qp,
            )
            if cross_i8 is None:
                return (ws,)
            wc = self.ext.lift_int8_diags_to_packed60(
                cross_i8, self.ntt_to_slot, self.psi_inv_br_t, self.psi_inv_br_t_shoup,
                self.n_inv_t, self.n_inv_t_shoup, self.psi_br_qp, self.psi_br_shoup_qp,
            )
            return (ws, wc)
        else:
            ws_lo, ws_hi = self.ext.lift_int8_diags_to_packed80(
                same_i8, self.ntt_to_slot, self.psi_inv_br_t, self.psi_inv_br_t_shoup,
                self.n_inv_t, self.n_inv_t_shoup, self.psi_br_qp, self.psi_br_shoup_qp,
            )
            if cross_i8 is None:
                return (ws_lo, ws_hi)
            wc_lo, wc_hi = self.ext.lift_int8_diags_to_packed80(
                cross_i8, self.ntt_to_slot, self.psi_inv_br_t, self.psi_inv_br_t_shoup,
                self.n_inv_t, self.n_inv_t_shoup, self.psi_br_qp, self.psi_br_shoup_qp,
            )
            return (ws_lo, ws_hi, wc_lo, wc_hi)

    def _get_pin(self, cache: dict, B: int) -> torch.Tensor:
        t = cache.get(B)
        if t is None:
            t = torch.empty((B, self.p.num_q, self.p.N), dtype=torch.int32, pin_memory=True)
            cache[B] = t
        return t

    def register_session(self, session_id: int, gks: GaloisKeySet) -> None:
        gks.expand_all(self.p)
        b_list = [gks.keys[s].b_ntt.astype(np.uint32).view(np.int32) for s in self.step_order]
        a_list = [gks.keys[s].a_ntt.astype(np.uint32).view(np.int32) for s in self.step_order]
        with torch.cuda.device(self.device):
            gk_b = torch.from_numpy(np.stack(b_list, axis=0)).to(self.device, non_blocking=True)
            gk_a = torch.from_numpy(np.stack(a_list, axis=0)).to(self.device, non_blocking=True)
            self.session_gks[session_id] = (gk_b, gk_a)
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def matmul_tensors_direct(
        self,
        session_id: int,
        op_id: int,
        n_tokens: int,
        seeds_gpu: torch.Tensor,
        c0_gpu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-copy GPU-direct encrypted matmul: (seeds_gpu, c0_gpu) -> (y_c0_gpu, y_c1_gpu)."""
        op = self.ops[op_id]
        p = self.p
        n_out = (op.out_features + p.N - 1) // p.N
        n_in = (op.in_features + p.N - 1) // p.N
        gk_b, gk_a = self.session_gks[session_id]
        with torch.cuda.device(self.device):
            s_d = seeds_gpu if seeds_gpu.device == self.device else seeds_gpu.to(self.device, non_blocking=True)
            c0_d = c0_gpu if c0_gpu.device == self.device else c0_gpu.to(self.device, non_blocking=True)
            if self.num_q == 2 and op_id in self.op_ntt_cache:
                hm = self.op_half_mode[op_id]
                cache = self.op_ntt_cache[op_id]
                ws_p60 = cache[0]
                wc_p60 = None if hm != 0 else cache[1]
                kids = self.baby_only_kids if hm != 0 else self.all_baby_kids
                return self.ext.bsgs_forward_packed60(
                    c0_d, None, s_d, ws_p60, wc_p60, hm, n_tokens, n_out, n_in,
                    kids, self.giant_kids, self.perms_gpu, gk_b, gk_a,
                    self.psi_br_qp, self.psi_br_shoup_qp,
                    self.psi_inv_br_qp, self.psi_inv_br_shoup_qp,
                    self.n_inv_qp, self.n_inv_shoup_qp,
                    self.t_inv_mod_p, self.t_inv_mod_p_shoup,
                    self.p_inv_mod_q, self.p_inv_mod_q_shoup,
                )
            c1_d = self.ext.expand_seeds_chacha20_q(s_d)
            return self._matmul_tensors(gk_b, gk_a, op_id, n_tokens, n_out, n_in, c0_d, c1_d)

    def _pack_modswitch_1limb_gpu(self, y_c0: torch.Tensor, y_c1: torch.Tensor) -> bytes:
        import struct

        B_out = int(y_c0.shape[0])
        packed_g = self.ext.modswitch_pack_1limb(
            y_c0, y_c1,
            self.psi_br_qp, self.psi_br_shoup_qp,
            self.psi_inv_br_qp, self.psi_inv_br_shoup_qp,
            self.n_inv_qp, self.n_inv_shoup_qp,
            self.t_inv_q1, self.t_inv_q1_shoup,
            self.q1_inv_q0, self.q1_inv_q0_shoup,
        )
        p_ms = self._pin_ms1.get(B_out)
        if p_ms is None:
            p_ms = torch.empty((2 * B_out, 15360), dtype=torch.uint8, pin_memory=True)
            self._pin_ms1[B_out] = p_ms
        p_ms.copy_(packed_g, non_blocking=False)
        return struct.pack("<I", B_out | 0x80000000) + p_ms.numpy().tobytes()

    @torch.no_grad()
    def matmul_batch_seeded(
        self,
        session_id: int,
        op_id: int,
        n_tokens: int,
        seeds_np: np.ndarray,
        c0_in_np: np.ndarray,
        modswitch_1limb: bool = False,
    ):
        with torch.cuda.device(self.device):
            B_in = c0_in_np.shape[0]
            pin_c0 = self._get_pin(self._pin_in, B_in)
            np.copyto(pin_c0.numpy().view(np.uint32), c0_in_np)
            seeds_gpu = torch.from_numpy(np.array(seeds_np, dtype=np.uint8, copy=True)).to(self.device, non_blocking=True)
            c0_gpu = pin_c0.to(self.device, non_blocking=True)

            y_c0, y_c1 = self.matmul_tensors_direct(session_id, op_id, n_tokens, seeds_gpu, c0_gpu)
            if modswitch_1limb and self.num_q == 2:
                return self._pack_modswitch_1limb_gpu(y_c0, y_c1)
            B_out = y_c0.shape[0]
            pout0 = self._get_pin(self._pin_out0, B_out)
            pout1 = self._get_pin(self._pin_out1, B_out)
            pout0.copy_(y_c0, non_blocking=True)
            pout1.copy_(y_c1, non_blocking=False)
            return (
                pout0.numpy().view(np.uint32),
                pout1.numpy().view(np.uint32),
            )

    @torch.no_grad()
    def matmul_batch_arrays(
        self,
        session_id: int,
        op_id: int,
        n_tokens: int,
        c0_in_np: np.ndarray,
        c1_in_np: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        op = self.ops[op_id]
        p = self.p
        n_out = (op.out_features + p.N - 1) // p.N
        n_in = (op.in_features + p.N - 1) // p.N
        gk_b, gk_a = self.session_gks[session_id]
        with torch.cuda.device(self.device):
            c0_gpu = torch.from_numpy(np.ascontiguousarray(c0_in_np).view(np.int32)).to(self.device)
            c1_gpu = torch.from_numpy(np.ascontiguousarray(c1_in_np).view(np.int32)).to(self.device)
            y_c0, y_c1 = self._matmul_tensors(gk_b, gk_a, op_id, n_tokens, n_out, n_in, c0_gpu, c1_gpu)
            return y_c0.cpu().numpy().view(np.uint32), y_c1.cpu().numpy().view(np.uint32)

    @torch.no_grad()
    def matmul_batch(
        self,
        session_id: int,
        op_id: int,
        n_tokens: int,
        cts_in: List[Ciphertext],
    ) -> List[Ciphertext]:
        c0_np = np.stack([ct.c0.astype(np.uint32) for ct in cts_in], axis=0)
        c1_np = np.stack([ct.c1.astype(np.uint32) for ct in cts_in], axis=0)
        y_c0, y_c1 = self.matmul_batch_arrays(session_id, op_id, n_tokens, c0_np, c1_np)
        return [
            Ciphertext(c0=y_c0[i].astype(np.uint64), c1=y_c1[i].astype(np.uint64))
            for i in range(y_c0.shape[0])
        ]

    @torch.no_grad()
    def moe_matmul_direct(
        self,
        session_id: int,
        moe_id: int,
        is_down: bool,
        n_tokens: int,
        expert_pool: Optional[List[int]],
        seeds_gpu: torch.Tensor,
        c0_gpu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute encrypted MoE gate_up or down across `expert_pool` (None = all E oblivious!)."""
        gk_b, gk_a = self.session_gks[session_id]
        p = self.p
        w_gu, w_dn = self.moe_raw[moe_id]
        E, M_e, H = w_gu.shape
        d_e = w_dn.shape[2]

        with torch.cuda.device(self.device):
            s_d = seeds_gpu if seeds_gpu.device == self.device else seeds_gpu.to(self.device, non_blocking=True)
            c0_d = c0_gpu if c0_gpu.device == self.device else c0_gpu.to(self.device, non_blocking=True)

            is_full_oblivious = (expert_pool is None) or (len(expert_pool) == E and expert_pool == list(range(E)))
            if not is_down:
                P = E if is_full_oblivious else len(expert_pool)
                M_tot = P * M_e
                hm = get_half_mode(M_tot, H, p.half_N) if self.use_half_ring else 0
                n_out = (M_tot + p.N - 1) // p.N
                n_in = (H + p.N - 1) // p.N
                if is_full_oblivious and moe_id in self.moe_ntt_cache_gu:
                    if self.num_q == 2:
                        cache = self.moe_ntt_cache_gu[moe_id]
                        kids = self.baby_only_kids if hm != 0 else self.all_baby_kids
                        return self.ext.bsgs_forward_packed60(
                            c0_d, None, s_d, cache[0], None if hm != 0 else cache[1],
                            hm, n_tokens, n_out, n_in,
                            kids, self.giant_kids, self.perms_gpu, gk_b, gk_a,
                            self.psi_br_qp, self.psi_br_shoup_qp,
                            self.psi_inv_br_qp, self.psi_inv_br_shoup_qp,
                            self.n_inv_qp, self.n_inv_shoup_qp,
                            self.t_inv_mod_p, self.t_inv_mod_p_shoup,
                            self.p_inv_mod_q, self.p_inv_mod_q_shoup,
                        )
                    c1_d = self.ext.expand_seeds_chacha20_q(s_d)
                    return self._run_bsgs_core(
                        gk_b, gk_a, n_tokens, n_out, n_in, c0_d, c1_d, hm,
                        packed_cache=self.moe_ntt_cache_gu[moe_id],
                    )
                c1_d = self.ext.expand_seeds_chacha20_q(s_d)
                if is_full_oblivious:
                    W_2d = (w_gu if w_gu.device == self.device else w_gu.to(self.device)).view(M_tot, H)
                else:
                    idx_t = torch.tensor(expert_pool, dtype=torch.long, device=w_gu.device)
                    sel = w_gu.index_select(0, idx_t)
                    W_2d = (sel if sel.device == self.device else sel.to(self.device)).reshape(M_tot, H)
                return self._run_bsgs_from_raw_w(gk_b, gk_a, W_2d, n_tokens, n_out, n_in, c0_d, c1_d, hm)
            else:
                P = E if is_full_oblivious else len(expert_pool)
                K_tot = P * d_e
                hm = get_half_mode(H, K_tot, p.half_N) if self.use_half_ring else 0
                n_out = (H + p.N - 1) // p.N
                n_in = (K_tot + p.N - 1) // p.N
                if is_full_oblivious and moe_id in self.moe_ntt_cache_down:
                    if self.num_q == 2:
                        cache = self.moe_ntt_cache_down[moe_id]
                        kids = self.baby_only_kids if hm != 0 else self.all_baby_kids
                        return self.ext.bsgs_forward_packed60(
                            c0_d, None, s_d, cache[0], None if hm != 0 else cache[1],
                            hm, n_tokens, n_out, n_in,
                            kids, self.giant_kids, self.perms_gpu, gk_b, gk_a,
                            self.psi_br_qp, self.psi_br_shoup_qp,
                            self.psi_inv_br_qp, self.psi_inv_br_shoup_qp,
                            self.n_inv_qp, self.n_inv_shoup_qp,
                            self.t_inv_mod_p, self.t_inv_mod_p_shoup,
                            self.p_inv_mod_q, self.p_inv_mod_q_shoup,
                        )
                    c1_d = self.ext.expand_seeds_chacha20_q(s_d)
                    return self._run_bsgs_core(
                        gk_b, gk_a, n_tokens, n_out, n_in, c0_d, c1_d, hm,
                        packed_cache=self.moe_ntt_cache_down[moe_id],
                    )
                c1_d = self.ext.expand_seeds_chacha20_q(s_d)
                if is_full_oblivious:
                    W_2d = (w_dn if w_dn.device == self.device else w_dn.to(self.device)).permute(1, 0, 2).contiguous().view(H, K_tot)
                else:
                    idx_t = torch.tensor(expert_pool, dtype=torch.long, device=w_dn.device)
                    sel = w_dn.index_select(0, idx_t)
                    W_2d = (sel if sel.device == self.device else sel.to(self.device)).permute(1, 0, 2).contiguous().view(H, K_tot)
                return self._run_bsgs_from_raw_w(gk_b, gk_a, W_2d, n_tokens, n_out, n_in, c0_d, c1_d, hm)

    @torch.no_grad()
    def moe_matmul_seeded(
        self,
        session_id: int,
        moe_id: int,
        is_down: bool,
        n_tokens: int,
        expert_pool: Optional[List[int]],
        seeds_np: np.ndarray,
        c0_in_np: np.ndarray,
        modswitch_1limb: bool = False,
    ):
        with torch.cuda.device(self.device):
            B_in = c0_in_np.shape[0]
            pin_c0 = self._get_pin(self._pin_in, B_in)
            np.copyto(pin_c0.numpy().view(np.uint32), c0_in_np)
            seeds_gpu = torch.from_numpy(np.array(seeds_np, dtype=np.uint8, copy=True)).to(self.device, non_blocking=True)
            c0_gpu = pin_c0.to(self.device, non_blocking=True)
            y_c0, y_c1 = self.moe_matmul_direct(session_id, moe_id, is_down, n_tokens, expert_pool, seeds_gpu, c0_gpu)
            if modswitch_1limb and self.num_q == 2:
                return self._pack_modswitch_1limb_gpu(y_c0, y_c1)
            B_out = y_c0.shape[0]
            pout0 = self._get_pin(self._pin_out0, B_out)
            pout1 = self._get_pin(self._pin_out1, B_out)
            pout0.copy_(y_c0, non_blocking=True)
            pout1.copy_(y_c1, non_blocking=False)
            return pout0.numpy().view(np.uint32), pout1.numpy().view(np.uint32)

    def _run_bsgs_from_raw_w(
        self,
        gk_b: torch.Tensor,
        gk_a: torch.Tensor,
        W_2d: torch.Tensor,
        B_tok: int,
        n_out: int,
        n_in: int,
        c0_in: torch.Tensor,
        c1_in: torch.Tensor,
        hm: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if hm != 0:
            same_i8 = self.ext.extract_bsgs_diags_half(W_2d, n_out, n_in, hm)
            return self._run_bsgs_core(gk_b, gk_a, B_tok, n_out, n_in, c0_in, c1_in, hm, raw_diags=(same_i8,))
        else:
            same_i8, cross_i8 = self.ext.extract_bsgs_diags(W_2d, n_out, n_in)
            return self._run_bsgs_core(gk_b, gk_a, B_tok, n_out, n_in, c0_in, c1_in, hm, raw_diags=(same_i8, cross_i8))

    def _matmul_tensors(
        self,
        gk_b: torch.Tensor,
        gk_a: torch.Tensor,
        op_id: int,
        B_tok: int,
        n_out: int,
        n_in: int,
        c0_in: torch.Tensor,
        c1_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hm = self.op_half_mode[op_id]
        if op_id in self.op_ntt_cache:
            return self._run_bsgs_core(
                gk_b, gk_a, B_tok, n_out, n_in, c0_in, c1_in, hm,
                packed_cache=self.op_ntt_cache[op_id],
            )
        if op_id in self.op_raw_int8:
            return self._run_bsgs_from_raw_w(
                gk_b, gk_a, self.op_raw_int8[op_id], B_tok, n_out, n_in, c0_in, c1_in, hm
            )
        return self._run_bsgs_core(
            gk_b, gk_a, B_tok, n_out, n_in, c0_in, c1_in, hm,
            raw_diags=self.op_diags_int8[op_id],
        )

    def _run_bsgs_core(
        self,
        gk_b: torch.Tensor,
        gk_a: torch.Tensor,
        B_tok: int,
        n_out: int,
        n_in: int,
        c0_in: torch.Tensor,
        c1_in: torch.Tensor,
        hm: int,
        packed_cache: Optional[tuple] = None,
        raw_diags: Optional[tuple] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        p = self.p
        if packed_cache is not None and self.num_q == 2:
            kids = self.baby_only_kids if hm != 0 else self.all_baby_kids
            return self.ext.bsgs_forward_packed60(
                c0_in, c1_in, None, packed_cache[0], None if hm != 0 else packed_cache[1],
                hm, B_tok, n_out, n_in,
                kids, self.giant_kids, self.perms_gpu, gk_b, gk_a,
                self.psi_br_qp, self.psi_br_shoup_qp,
                self.psi_inv_br_qp, self.psi_inv_br_shoup_qp,
                self.n_inv_qp, self.n_inv_shoup_qp,
                self.t_inv_mod_p, self.t_inv_mod_p_shoup,
                self.p_inv_mod_q, self.p_inv_mod_q_shoup,
            )

        g_m1 = p.baby_steps - 1

        # 1. SINGLE HOIST -> 63 baby rots (Half-Ring!) OR 127 baby+swap rots (Full-Ring)
        d_ntt = self.ext.hoist_decompose(
            c1_in, self.psi_br_qp, self.psi_br_shoup_qp,
            self.psi_inv_br_qp, self.psi_inv_br_shoup_qp,
            self.n_inv_qp, self.n_inv_shoup_qp,
        )
        kids = self.baby_only_kids if hm != 0 else self.all_baby_kids
        all_rot0, all_rot1 = self.ext.keyswitch_rotate_fused(
            c0_in, d_ntt, kids, self.perms_gpu, gk_b, gk_a,
            self.psi_br_qp, self.psi_br_shoup_qp,
            self.psi_inv_br_qp, self.psi_inv_br_shoup_qp,
            self.n_inv_qp, self.n_inv_shoup_qp,
            self.t_inv_mod_p, self.t_inv_mod_p_shoup,
            self.p_inv_mod_q, self.p_inv_mod_q_shoup,
        )
        baby_c0 = torch.cat([c0_in.unsqueeze(1), all_rot0[:, :g_m1]], dim=1).view(
            B_tok, n_in, p.baby_steps, p.num_q, p.N
        )
        baby_c1 = torch.cat([c1_in.unsqueeze(1), all_rot1[:, :g_m1]], dim=1).view(
            B_tok, n_in, p.baby_steps, p.num_q, p.N
        )
        if hm == 0:
            swap_c0 = all_rot0[:, g_m1:].contiguous().view(B_tok, n_in, p.baby_steps, p.num_q, p.N)
            swap_c1 = all_rot1[:, g_m1:].contiguous().view(B_tok, n_in, p.baby_steps, p.num_q, p.N)
        else:
            swap_c0 = swap_c1 = None

        def _finish_giant(gc0: torch.Tensor, gc1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            if self.num_q == 2:
                return self.ext.finish_giant_strided(
                    gc0, gc1, self.giant_kids, self.perms_gpu, gk_b, gk_a,
                    self.psi_br_qp, self.psi_br_shoup_qp,
                    self.psi_inv_br_qp, self.psi_inv_br_shoup_qp,
                    self.n_inv_qp, self.n_inv_shoup_qp,
                    self.t_inv_mod_p, self.t_inv_mod_p_shoup,
                    self.p_inv_mod_q, self.p_inv_mod_q_shoup,
                )
            co = gc0.shape[1]
            B_o = B_tok * co
            g0_flat = gc0.reshape(B_o, p.giant_steps, p.num_q, p.N)
            g1_flat = gc1.reshape(B_o, p.giant_steps, p.num_q, p.N)
            out0 = torch.empty((B_o, p.num_q, p.N), dtype=torch.int32, device=self.device)
            out1 = torch.empty((B_o, p.num_q, p.N), dtype=torch.int32, device=self.device)
            chunk_bo = 32
            for bo0 in range(0, B_o, chunk_bo):
                bo1 = min(bo0 + chunk_bo, B_o)
                cb = bo1 - bo0
                j0_c0 = g0_flat[bo0:bo1, 0].contiguous()
                j0_c1 = g1_flat[bo0:bo1, 0].contiguous()
                rest_c0 = g0_flat[bo0:bo1, 1:].contiguous()
                rest_c1 = g1_flat[bo0:bo1, 1:].contiguous()
                d_rest = self.ext.hoist_decompose(
                    rest_c1.view(cb * (p.giant_steps - 1), p.num_q, p.N),
                    self.psi_br_qp, self.psi_br_shoup_qp,
                    self.psi_inv_br_qp, self.psi_inv_br_shoup_qp,
                    self.n_inv_qp, self.n_inv_shoup_qp,
                ).view(cb, p.giant_steps - 1, p.num_q, p.num_qp, p.N)
                yc0_part, yc1_part = self.ext.giant_rotate_sum_split(
                    j0_c0, j0_c1, rest_c0, d_rest, self.giant_kids, self.perms_gpu, gk_b, gk_a,
                    self.psi_br_qp, self.psi_br_shoup_qp,
                    self.psi_inv_br_qp, self.psi_inv_br_shoup_qp,
                    self.n_inv_qp, self.n_inv_shoup_qp,
                    self.t_inv_mod_p, self.t_inv_mod_p_shoup,
                    self.p_inv_mod_q, self.p_inv_mod_q_shoup,
                )
                out0[bo0:bo1] = yc0_part
                out1[bo0:bo1] = yc1_part
            return out0.view(B_tok, co, p.num_q, p.N), out1.view(B_tok, co, p.num_q, p.N)

        # 2 & 3. BSGS Pointwise MAC + Streaming Chunked Giant-Step Rotation (bounded VRAM at large n_out*B!)
        if packed_cache is not None:
            if hm != 0:
                if self.num_q == 2:
                    (ws_p60,) = packed_cache
                    giant_c0, giant_c1 = self.ext.bsgs_mac_same_packed60(
                        ws_p60, baby_c0, baby_c1, n_out, n_in
                    )
                else:
                    ws_lo, ws_hi = packed_cache
                    giant_c0, giant_c1 = self.ext.bsgs_mac_same_packed80(
                        ws_lo, ws_hi, baby_c0, baby_c1, n_out, n_in
                    )
            else:
                if self.num_q == 2:
                    ws_p60, wc_p60 = packed_cache
                    giant_c0, giant_c1 = self.ext.bsgs_mac_packed60(
                        ws_p60, wc_p60, baby_c0, baby_c1, swap_c0, swap_c1, n_out, n_in
                    )
                else:
                    ws_lo, ws_hi, wc_lo, wc_hi = packed_cache
                    giant_c0, giant_c1 = self.ext.bsgs_mac_packed80(
                        ws_lo, ws_hi, wc_lo, wc_hi, baby_c0, baby_c1, swap_c0, swap_c1, n_out, n_in
                    )
            y0_4d, y1_4d = _finish_giant(giant_c0, giant_c1)
            return y0_4d.reshape(B_tok * n_out, p.num_q, p.N), y1_4d.reshape(B_tok * n_out, p.num_q, p.N)

        assert raw_diags is not None
        chunk_out = 8 if hm != 0 else 4
        y0_4d = torch.empty((B_tok, n_out, p.num_q, p.N), dtype=torch.int32, device=self.device)
        y1_4d = torch.empty((B_tok, n_out, p.num_q, p.N), dtype=torch.int32, device=self.device)
        for om0 in range(0, n_out, chunk_out):
            om1 = min(om0 + chunk_out, n_out)
            co = om1 - om0
            ws_ntt = self.ext.lift_int8_diags_to_ntt(
                raw_diags[0][om0:om1], self.ntt_to_slot, self.psi_inv_br_t, self.psi_inv_br_t_shoup,
                self.n_inv_t, self.n_inv_t_shoup, self.psi_br_qp, self.psi_br_shoup_qp,
            ).view(co, n_in, p.giant_steps, p.baby_steps, p.num_q, p.N)
            if hm != 0:
                gc0, gc1 = self.ext.bsgs_mac_same_batched(ws_ntt, baby_c0, baby_c1, co, n_in)
            else:
                wc_ntt = self.ext.lift_int8_diags_to_ntt(
                    raw_diags[1][om0:om1], self.ntt_to_slot, self.psi_inv_br_t, self.psi_inv_br_t_shoup,
                    self.n_inv_t, self.n_inv_t_shoup, self.psi_br_qp, self.psi_br_shoup_qp,
                ).view(co, n_in, p.giant_steps, p.baby_steps, p.num_q, p.N)
                gc0, gc1 = self.ext.bsgs_mac_batched(
                    ws_ntt, wc_ntt, baby_c0, baby_c1, swap_c0, swap_c1, co, n_in
                )
            yc0_blk, yc1_blk = _finish_giant(gc0, gc1)
            y0_4d[:, om0:om1] = yc0_blk
            y1_4d[:, om0:om1] = yc1_blk
        return y0_4d.reshape(B_tok * n_out, p.num_q, p.N), y1_4d.reshape(B_tok * n_out, p.num_q, p.N)
