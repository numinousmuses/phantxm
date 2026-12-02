"""Tensor-Parallel Multi-GPU RNS-BGV BSGS Engine (linear scaling across 1x/2x/4x/8x H100)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from phantxm.compiler.splitter import LinearOpSpec
from phantxm.crypto.bgv import BGVContext, GaloisKeySet
from phantxm.crypto.bsgs import get_half_mode
from .engine import CUDABSGSEngine


class MultiGPUBSGSEngine:
    """Distributes dense linear ops & MoE experts across all available GPUs with zero-sync BSGS.

    Sharding strategy:
      - Dense ops with n_out >= 2 (qkv_fused, gate_up_fused, lm_head): row-sharded by output CT blocks!
      - Dense ops with n_out == 1, n_in >= 2 (down_proj): col-sharded by input CT blocks + mod-q sum!
      - Dense ops with n_out == 1, n_in == 1 (o_proj): round-robin across GPUs!
      - MoE ops (oblivious / decoy / routed): experts sharded across GPUs when aligned to N=4096!
    """

    def __init__(
        self,
        ops: Dict[int, LinearOpSpec],
        weights_int8: Dict[int, np.ndarray],
        ctx: BGVContext,
        pre_ntt_budget_gb: float | None = None,
        num_gpus: Optional[int] = None,
        use_half_ring: bool = True,
        cache_lm_head: Optional[bool] = None,
        moe_weights: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> None:
        avail = torch.cuda.device_count()
        assert avail >= 1, "At least 1 CUDA GPU required"
        self.num_gpus = min(avail, num_gpus) if num_gpus is not None else avail
        self.ctx = ctx
        self.p = ctx.params
        self.ops = ops
        self.use_half_ring = use_half_ring
        self.primary_device = torch.device("cuda:0")
        if cache_lm_head is None:
            cache_lm_head = self.num_gpus >= 2

        N = self.p.N
        # Partition every dense op across GPUs with balanced VRAM & compute placement
        self.op_plan: Dict[int, dict] = {}
        shard_ops: List[Dict[int, LinearOpSpec]] = [{} for _ in range(self.num_gpus)]
        shard_weights: List[Dict[int, np.ndarray]] = [{} for _ in range(self.num_gpus)]
        gpu_blocks = [0] * self.num_gpus

        def _pick_gpus(count: int) -> List[int]:
            return sorted(range(self.num_gpus), key=lambda r: (gpu_blocks[r], r))[:count]

        for oid, op in ops.items():
            w = weights_int8[oid]
            M, K = op.out_features, op.in_features
            n_out = (M + N - 1) // N
            n_in = (K + N - 1) // N
            is_lm = (op.name == "lm_head")

            if self.num_gpus == 1 or (n_out == 1 and n_in == 1):
                # Keep single-block ops (e.g. o_proj) on GPU 0 to avoid unnecessary NVLink round-trips!
                r = 0
                shard_ops[r][oid] = op
                shard_weights[r][oid] = w
                if not is_lm:
                    gpu_blocks[r] += n_out * n_in
                self.op_plan[oid] = {"mode": "single", "gpu": r, "n_out": n_out, "n_in": n_in}
            elif n_out >= self.num_gpus or n_out >= n_in:
                # Row-shard along exact N-row CT boundaries!
                active_g = min(self.num_gpus, n_out)
                chosen = sorted(_pick_gpus(active_g))
                blocks = np.array_split(np.arange(n_out), active_g)
                shards = []
                for r, blk in zip(chosen, blocks):
                    om0, om1 = int(blk[0]), int(blk[-1]) + 1
                    r0, r1 = om0 * N, min(M, om1 * N)
                    sub_op = LinearOpSpec(
                        op_id=oid, name=op.name, source_weights=op.source_weights,
                        sub_names=op.sub_names, split_sizes=[r1 - r0],
                        out_features=r1 - r0, in_features=K, layer_idx=op.layer_idx,
                    )
                    shard_ops[r][oid] = sub_op
                    shard_weights[r][oid] = np.ascontiguousarray(w[r0:r1])
                    if not is_lm:
                        gpu_blocks[r] += (om1 - om0) * n_in
                    shards.append((r, om0, om1))
                self.op_plan[oid] = {"mode": "row", "shards": shards, "n_out": n_out, "n_in": n_in}
            else:
                # n_in > n_out and n_out < num_gpus (e.g. down_proj): Col-shard across all GPUs!
                active_g = min(self.num_gpus, n_in)
                chosen = sorted(_pick_gpus(active_g))
                blocks = np.array_split(np.arange(n_in), active_g)
                shards = []
                for r, blk in zip(chosen, blocks):
                    ik0, ik1 = int(blk[0]), int(blk[-1]) + 1
                    c0, c1 = ik0 * N, min(K, ik1 * N)
                    sub_op = LinearOpSpec(
                        op_id=oid, name=op.name, source_weights=op.source_weights,
                        sub_names=op.sub_names, split_sizes=[M],
                        out_features=M, in_features=c1 - c0, layer_idx=op.layer_idx,
                    )
                    shard_ops[r][oid] = sub_op
                    shard_weights[r][oid] = np.ascontiguousarray(w[:, c0:c1])
                    if not is_lm:
                        gpu_blocks[r] += n_out * (ik1 - ik0)
                    shards.append((r, ik0, ik1))
                self.op_plan[oid] = {"mode": "col", "shards": shards, "n_out": n_out, "n_in": n_in}

        # Partition MoE experts across GPUs (aligned to N=4096 for zero-pad parallel oblivious!)
        self.moe_plan: Dict[int, dict] = {}
        shard_moe: List[Dict[int, Tuple[np.ndarray, np.ndarray]]] = [{} for _ in range(self.num_gpus)]
        if moe_weights:
            for mid, (w_gu, w_dn) in moe_weights.items():
                E, M_e, H = w_gu.shape
                d_e = w_dn.shape[2]
                # Choose largest divisor g <= num_gpus such that (E/g)*M_e and (E/g)*d_e are multiples of N
                best_g = 1
                for g in range(self.num_gpus, 0, -1):
                    if E % g == 0:
                        e_sub = E // g
                        if (e_sub * M_e) % N == 0 and (e_sub * d_e) % N == 0:
                            best_g = g
                            break
                if best_g == 1:
                    r = mid % self.num_gpus
                    shard_moe[r][mid] = (w_gu, w_dn)
                    self.moe_plan[mid] = {
                        "mode": "single", "gpu": r, "E": E, "M_e": M_e, "H": H, "d_e": d_e,
                    }
                else:
                    e_sub = E // best_g
                    shards = []
                    for r in range(best_g):
                        e0, e1 = r * e_sub, (r + 1) * e_sub
                        shard_moe[r][mid] = (
                            np.ascontiguousarray(w_gu[e0:e1]),
                            np.ascontiguousarray(w_dn[e0:e1]),
                        )
                        shards.append((r, e0, e1))
                    self.moe_plan[mid] = {
                        "mode": "expert_shard", "shards": shards, "E": E, "M_e": M_e, "H": H, "d_e": d_e,
                    }

        # Compute exact global half_mode per op BEFORE sharding so every shard matches the client!
        global_hm: Dict[int, int] = {
            oid: (get_half_mode(op.out_features, op.in_features, self.p.half_N) if use_half_ring else 0)
            for oid, op in ops.items()
        }

        # Instantiate per-GPU engines in parallel (init only!)
        self._pool = ThreadPoolExecutor(max_workers=self.num_gpus)

        def _init_gpu(r: int) -> CUDABSGSEngine:
            return CUDABSGSEngine(
                ops=shard_ops[r],
                weights_int8=shard_weights[r],
                ctx=ctx,
                pre_ntt_budget_gb=pre_ntt_budget_gb,
                device=torch.device(f"cuda:{r}"),
                use_half_ring=use_half_ring,
                cache_lm_head=cache_lm_head,
                moe_weights=shard_moe[r] if shard_moe[r] else None,
                forced_half_mode=global_hm,
            )

        futs = [self._pool.submit(_init_gpu, r) for r in range(self.num_gpus)]
        self.engines: List[CUDABSGSEngine] = [f.result() for f in futs]

        # Use each GPU's own default_stream(r) so custom CUDA <<<grid, block>>> launches (stream 0 on device r)
        # execute 100% asynchronously across GPUs AND synchronize race-free with CUDA Events!
        self._streams = [torch.cuda.default_stream(r) for r in range(self.num_gpus)]
        self._ev_in = torch.cuda.Event()
        self._ev_out = [torch.cuda.Event() for _ in range(self.num_gpus)]
        self._pool.shutdown(wait=False)

        # Precompute q_primes tensor on GPU 0 for exact col-shard modular reduction
        self._q_vec_gpu0 = torch.tensor(
            list(self.p.q_primes), dtype=torch.int64, device=self.primary_device
        ).view(1, self.p.num_q, 1)

        self.pre_ntt_ops_count = sum(e.pre_ntt_ops_count for e in self.engines)
        self.on_the_fly_ops_count = sum(e.on_the_fly_ops_count for e in self.engines)
        self.pre_ntt_gb = sum(e.pre_ntt_gb for e in self.engines)
        self.op_half_mode = dict(global_hm)

    def register_session(self, session_id: int, gks: GaloisKeySet) -> None:
        gks.expand_all(self.p)
        for eng in self.engines:
            eng.register_session(session_id, gks)

    @torch.no_grad()
    def matmul_tensors_direct(
        self,
        session_id: int,
        op_id: int,
        n_tokens: int,
        seeds_gpu: torch.Tensor,
        c0_gpu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        plan = self.op_plan[op_id]
        mode = plan["mode"]
        s0 = torch.cuda.current_stream(0)

        if mode == "single":
            r = plan["gpu"]
            if r == 0:
                return self.engines[0].matmul_tensors_direct(session_id, op_id, n_tokens, seeds_gpu, c0_gpu)
            self._ev_in.record(s0)
            sr = self._streams[r]
            sr.wait_event(self._ev_in)
            with torch.cuda.device(r), torch.cuda.stream(sr):
                y0, y1 = self.engines[r].matmul_tensors_direct(session_id, op_id, n_tokens, seeds_gpu, c0_gpu)
                self._ev_out[r].record(sr)
            s0.wait_event(self._ev_out[r])
            return y0.to(self.primary_device, non_blocking=True), y1.to(self.primary_device, non_blocking=True)

        if mode == "row":
            shards = plan["shards"]
            self._ev_in.record(s0)
            raw_res = []
            # Launch remote GPUs FIRST asynchronously so they overlap with GPU 0!
            for (r, om0, om1) in shards:
                if r == 0:
                    continue
                sr = self._streams[r]
                sr.wait_event(self._ev_in)
                with torch.cuda.device(r), torch.cuda.stream(sr):
                    y0, y1 = self.engines[r].matmul_tensors_direct(session_id, op_id, n_tokens, seeds_gpu, c0_gpu)
                    self._ev_out[r].record(sr)
                raw_res.append((r, om0, om1, y0, y1))
            # Launch GPU 0 on current stream concurrently!
            res_map = {}
            for (r, om0, om1) in shards:
                if r == 0:
                    y0, y1 = self.engines[0].matmul_tensors_direct(session_id, op_id, n_tokens, seeds_gpu, c0_gpu)
                    res_map[0] = (om0, om1, y0, y1)
            for (r, om0, om1, y0, y1) in raw_res:
                s0.wait_event(self._ev_out[r])
                res_map[r] = (
                    om0,
                    om1,
                    y0.to(self.primary_device, non_blocking=True),
                    y1.to(self.primary_device, non_blocking=True),
                )
            parts0 = []
            parts1 = []
            for (r, om0, om1) in shards:
                _, _, y0, y1 = res_map[r]
                n_out_r = om1 - om0
                parts0.append(y0.view(n_tokens, n_out_r, self.p.num_q, self.p.N))
                parts1.append(y1.view(n_tokens, n_out_r, self.p.num_q, self.p.N))
            out0 = torch.cat(parts0, dim=1).reshape(n_tokens * plan["n_out"], self.p.num_q, self.p.N)
            out1 = torch.cat(parts1, dim=1).reshape(n_tokens * plan["n_out"], self.p.num_q, self.p.N)
            return out0, out1

        # mode == "col": slice input CTs along n_in, run in parallel, sum mod q_l!
        n_in = plan["n_in"]
        shards = plan["shards"]
        s_3d = seeds_gpu.view(n_tokens, n_in, 32)
        c0_4d = c0_gpu.view(n_tokens, n_in, self.p.num_q, self.p.N)
        self._ev_in.record(s0)
        raw_res = []
        for (r, ik0, ik1) in shards:
            if r == 0:
                continue
            sr_in = s_3d[:, ik0:ik1].reshape(-1, 32).contiguous()
            cr_in = c0_4d[:, ik0:ik1].reshape(-1, self.p.num_q, self.p.N).contiguous()
            self._ev_in.record(s0)
            sr = self._streams[r]
            sr.wait_event(self._ev_in)
            with torch.cuda.device(r), torch.cuda.stream(sr):
                y0, y1 = self.engines[r].matmul_tensors_direct(session_id, op_id, n_tokens, sr_in, cr_in)
                self._ev_out[r].record(sr)
            raw_res.append((r, y0, y1))

        acc0 = None
        acc1 = None
        for (r, ik0, ik1) in shards:
            if r == 0:
                sr_in = s_3d[:, ik0:ik1].reshape(-1, 32).contiguous()
                cr_in = c0_4d[:, ik0:ik1].reshape(-1, self.p.num_q, self.p.N).contiguous()
                y0, y1 = self.engines[0].matmul_tensors_direct(session_id, op_id, n_tokens, sr_in, cr_in)
                acc0 = y0.to(torch.int64) & 0xFFFFFFFF
                acc1 = y1.to(torch.int64) & 0xFFFFFFFF
        for (r, y0, y1) in raw_res:
            s0.wait_event(self._ev_out[r])
            u0 = y0.to(self.primary_device, non_blocking=True).to(torch.int64) & 0xFFFFFFFF
            u1 = y1.to(self.primary_device, non_blocking=True).to(torch.int64) & 0xFFFFFFFF
            acc0 = u0 if acc0 is None else (acc0 + u0)
            acc1 = u1 if acc1 is None else (acc1 + u1)
        out0 = (acc0 % self._q_vec_gpu0).to(torch.int32)
        out1 = (acc1 % self._q_vec_gpu0).to(torch.int32)
        return out0, out1

    @torch.no_grad()
    def matmul_batch_seeded(
        self,
        session_id: int,
        op_id: int,
        n_tokens: int,
        seeds_np: np.ndarray,
        c0_in_np: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.num_gpus == 1:
            return self.engines[0].matmul_batch_seeded(session_id, op_id, n_tokens, seeds_np, c0_in_np)
        seeds_gpu = torch.from_numpy(np.array(seeds_np, dtype=np.uint8, copy=True)).to(self.primary_device)
        c0_gpu = torch.from_numpy(np.ascontiguousarray(c0_in_np).view(np.int32)).to(self.primary_device)
        y0, y1 = self.matmul_tensors_direct(session_id, op_id, n_tokens, seeds_gpu, c0_gpu)
        return y0.cpu().numpy().view(np.uint32), y1.cpu().numpy().view(np.uint32)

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
        plan = self.moe_plan[moe_id]
        if plan["mode"] == "single":
            r = plan["gpu"]
            y0, y1 = self.engines[r].moe_matmul_direct(
                session_id, moe_id, is_down, n_tokens, expert_pool, seeds_gpu, c0_gpu
            )
            return (y0.to(self.primary_device), y1.to(self.primary_device)) if r != 0 else (y0, y1)

        # expert_shard mode (lock-free async CUDA Streams + Events over NVLink!)
        shards = plan["shards"]
        E, M_e, d_e = plan["E"], plan["M_e"], plan["d_e"]
        N = self.p.N
        is_full = (expert_pool is None) or (len(expert_pool) == E and expert_pool == list(range(E)))
        s0 = torch.cuda.current_stream(0)

        if is_full:
            if not is_down:
                self._ev_in.record(s0)
                raw_res = []
                for (r, e0, e1) in shards:
                    if r == 0:
                        continue
                    sr = self._streams[r]
                    sr.wait_event(self._ev_in)
                    with torch.cuda.device(r), torch.cuda.stream(sr):
                        y0, y1 = self.engines[r].moe_matmul_direct(
                            session_id, moe_id, False, n_tokens, None, seeds_gpu, c0_gpu
                        )
                        self._ev_out[r].record(sr)
                    raw_res.append((r, e0, e1, y0, y1))
                res_map = {}
                for (r, e0, e1) in shards:
                    if r == 0:
                        y0, y1 = self.engines[0].moe_matmul_direct(
                            session_id, moe_id, False, n_tokens, None, seeds_gpu, c0_gpu
                        )
                        res_map[0] = (e0, e1, y0, y1)
                for (r, e0, e1, y0, y1) in raw_res:
                    s0.wait_event(self._ev_out[r])
                    res_map[r] = (
                        e0, e1,
                        y0.to(self.primary_device, non_blocking=True),
                        y1.to(self.primary_device, non_blocking=True),
                    )
                parts0, parts1 = [], []
                for (r, e0, e1) in shards:
                    _, _, y0, y1 = res_map[r]
                    n_out_r = ((e1 - e0) * M_e) // N
                    parts0.append(y0.view(n_tokens, n_out_r, self.p.num_q, N))
                    parts1.append(y1.view(n_tokens, n_out_r, self.p.num_q, N))
                n_out_tot = (E * M_e) // N
                return (
                    torch.cat(parts0, dim=1).reshape(n_tokens * n_out_tot, self.p.num_q, N),
                    torch.cat(parts1, dim=1).reshape(n_tokens * n_out_tot, self.p.num_q, N),
                )
            else:
                n_in_tot = (E * d_e) // N
                s_3d = seeds_gpu.view(n_tokens, n_in_tot, 32)
                c0_4d = c0_gpu.view(n_tokens, n_in_tot, self.p.num_q, N)
                raw_res = []
                for (r, e0, e1) in shards:
                    if r == 0:
                        continue
                    ik0, ik1 = (e0 * d_e) // N, (e1 * d_e) // N
                    sr_in = s_3d[:, ik0:ik1].reshape(-1, 32).contiguous()
                    cr_in = c0_4d[:, ik0:ik1].reshape(-1, self.p.num_q, N).contiguous()
                    self._ev_in.record(s0)
                    sr = self._streams[r]
                    sr.wait_event(self._ev_in)
                    with torch.cuda.device(r), torch.cuda.stream(sr):
                        y0, y1 = self.engines[r].moe_matmul_direct(
                            session_id, moe_id, True, n_tokens, None, sr_in, cr_in
                        )
                        self._ev_out[r].record(sr)
                    raw_res.append((r, y0, y1))
                acc0 = acc1 = None
                for (r, e0, e1) in shards:
                    if r == 0:
                        ik0, ik1 = (e0 * d_e) // N, (e1 * d_e) // N
                        sr_in = s_3d[:, ik0:ik1].reshape(-1, 32).contiguous()
                        cr_in = c0_4d[:, ik0:ik1].reshape(-1, self.p.num_q, N).contiguous()
                        y0, y1 = self.engines[0].moe_matmul_direct(
                            session_id, moe_id, True, n_tokens, None, sr_in, cr_in
                        )
                        acc0 = y0.to(torch.int64) & 0xFFFFFFFF
                        acc1 = y1.to(torch.int64) & 0xFFFFFFFF
                for (r, y0, y1) in raw_res:
                    s0.wait_event(self._ev_out[r])
                    u0 = y0.to(self.primary_device, non_blocking=True).to(torch.int64) & 0xFFFFFFFF
                    u1 = y1.to(self.primary_device, non_blocking=True).to(torch.int64) & 0xFFFFFFFF
                    acc0 = u0 if acc0 is None else (acc0 + u0)
                    acc1 = u1 if acc1 is None else (acc1 + u1)
                return (acc0 % self._q_vec_gpu0).to(torch.int32), (acc1 % self._q_vec_gpu0).to(torch.int32)

        # Subset expert_pool (decoy or routed):
        assert expert_pool is not None
        P = len(expert_pool)
        e_sub = E // len(shards)

        # FAST PATH: Block-Aligned Pre-NTT HBM Slicing (ZERO on-the-fly lifting for decoy pools!)
        import math

        block_e = N // math.gcd(N, d_e)
        if (
            self.p.num_q == 2
            and moe_id in self.engines[0].moe_ntt_cache_gu
            and P % block_e == 0
            and e_sub % block_e == 0
            and (block_e * M_e) % N == 0
            and (block_e * d_e) % N == 0
        ):
            n_blks = P // block_e
            blocks_aligned = True
            block_ids: List[int] = []
            for bi in range(n_blks):
                e_first = expert_pool[bi * block_e]
                if e_first % block_e != 0:
                    blocks_aligned = False
                    break
                if expert_pool[bi * block_e : (bi + 1) * block_e] != list(range(e_first, e_first + block_e)):
                    blocks_aligned = False
                    break
                block_ids.append(e_first // block_e)

            if blocks_aligned:
                blks_per_gpu = e_sub // block_e
                ct_gu_per_blk = (block_e * M_e) // N
                ct_dn_per_blk = (block_e * d_e) // N
                gpu_to_items: Dict[int, List[Tuple[int, int]]] = {}  # r -> [(pool_blk_idx, local_blk_idx)]
                for pool_bi, glob_b in enumerate(block_ids):
                    r_own = glob_b // blks_per_gpu
                    loc_b = glob_b % blks_per_gpu
                    gpu_to_items.setdefault(r_own, []).append((pool_bi, loc_b))

                if not is_down:
                    hm = get_half_mode(P * M_e, plan["H"], self.p.half_N) if self.use_half_ring else 0
                    hm_cache = self.engines[0].moe_half_mode_gu[moe_id]
                    if hm == hm_cache:
                        n_in = (plan["H"] + N - 1) // N
                        n_out_full_r = (e_sub * M_e) // N
                        n_out_tot = n_blks * ct_gu_per_blk
                        self._ev_in.record(s0)
                        raw_res = []
                        res_gpu0 = None
                        for r_own, items in gpu_to_items.items():
                            ct_ids = []
                            for _, loc_b in items:
                                ct_ids.extend(range(loc_b * ct_gu_per_blk, (loc_b + 1) * ct_gu_per_blk))
                            n_out_r = len(ct_ids)
                            if r_own == 0:
                                continue
                            sr = self._streams[r_own]
                            sr.wait_event(self._ev_in)
                            with torch.cuda.device(r_own), torch.cuda.stream(sr):
                                eng_r = self.engines[r_own]
                                gk_b_r, gk_a_r = eng_r.session_gks[session_id]
                                cache_r = eng_r.moe_ntt_cache_gu[moe_id]
                                idx_t = torch.tensor(ct_ids, dtype=torch.int32, device=eng_r.device)
                                ws_full = cache_r[0]
                                wc_full = None if hm != 0 else cache_r[1]
                                kids = eng_r.baby_only_kids if hm != 0 else eng_r.all_baby_kids
                                s_r = seeds_gpu.to(eng_r.device, non_blocking=True)
                                c0_r = c0_gpu.to(eng_r.device, non_blocking=True)
                                y0, y1 = eng_r.ext.bsgs_forward_packed60_indexed(
                                    c0_r, None, s_r, ws_full, wc_full, hm, n_tokens, n_out_r, n_in,
                                    idx_t, None, n_in,
                                    kids, eng_r.giant_kids, eng_r.perms_gpu, gk_b_r, gk_a_r,
                                    eng_r.psi_br_qp, eng_r.psi_br_shoup_qp, eng_r.psi_inv_br_qp, eng_r.psi_inv_br_shoup_qp,
                                    eng_r.n_inv_qp, eng_r.n_inv_shoup_qp, eng_r.t_inv_mod_p, eng_r.t_inv_mod_p_shoup,
                                    eng_r.p_inv_mod_q, eng_r.p_inv_mod_q_shoup,
                                )
                                self._ev_out[r_own].record(sr)
                            raw_res.append((r_own, items, y0, y1))
                        if 0 in gpu_to_items:
                            items0 = gpu_to_items[0]
                            ct_ids0 = [c for _, lb in items0 for c in range(lb * ct_gu_per_blk, (lb + 1) * ct_gu_per_blk)]
                            eng0 = self.engines[0]
                            gk_b0, gk_a0 = eng0.session_gks[session_id]
                            cache0 = eng0.moe_ntt_cache_gu[moe_id]
                            idx0 = torch.tensor(ct_ids0, dtype=torch.int32, device=eng0.device)
                            ws0 = cache0[0]
                            wc0 = None if hm != 0 else cache0[1]
                            kids0 = eng0.baby_only_kids if hm != 0 else eng0.all_baby_kids
                            y0_0, y1_0 = eng0.ext.bsgs_forward_packed60_indexed(
                                c0_gpu, None, seeds_gpu, ws0, wc0, hm, n_tokens, len(ct_ids0), n_in,
                                idx0, None, n_in,
                                kids0, eng0.giant_kids, eng0.perms_gpu, gk_b0, gk_a0,
                                eng0.psi_br_qp, eng0.psi_br_shoup_qp, eng0.psi_inv_br_qp, eng0.psi_inv_br_shoup_qp,
                                eng0.n_inv_qp, eng0.n_inv_shoup_qp, eng0.t_inv_mod_p, eng0.t_inv_mod_p_shoup,
                                eng0.p_inv_mod_q, eng0.p_inv_mod_q_shoup,
                            )
                            res_gpu0 = (items0, y0_0, y1_0)
                        out0 = torch.empty((n_tokens, n_out_tot, self.p.num_q, N), dtype=torch.int32, device=self.primary_device)
                        out1 = torch.empty((n_tokens, n_out_tot, self.p.num_q, N), dtype=torch.int32, device=self.primary_device)
                        if res_gpu0 is not None:
                            items0, y0_0, y1_0 = res_gpu0
                            y0_v = y0_0.view(n_tokens, len(items0), ct_gu_per_blk, self.p.num_q, N)
                            y1_v = y1_0.view(n_tokens, len(items0), ct_gu_per_blk, self.p.num_q, N)
                            for k_i, (pbi, _) in enumerate(items0):
                                out0[:, pbi * ct_gu_per_blk : (pbi + 1) * ct_gu_per_blk] = y0_v[:, k_i]
                                out1[:, pbi * ct_gu_per_blk : (pbi + 1) * ct_gu_per_blk] = y1_v[:, k_i]
                        for (r_own, items, y0, y1) in raw_res:
                            s0.wait_event(self._ev_out[r_own])
                            y0_v = y0.to(self.primary_device, non_blocking=True).view(n_tokens, len(items), ct_gu_per_blk, self.p.num_q, N)
                            y1_v = y1.to(self.primary_device, non_blocking=True).view(n_tokens, len(items), ct_gu_per_blk, self.p.num_q, N)
                            for k_i, (pbi, _) in enumerate(items):
                                out0[:, pbi * ct_gu_per_blk : (pbi + 1) * ct_gu_per_blk] = y0_v[:, k_i]
                                out1[:, pbi * ct_gu_per_blk : (pbi + 1) * ct_gu_per_blk] = y1_v[:, k_i]
                        return out0.reshape(n_tokens * n_out_tot, self.p.num_q, N), out1.reshape(n_tokens * n_out_tot, self.p.num_q, N)
                else:
                    hm = get_half_mode(plan["H"], P * d_e, self.p.half_N) if self.use_half_ring else 0
                    hm_cache = self.engines[0].moe_half_mode_down[moe_id]
                    if hm == hm_cache:
                        n_out = (plan["H"] + N - 1) // N
                        n_in_full_r = (e_sub * d_e) // N
                        n_in_tot = n_blks * ct_dn_per_blk
                        s_3d = seeds_gpu.view(n_tokens, n_in_tot, 32)
                        c0_4d = c0_gpu.view(n_tokens, n_in_tot, self.p.num_q, N)
                        raw_res = []
                        for r_own, items in gpu_to_items.items():
                            if r_own == 0:
                                continue
                            in_cts = [c for pbi, _ in items for c in range(pbi * ct_dn_per_blk, (pbi + 1) * ct_dn_per_blk)]
                            ct_ids = [c for _, lb in items for c in range(lb * ct_dn_per_blk, (lb + 1) * ct_dn_per_blk)]
                            in_idx_0 = torch.tensor(in_cts, dtype=torch.long, device=self.primary_device)
                            sr_in = s_3d.index_select(1, in_idx_0).reshape(-1, 32).contiguous()
                            cr_in = c0_4d.index_select(1, in_idx_0).reshape(-1, self.p.num_q, N).contiguous()
                            self._ev_in.record(s0)
                            sr = self._streams[r_own]
                            sr.wait_event(self._ev_in)
                            with torch.cuda.device(r_own), torch.cuda.stream(sr):
                                eng_r = self.engines[r_own]
                                gk_b_r, gk_a_r = eng_r.session_gks[session_id]
                                cache_r = eng_r.moe_ntt_cache_down[moe_id]
                                idx_t = torch.tensor(ct_ids, dtype=torch.int32, device=eng_r.device)
                                ws_full = cache_r[0]
                                wc_full = None if hm != 0 else cache_r[1]
                                kids = eng_r.baby_only_kids if hm != 0 else eng_r.all_baby_kids
                                s_r = sr_in.to(eng_r.device, non_blocking=True)
                                c0_r = cr_in.to(eng_r.device, non_blocking=True)
                                y0, y1 = eng_r.ext.bsgs_forward_packed60_indexed(
                                    c0_r, None, s_r, ws_full, wc_full, hm, n_tokens, n_out, len(ct_ids),
                                    None, idx_t, n_in_full_r,
                                    kids, eng_r.giant_kids, eng_r.perms_gpu, gk_b_r, gk_a_r,
                                    eng_r.psi_br_qp, eng_r.psi_br_shoup_qp, eng_r.psi_inv_br_qp, eng_r.psi_inv_br_shoup_qp,
                                    eng_r.n_inv_qp, eng_r.n_inv_shoup_qp, eng_r.t_inv_mod_p, eng_r.t_inv_mod_p_shoup,
                                    eng_r.p_inv_mod_q, eng_r.p_inv_mod_q_shoup,
                                )
                                self._ev_out[r_own].record(sr)
                            raw_res.append((r_own, y0, y1))
                        acc0 = acc1 = None
                        if 0 in gpu_to_items:
                            items0 = gpu_to_items[0]
                            in_cts0 = [c for pbi, _ in items0 for c in range(pbi * ct_dn_per_blk, (pbi + 1) * ct_dn_per_blk)]
                            ct_ids0 = [c for _, lb in items0 for c in range(lb * ct_dn_per_blk, (lb + 1) * ct_dn_per_blk)]
                            eng0 = self.engines[0]
                            gk_b0, gk_a0 = eng0.session_gks[session_id]
                            cache0 = eng0.moe_ntt_cache_down[moe_id]
                            in_idx_0 = torch.tensor(in_cts0, dtype=torch.long, device=self.primary_device)
                            s0_in = s_3d.index_select(1, in_idx_0).reshape(-1, 32).contiguous()
                            c0_0 = c0_4d.index_select(1, in_idx_0).reshape(-1, self.p.num_q, N).contiguous()
                            idx0 = torch.tensor(ct_ids0, dtype=torch.int32, device=eng0.device)
                            ws0 = cache0[0]
                            wc0 = None if hm != 0 else cache0[1]
                            kids0 = eng0.baby_only_kids if hm != 0 else eng0.all_baby_kids
                            y0_0, y1_0 = eng0.ext.bsgs_forward_packed60_indexed(
                                c0_0, None, s0_in, ws0, wc0, hm, n_tokens, n_out, len(ct_ids0),
                                None, idx0, n_in_full_r,
                                kids0, eng0.giant_kids, eng0.perms_gpu, gk_b0, gk_a0,
                                eng0.psi_br_qp, eng0.psi_br_shoup_qp, eng0.psi_inv_br_qp, eng0.psi_inv_br_shoup_qp,
                                eng0.n_inv_qp, eng0.n_inv_shoup_qp, eng0.t_inv_mod_p, eng0.t_inv_mod_p_shoup,
                                eng0.p_inv_mod_q, eng0.p_inv_mod_q_shoup,
                            )
                            acc0 = y0_0.to(torch.int64) & 0xFFFFFFFF
                            acc1 = y1_0.to(torch.int64) & 0xFFFFFFFF
                        for (r_own, y0, y1) in raw_res:
                            s0.wait_event(self._ev_out[r_own])
                            u0 = y0.to(self.primary_device, non_blocking=True).to(torch.int64) & 0xFFFFFFFF
                            u1 = y1.to(self.primary_device, non_blocking=True).to(torch.int64) & 0xFFFFFFFF
                            acc0 = u0 if acc0 is None else (acc0 + u0)
                            acc1 = u1 if acc1 is None else (acc1 + u1)
                        return (acc0 % self._q_vec_gpu0).to(torch.int32), (acc1 % self._q_vec_gpu0).to(torch.int32)

        dim = d_e if is_down else M_e
        unit = (N // dim) if (N % dim == 0) else 0
        sub_ranges: List[Tuple[int, int, int, int]] = []  # (gpu_r, b0, b1, p0, p1) -> (r, b0, b1, p_cnt)
        if unit > 0 and self.num_gpus >= 2:
            n_blocks = (P + unit - 1) // unit
            if n_blocks >= 2:
                g_sub = min(self.num_gpus, n_blocks)
                blk_splits = np.array_split(np.arange(n_blocks), g_sub)
                for r, blks in enumerate(blk_splits):
                    b0, b1 = int(blks[0]), int(blks[-1]) + 1
                    sub_ranges.append((r, b0, b1))

        def _gather_pool_on_gpu(sub_pool: List[int], target_r: int) -> torch.Tensor:
            dev_t = torch.device(f"cuda:{target_r}")
            parts = []
            for eid in sub_pool:
                src_r = eid // e_sub
                loc = eid % e_sub
                w_gu_r, w_dn_r = self.engines[src_r].moe_raw[moe_id]
                t = w_dn_r[loc] if is_down else w_gu_r[loc]
                parts.append(t.to(dev_t, non_blocking=True) if t.device != dev_t else t)
            return torch.stack(parts, dim=0)

        if len(sub_ranges) > 1:
            if not is_down:
                hm = get_half_mode(P * M_e, plan["H"], self.p.half_N) if self.use_half_ring else 0
                n_in = (plan["H"] + N - 1) // N
                n_out_tot = (P * M_e + N - 1) // N
                self._ev_in.record(s0)
                raw_res = []
                for (r, b0, b1) in sub_ranges:
                    if r == 0:
                        continue
                    sub_pool = expert_pool[b0 * unit : min(P, b1 * unit)]
                    n_out_r = b1 - b0
                    sr = self._streams[r]
                    sr.wait_event(self._ev_in)
                    with torch.cuda.device(r), torch.cuda.stream(sr):
                        eng_r = self.engines[r]
                        gk_b_r, gk_a_r = eng_r.session_gks[session_id]
                        W_2d = _gather_pool_on_gpu(sub_pool, r).reshape(len(sub_pool) * M_e, plan["H"])
                        s_r = seeds_gpu.to(eng_r.device, non_blocking=True)
                        c0_r = c0_gpu.to(eng_r.device, non_blocking=True)
                        c1_r = eng_r.ext.expand_seeds_chacha20_q(s_r)
                        y0, y1 = eng_r._run_bsgs_from_raw_w(gk_b_r, gk_a_r, W_2d, n_tokens, n_out_r, n_in, c0_r, c1_r, hm)
                        self._ev_out[r].record(sr)
                    raw_res.append((r, n_out_r, y0, y1))
                # GPU 0
                _, b0_0, b1_0 = sub_ranges[0]
                sub_pool_0 = expert_pool[b0_0 * unit : min(P, b1_0 * unit)]
                n_out_0 = b1_0 - b0_0
                eng0 = self.engines[0]
                gk_b0, gk_a0 = eng0.session_gks[session_id]
                W_2d_0 = _gather_pool_on_gpu(sub_pool_0, 0).reshape(len(sub_pool_0) * M_e, plan["H"])
                c1_0 = eng0.ext.expand_seeds_chacha20_q(seeds_gpu)
                y0_0, y1_0 = eng0._run_bsgs_from_raw_w(gk_b0, gk_a0, W_2d_0, n_tokens, n_out_0, n_in, c0_gpu, c1_0, hm)
                parts0 = [y0_0.view(n_tokens, n_out_0, self.p.num_q, N)]
                parts1 = [y1_0.view(n_tokens, n_out_0, self.p.num_q, N)]
                for (r, n_out_r, y0, y1) in raw_res:
                    s0.wait_event(self._ev_out[r])
                    parts0.append(y0.to(self.primary_device, non_blocking=True).view(n_tokens, n_out_r, self.p.num_q, N))
                    parts1.append(y1.to(self.primary_device, non_blocking=True).view(n_tokens, n_out_r, self.p.num_q, N))
                return (
                    torch.cat(parts0, dim=1).reshape(n_tokens * n_out_tot, self.p.num_q, N),
                    torch.cat(parts1, dim=1).reshape(n_tokens * n_out_tot, self.p.num_q, N),
                )
            else:
                hm = get_half_mode(plan["H"], P * d_e, self.p.half_N) if self.use_half_ring else 0
                n_out = (plan["H"] + N - 1) // N
                n_in_tot = (P * d_e + N - 1) // N
                s_3d = seeds_gpu.view(n_tokens, n_in_tot, 32)
                c0_4d = c0_gpu.view(n_tokens, n_in_tot, self.p.num_q, N)
                raw_res = []
                for (r, b0, b1) in sub_ranges:
                    if r == 0:
                        continue
                    sub_pool = expert_pool[b0 * unit : min(P, b1 * unit)]
                    n_in_r = b1 - b0
                    sr_in = s_3d[:, b0:b1].reshape(-1, 32).contiguous()
                    cr_in = c0_4d[:, b0:b1].reshape(-1, self.p.num_q, N).contiguous()
                    self._ev_in.record(s0)
                    sr = self._streams[r]
                    sr.wait_event(self._ev_in)
                    with torch.cuda.device(r), torch.cuda.stream(sr):
                        eng_r = self.engines[r]
                        gk_b_r, gk_a_r = eng_r.session_gks[session_id]
                        W_2d = _gather_pool_on_gpu(sub_pool, r).permute(1, 0, 2).contiguous().view(plan["H"], len(sub_pool) * d_e)
                        s_r = sr_in.to(eng_r.device, non_blocking=True)
                        c0_r = cr_in.to(eng_r.device, non_blocking=True)
                        c1_r = eng_r.ext.expand_seeds_chacha20_q(s_r)
                        y0, y1 = eng_r._run_bsgs_from_raw_w(gk_b_r, gk_a_r, W_2d, n_tokens, n_out, n_in_r, c0_r, c1_r, hm)
                        self._ev_out[r].record(sr)
                    raw_res.append((r, y0, y1))
                _, b0_0, b1_0 = sub_ranges[0]
                sub_pool_0 = expert_pool[b0_0 * unit : min(P, b1_0 * unit)]
                n_in_0 = b1_0 - b0_0
                eng0 = self.engines[0]
                gk_b0, gk_a0 = eng0.session_gks[session_id]
                W_2d_0 = _gather_pool_on_gpu(sub_pool_0, 0).permute(1, 0, 2).contiguous().view(plan["H"], len(sub_pool_0) * d_e)
                s0_in = s_3d[:, b0_0:b1_0].reshape(-1, 32).contiguous()
                c0_0 = c0_4d[:, b0_0:b1_0].reshape(-1, self.p.num_q, N).contiguous()
                c1_0 = eng0.ext.expand_seeds_chacha20_q(s0_in)
                y0_0, y1_0 = eng0._run_bsgs_from_raw_w(gk_b0, gk_a0, W_2d_0, n_tokens, n_out, n_in_0, c0_0, c1_0, hm)
                acc0 = y0_0.to(torch.int64) & 0xFFFFFFFF
                acc1 = y1_0.to(torch.int64) & 0xFFFFFFFF
                for (r, y0, y1) in raw_res:
                    s0.wait_event(self._ev_out[r])
                    acc0 = acc0 + (y0.to(self.primary_device, non_blocking=True).to(torch.int64) & 0xFFFFFFFF)
                    acc1 = acc1 + (y1.to(self.primary_device, non_blocking=True).to(torch.int64) & 0xFFFFFFFF)
                return (acc0 % self._q_vec_gpu0).to(torch.int32), (acc1 % self._q_vec_gpu0).to(torch.int32)

        W_pool = _gather_pool_on_gpu(expert_pool, 0)
        eng0 = self.engines[0]
        gk_b, gk_a = eng0.session_gks[session_id]
        with torch.cuda.device(self.primary_device):
            c1_d = eng0.ext.expand_seeds_chacha20_q(seeds_gpu)
            if not is_down:
                W_2d = W_pool.reshape(P * M_e, plan["H"])
                hm = get_half_mode(P * M_e, plan["H"], self.p.half_N) if self.use_half_ring else 0
                n_out = (P * M_e + N - 1) // N
                n_in = (plan["H"] + N - 1) // N
            else:
                W_2d = W_pool.permute(1, 0, 2).contiguous().view(plan["H"], P * d_e)
                hm = get_half_mode(plan["H"], P * d_e, self.p.half_N) if self.use_half_ring else 0
                n_out = (plan["H"] + N - 1) // N
                n_in = (P * d_e + N - 1) // N
            return eng0._run_bsgs_from_raw_w(gk_b, gk_a, W_2d, n_tokens, n_out, n_in, c0_gpu, c1_d, hm)


class DataParallelBSGSEngine:
    """Data-Parallel Multi-GPU Engine for Speculative Batches (ZERO inter-GPU sync, linear Gx scaling!).

    Replicates Pre-NTT weights across all `G` GPUs when the model fits on 1 GPU (Qwen3.5-4B/9B, LFM2-8B-A1B).
    During speculative verification (`B_tok >= 2`), slices tokens across all `G` GPUs in parallel!
    """

    def __init__(
        self,
        ops: Dict[int, LinearOpSpec],
        weights_int8: Dict[int, np.ndarray],
        ctx: BGVContext,
        pre_ntt_budget_gb: float | None = None,
        num_gpus: Optional[int] = None,
        use_half_ring: bool = True,
        cache_lm_head: Optional[bool] = None,
        moe_weights: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> None:
        avail = torch.cuda.device_count()
        assert avail >= 1
        self.num_gpus = min(avail, num_gpus) if num_gpus is not None else avail
        self.ctx = ctx
        self.p = ctx.params
        self.ops = ops
        self.use_half_ring = use_half_ring
        self.primary_device = torch.device("cuda:0")

        pool = ThreadPoolExecutor(max_workers=self.num_gpus)

        def _init_gpu(r: int) -> CUDABSGSEngine:
            return CUDABSGSEngine(
                ops=ops,
                weights_int8=weights_int8,
                ctx=ctx,
                pre_ntt_budget_gb=pre_ntt_budget_gb,
                device=torch.device(f"cuda:{r}"),
                use_half_ring=use_half_ring,
                cache_lm_head=bool(cache_lm_head) if cache_lm_head is not None else False,
                moe_weights=moe_weights,
            )

        futs = [pool.submit(_init_gpu, r) for r in range(self.num_gpus)]
        self.engines: List[CUDABSGSEngine] = [f.result() for f in futs]
        pool.shutdown(wait=False)

        self._streams = [torch.cuda.default_stream(r) for r in range(self.num_gpus)]
        self._ev_in = torch.cuda.Event()
        self._ev_out = [torch.cuda.Event() for _ in range(self.num_gpus)]
        self.pre_ntt_ops_count = self.engines[0].pre_ntt_ops_count
        self.on_the_fly_ops_count = self.engines[0].on_the_fly_ops_count
        self.pre_ntt_gb = self.engines[0].pre_ntt_gb
        self.op_half_mode = dict(self.engines[0].op_half_mode)

    def register_session(self, session_id: int, gks: GaloisKeySet) -> None:
        gks.expand_all(self.p)
        for eng in self.engines:
            eng.register_session(session_id, gks)

    def _split_tokens(self, n_tokens: int) -> List[Tuple[int, int, int]]:
        g = min(self.num_gpus, n_tokens)
        base, rem = divmod(n_tokens, g)
        out = []
        t0 = 0
        for r in range(g):
            cnt = base + (1 if r < rem else 0)
            out.append((r, t0, t0 + cnt))
            t0 += cnt
        return out

    @torch.no_grad()
    def matmul_tensors_direct(
        self, session_id: int, op_id: int, n_tokens: int, seeds_gpu: torch.Tensor, c0_gpu: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if n_tokens == 1 or self.num_gpus == 1:
            return self.engines[0].matmul_tensors_direct(session_id, op_id, n_tokens, seeds_gpu, c0_gpu)
        op = self.ops[op_id]
        n_in = (op.in_features + self.p.N - 1) // self.p.N
        s_3d = seeds_gpu.view(n_tokens, n_in, 32)
        c0_4d = c0_gpu.view(n_tokens, n_in, self.p.num_q, self.p.N)
        splits = self._split_tokens(n_tokens)
        s0 = torch.cuda.current_stream(0)
        self._ev_in.record(s0)
        raw_res = []
        for (r, t0, t1) in splits[1:]:
            sr_in = s_3d[t0:t1].reshape(-1, 32).contiguous()
            cr_in = c0_4d[t0:t1].reshape(-1, self.p.num_q, self.p.N).contiguous()
            self._ev_in.record(s0)
            sr = self._streams[r]
            sr.wait_event(self._ev_in)
            with torch.cuda.device(r), torch.cuda.stream(sr):
                y0, y1 = self.engines[r].matmul_tensors_direct(session_id, op_id, t1 - t0, sr_in, cr_in)
                self._ev_out[r].record(sr)
            raw_res.append((r, y0, y1))
        _, t0_0, t1_0 = splits[0]
        y0_0, y1_0 = self.engines[0].matmul_tensors_direct(
            session_id, op_id, t1_0 - t0_0,
            s_3d[t0_0:t1_0].reshape(-1, 32).contiguous(),
            c0_4d[t0_0:t1_0].reshape(-1, self.p.num_q, self.p.N).contiguous(),
        )
        p0, p1 = [y0_0], [y1_0]
        for (r, y0, y1) in raw_res:
            s0.wait_event(self._ev_out[r])
            p0.append(y0.to(self.primary_device, non_blocking=True))
            p1.append(y1.to(self.primary_device, non_blocking=True))
        return torch.cat(p0, dim=0), torch.cat(p1, dim=0)

    @torch.no_grad()
    def moe_matmul_direct(
        self, session_id: int, moe_id: int, is_down: bool, n_tokens: int,
        expert_pool: Optional[List[int]], seeds_gpu: torch.Tensor, c0_gpu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if n_tokens == 1 or self.num_gpus == 1:
            return self.engines[0].moe_matmul_direct(
                session_id, moe_id, is_down, n_tokens, expert_pool, seeds_gpu, c0_gpu
            )
        n_in = seeds_gpu.shape[0] // n_tokens
        s_3d = seeds_gpu.view(n_tokens, n_in, 32)
        c0_4d = c0_gpu.view(n_tokens, n_in, self.p.num_q, self.p.N)
        splits = self._split_tokens(n_tokens)
        s0 = torch.cuda.current_stream(0)
        raw_res = []
        for (r, t0, t1) in splits[1:]:
            sr_in = s_3d[t0:t1].reshape(-1, 32).contiguous()
            cr_in = c0_4d[t0:t1].reshape(-1, self.p.num_q, self.p.N).contiguous()
            self._ev_in.record(s0)
            sr = self._streams[r]
            sr.wait_event(self._ev_in)
            with torch.cuda.device(r), torch.cuda.stream(sr):
                y0, y1 = self.engines[r].moe_matmul_direct(
                    session_id, moe_id, is_down, t1 - t0, expert_pool, sr_in, cr_in
                )
                self._ev_out[r].record(sr)
            raw_res.append((r, y0, y1))
        _, t0_0, t1_0 = splits[0]
        y0_0, y1_0 = self.engines[0].moe_matmul_direct(
            session_id, moe_id, is_down, t1_0 - t0_0, expert_pool,
            s_3d[t0_0:t1_0].reshape(-1, 32).contiguous(),
            c0_4d[t0_0:t1_0].reshape(-1, self.p.num_q, self.p.N).contiguous(),
        )
        p0, p1 = [y0_0], [y1_0]
        for (r, y0, y1) in raw_res:
            s0.wait_event(self._ev_out[r])
            p0.append(y0.to(self.primary_device, non_blocking=True))
            p1.append(y1.to(self.primary_device, non_blocking=True))
        return torch.cat(p0, dim=0), torch.cat(p1, dim=0)

    @torch.no_grad()
    def matmul_batch_seeded(self, session_id, op_id, n_tokens, seeds_np, c0_in_np):
        seeds_gpu = torch.from_numpy(np.array(seeds_np, dtype=np.uint8, copy=True)).to(self.primary_device)
        c0_gpu = torch.from_numpy(np.ascontiguousarray(c0_in_np).view(np.int32)).to(self.primary_device)
        y0, y1 = self.matmul_tensors_direct(session_id, op_id, n_tokens, seeds_gpu, c0_gpu)
        return y0.cpu().numpy().view(np.uint32), y1.cpu().numpy().view(np.uint32)

    @torch.no_grad()
    def moe_matmul_seeded(self, session_id, moe_id, is_down, n_tokens, expert_pool, seeds_np, c0_in_np):
        seeds_gpu = torch.from_numpy(np.array(seeds_np, dtype=np.uint8, copy=True)).to(self.primary_device)
        c0_gpu = torch.from_numpy(np.ascontiguousarray(c0_in_np).view(np.int32)).to(self.primary_device)
        y0, y1 = self.moe_matmul_direct(session_id, moe_id, is_down, n_tokens, expert_pool, seeds_gpu, c0_gpu)
        return y0.cpu().numpy().view(np.uint32), y1.cpu().numpy().view(np.uint32)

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
    ) -> Tuple[np.ndarray, np.ndarray]:
        seeds_gpu = torch.from_numpy(np.array(seeds_np, dtype=np.uint8, copy=True)).to(self.primary_device)
        c0_gpu = torch.from_numpy(np.ascontiguousarray(c0_in_np).view(np.int32)).to(self.primary_device)
        y0, y1 = self.moe_matmul_direct(session_id, moe_id, is_down, n_tokens, expert_pool, seeds_gpu, c0_gpu)
        return y0.cpu().numpy().view(np.uint32), y1.cpu().numpy().view(np.uint32)
