"""GPU-accelerated client RNS-BGV encrypt & decrypt (3-Limb & 2-Limb + Half-Ring + Zero-Copy GPU)."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from phantxm.crypto.bgv import BGVContext, SecretKey
from phantxm.crypto.sampling import fresh_key, os_random_bytes
from .engine import _shoup, get_cuda_ext


class CUDAClientCrypto:
    """Drop-in GPU accelerator for client-side encrypt/decrypt (3-limb & 2-limb, Half-Ring aware)."""

    def __init__(self, ctx: BGVContext, sk: SecretKey, device: torch.device | str = "cuda:0") -> None:
        self.ctx = ctx
        self.p = ctx.params
        self.num_q = self.p.num_q
        self.ext = get_cuda_ext(self.num_q)
        self.device = torch.device(device)

        with torch.cuda.device(self.device):
            self.s_ntt_q = torch.tensor(
                sk.s_ntt_qp[: self.p.num_q].astype(np.uint32).view(np.int32),
                dtype=torch.int32,
                device=self.device,
            )
            psi_br_q = [plan.psi_br.astype(np.uint32) for plan in ctx.ntt_qp]
            psi_inv_q = [plan.psi_inv_br.astype(np.uint32) for plan in ctx.ntt_qp]
            self.psi_br_qp = torch.tensor(
                np.stack(psi_br_q, axis=0).view(np.int32), dtype=torch.int32, device=self.device
            )
            self.psi_br_shoup_qp = torch.tensor(
                np.stack([_shoup(a, m) for a, m in zip(psi_br_q, self.p.all_primes)], axis=0).view(np.int32),
                dtype=torch.int32,
                device=self.device,
            )
            self.psi_inv_br_qp = torch.tensor(
                np.stack(psi_inv_q, axis=0).view(np.int32), dtype=torch.int32, device=self.device
            )
            self.psi_inv_br_shoup_qp = torch.tensor(
                np.stack([_shoup(a, m) for a, m in zip(psi_inv_q, self.p.all_primes)], axis=0).view(np.int32),
                dtype=torch.int32,
                device=self.device,
            )
            n_inv_arr = np.array([plan.n_inv for plan in ctx.ntt_qp], dtype=np.uint32)
            n_inv_s = np.array(
                [_shoup(int(plan.n_inv), m) for plan, m in zip(ctx.ntt_qp, self.p.all_primes)],
                dtype=np.uint32,
            )
            self.n_inv_qp = torch.tensor(n_inv_arr.view(np.int32), dtype=torch.int32, device=self.device)
            self.n_inv_shoup_qp = torch.tensor(n_inv_s.view(np.int32), dtype=torch.int32, device=self.device)

            psi_t = ctx.encoder.ntt_t.psi_br.astype(np.uint32)
            psi_inv_t = ctx.encoder.ntt_t.psi_inv_br.astype(np.uint32)
            self.psi_br_t = torch.tensor(psi_t.view(np.int32), dtype=torch.int32, device=self.device)
            self.psi_br_t_shoup = torch.tensor(
                _shoup(psi_t, self.p.t).view(np.int32), dtype=torch.int32, device=self.device
            )
            self.psi_inv_br_t = torch.tensor(psi_inv_t.view(np.int32), dtype=torch.int32, device=self.device)
            self.psi_inv_br_t_shoup = torch.tensor(
                _shoup(psi_inv_t, self.p.t).view(np.int32), dtype=torch.int32, device=self.device
            )
            self.n_inv_t = int(ctx.encoder.ntt_t.n_inv)
            self.n_inv_t_shoup = int(_shoup(self.n_inv_t, self.p.t))
            self.ntt_to_slot = torch.tensor(
                ctx.encoder.ntt_to_slot.astype(np.int32), dtype=torch.int32, device=self.device
            )
            self.slot_to_ntt = torch.tensor(
                ctx.encoder.slot_to_ntt.astype(np.int32), dtype=torch.int32, device=self.device
            )
            qhi = np.array(self.p.q_hat_inv_mod_q, dtype=np.uint32)
            qhi_s = np.array(
                [_shoup(int(v), q) for v, q in zip(self.p.q_hat_inv_mod_q, self.p.q_primes)],
                dtype=np.uint32,
            )
            self.q_hat_inv_q = torch.tensor(qhi.view(np.int32), dtype=torch.int32, device=self.device)
            self.q_hat_inv_q_shoup = torch.tensor(qhi_s.view(np.int32), dtype=torch.int32, device=self.device)
            self.q_hat_mod_t = torch.tensor(
                np.array(self.p.q_hat_mod_t, dtype=np.uint32).view(np.int32),
                dtype=torch.int32,
                device=self.device,
            )
            self.q_mod_t = int(self.p.Q_mod_t)
            self._pin_c0_out: dict[int, torch.Tensor] = {}
            self._pin_c0_in: dict[int, torch.Tensor] = {}
            self._pin_c1_in: dict[int, torch.Tensor] = {}
            # Pool of public per-ciphertext seeds, filled from the OS CSPRNG (2 MB per refill) so
            # an RPC does not pay for a host-to-GPU copy. These seeds go to the server. The error
            # stream is keyed separately, by a fresh OS-random key per encrypt call.
            self._seed_pool_size = 65536
            self._seed_pool = self._os_seeds_gpu(self._seed_pool_size)
            self._seed_pos = 0

    def _os_seeds_gpu(self, count: int) -> torch.Tensor:
        raw = bytearray(os_random_bytes(count * 32))
        return torch.frombuffer(raw, dtype=torch.uint8).view(count, 32).to(self.device)

    def _next_seeds_gpu(self, B: int) -> torch.Tensor:
        if B >= self._seed_pool_size:
            return self._os_seeds_gpu(B)
        if self._seed_pos + B > self._seed_pool_size:
            self._seed_pool = self._os_seeds_gpu(self._seed_pool_size)
            self._seed_pos = 0
        out = self._seed_pool[self._seed_pos : self._seed_pos + B]
        self._seed_pos += B
        return out

    def _get_pin(self, cache: dict, B: int) -> torch.Tensor:
        t = cache.get(B)
        if t is None:
            t = torch.empty((B, self.p.num_q, self.p.N), dtype=torch.int32, pin_memory=True)
            cache[B] = t
        return t

    @torch.no_grad()
    def quantize_and_encrypt_gpu(
        self, x_2d: torch.Tensor, act_bits: int = 8, half_mode: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-copy GPU encrypt: returns (seeds_gpu [B,32] u8, c0_gpu [B,num_q,N] i32, x_scales [n_tok])."""
        n_tokens, K = x_2d.shape
        n_in_ct = (K + self.p.N - 1) // self.p.N

        with torch.cuda.device(self.device):
            xf = x_2d.to(self.device).float() if (x_2d.device != self.device or x_2d.dtype != torch.float32) else x_2d
            if self.num_q == 2 and hasattr(self.ext, "quantize_pack_slots"):
                slots_gpu, x_scales = self.ext.quantize_pack_slots(xf, act_bits, half_mode)
            else:
                qmax = float((1 << (act_bits - 1)) - 1)
                max_abs = xf.abs().amax(dim=1)
                x_scales = torch.where(max_abs > 0, max_abs / qmax, torch.ones_like(max_abs))
                x_q = torch.clamp(torch.round(xf / x_scales[:, None]), -qmax, qmax).to(torch.int32)
                slots_gpu = torch.zeros((n_tokens, n_in_ct * self.p.N), dtype=torch.int32, device=self.device)
                slots_gpu[:, :K] = x_q
                if half_mode == 1:
                    slots_gpu[:, self.p.half_N : self.p.half_N + K] = x_q
                slots_gpu = slots_gpu.view(n_tokens * n_in_ct, self.p.N)

            B = n_tokens * n_in_ct
            seeds_gpu = self._next_seeds_gpu(B)
            noise_key = fresh_key()

            c0_gpu, _ = self.ext.bgv_encrypt_batch(
                self.s_ntt_q, slots_gpu, seeds_gpu, self.ntt_to_slot,
                self.psi_inv_br_t, self.psi_inv_br_t_shoup,
                self.n_inv_t, self.n_inv_t_shoup,
                self.psi_br_qp, self.psi_br_shoup_qp, noise_key,
            )
            return seeds_gpu, c0_gpu, x_scales

    @torch.no_grad()
    def decrypt_and_rescale_gpu(
        self,
        c0_gpu: torch.Tensor,
        c1_gpu: torch.Tensor,
        n_tokens: int,
        out_features: int,
        x_scales_gpu: torch.Tensor,
        w_scales_gpu: torch.Tensor,
        half_mode: int = 0,
    ) -> torch.Tensor:
        """Zero-copy GPU decrypt + rescale (handles Half-Ring mode 2 fold_out automatically!)."""
        with torch.cuda.device(self.device):
            c0_d = c0_gpu if c0_gpu.device == self.device else c0_gpu.to(self.device)
            c1_d = c1_gpu if c1_gpu.device == self.device else c1_gpu.to(self.device)
            if self.num_q == 2:
                slots_gpu = self.ext.bgv_decrypt_batch(
                    self.s_ntt_q, c0_d, c1_d, self.slot_to_ntt,
                    self.psi_br_t, self.psi_br_t_shoup,
                    self.psi_inv_br_qp, self.psi_inv_br_shoup_qp,
                    self.n_inv_qp, self.n_inv_shoup_qp,
                    self.q_hat_inv_q, self.q_hat_inv_q_shoup,
                )
                if hasattr(self.ext, "unpack_rescale_slots"):
                    return self.ext.unpack_rescale_slots(
                        slots_gpu, x_scales_gpu, w_scales_gpu, n_tokens, out_features, half_mode
                    )
            else:
                slots_gpu = self.ext.bgv_decrypt_batch(
                    self.s_ntt_q, c0_d, c1_d, self.slot_to_ntt,
                    self.psi_br_t, self.psi_br_t_shoup,
                    self.psi_inv_br_qp, self.psi_inv_br_shoup_qp,
                    self.n_inv_qp, self.n_inv_shoup_qp,
                    self.q_hat_inv_q, self.q_hat_inv_q_shoup,
                    self.q_hat_mod_t, self.q_mod_t,
                )
            n_out_ct = (out_features + self.p.N - 1) // self.p.N
            slots_2d = slots_gpu.view(n_tokens, n_out_ct * self.p.N)
            if half_mode == 2:
                dec = (slots_2d[:, :out_features] + slots_2d[:, self.p.half_N : self.p.half_N + out_features]).float()
            else:
                dec = slots_2d[:, :out_features].float()
            return dec * (x_scales_gpu[:, None] * w_scales_gpu[None, :])

    @torch.no_grad()
    def quantize_and_encrypt(
        self, x_2d: torch.Tensor, act_bits: int = 10, half_mode: int = 0
    ) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
        seeds_gpu, c0_gpu, x_scales = self.quantize_and_encrypt_gpu(x_2d, act_bits=act_bits, half_mode=half_mode)
        B = c0_gpu.shape[0]
        pin_c0 = self._get_pin(self._pin_c0_out, B)
        pin_c0.copy_(c0_gpu, non_blocking=False)
        return seeds_gpu.cpu().numpy(), pin_c0.numpy().view(np.uint32), x_scales

    @torch.no_grad()
    def decrypt_and_rescale(
        self,
        c0_np: np.ndarray,
        c1_np: np.ndarray,
        n_tokens: int,
        out_features: int,
        x_scales_gpu: torch.Tensor,
        w_scales_gpu: torch.Tensor,
        half_mode: int = 0,
    ) -> torch.Tensor:
        B = c0_np.shape[0]
        pin0 = self._get_pin(self._pin_c0_in, B)
        pin1 = self._get_pin(self._pin_c1_in, B)
        np.copyto(pin0.numpy().view(np.uint32), c0_np)
        np.copyto(pin1.numpy().view(np.uint32), c1_np)
        c0_gpu = pin0.to(self.device, non_blocking=True)
        c1_gpu = pin1.to(self.device, non_blocking=True)
        return self.decrypt_and_rescale_gpu(
            c0_gpu, c1_gpu, n_tokens, out_features, x_scales_gpu, w_scales_gpu, half_mode=half_mode
        )
