# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# To view a copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0
#
# No warranties are given. The work is provided "AS IS", without warranty of any kind, express or implied.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared streaming cache allocation and synchronized DMD timestep sampling."""

import torch
import torch.distributed as dist


class StreamingTrainingPipeline:
    def __init__(self, denoising_step_list, scheduler, generator, num_frame_per_block=3,
                 same_step_across_blocks=False, last_step_only=False, context_noise=0):
        self.scheduler = scheduler
        self.generator = generator
        self.denoising_step_list = denoising_step_list
        if self.denoising_step_list[-1] == 0:
            self.denoising_step_list = self.denoising_step_list[:-1]
        if not len(self.denoising_step_list):
            raise ValueError("The denoising schedule needs a nonzero timestep")
        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560
        self.num_frame_per_block = num_frame_per_block
        self.context_noise = context_noise
        self.kv_cache1 = None
        self.crossattn_cache = None
        self.same_step_across_blocks = same_step_across_blocks
        self.last_step_only = last_step_only

    def generate_and_sync_list(self, num_blocks, num_denoising_steps, device):
        if self.last_step_only or num_denoising_steps == 1:
            # A full rollout should draw the same scheduler noise as inference.
            return [num_denoising_steps - 1] * num_blocks
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            indices = torch.randint(num_denoising_steps, (num_blocks,), device=device)
        else:
            indices = torch.empty(num_blocks, dtype=torch.long, device=device)
        if dist.is_initialized():
            dist.broadcast(indices, src=0)
        return indices.tolist()

    def _initialize_kv_cache(self, batch_size, dtype, device):
        shape = (batch_size, self.kv_cache_size, 12, 128)
        self.kv_cache1 = [
            dict(k=torch.zeros(shape, dtype=dtype, device=device),
                 v=torch.zeros(shape, dtype=dtype, device=device),
                 global_end_index=torch.zeros(1, dtype=torch.long, device=device),
                 local_end_index=torch.zeros(1, dtype=torch.long, device=device))
            for _ in range(self.num_transformer_blocks)
        ]

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        shape = (batch_size, 512, 12, 128)
        self.crossattn_cache = [
            dict(k=torch.zeros(shape, dtype=dtype, device=device),
                 v=torch.zeros(shape, dtype=dtype, device=device),
                 is_init=False)
            for _ in range(self.num_transformer_blocks)
        ]

    @torch.no_grad()
    def clear_kv_cache(self):
        """Reuse allocated storage only after clearing all sequence-local state."""
        for layer in self.kv_cache1 or []:
            layer["k"].zero_()
            layer["v"].zero_()
            layer["global_end_index"].zero_()
            layer["local_end_index"].zero_()
        for layer in self.crossattn_cache or []:
            layer["k"].zero_()
            layer["v"].zero_()
            layer["is_init"] = False
