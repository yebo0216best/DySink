# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# To view a copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0
#
# No warranties are given. The work is provided "AS IS", without warranty of any kind, express or implied.
#
# SPDX-License-Identifier: Apache-2.0

"""DySink long tuning on the same causal memory path as single-prompt inference."""

import torch

from pipeline.dysink_memory import DySinkMemoryMixin
from pipeline.streaming_training import StreamingTrainingPipeline
from utils.context_budget import ContextBudget


class DySinkTrainingPipeline(DySinkMemoryMixin, StreamingTrainingPipeline):
    """Use DMD exit steps while keeping the visual memory alive across chunks."""

    def __init__(self, *args, context_budget: ContextBudget, vae, memory_encoder_config=None,
                 memory_dedup_threshold=0.96, global_sink=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.vae = vae
        self._configure_memory(
            context_budget, memory_dedup_threshold, memory_encoder_config,
            self.context_noise, global_sink,
        )

    @classmethod
    def from_config(cls, config, *, generator, vae, scheduler, denoising_steps, context_budget):
        """Build the rollout after the trainer has wrapped the generator."""
        return cls(
            generator=generator, vae=vae, scheduler=scheduler,
            denoising_step_list=denoising_steps,
            num_frame_per_block=config.num_frame_per_block,
            same_step_across_blocks=config.same_step_across_blocks,
            last_step_only=config.last_step_only,
            context_noise=config.context_noise,
            context_budget=context_budget,
            global_sink=config.global_sink,
            memory_dedup_threshold=config.memory_dedup_threshold,
            memory_encoder_config={
                "pe_config": config.memory_encoder_pe_config,
                "checkpoint_path": config.memory_encoder_pe_checkpoint,
            },
        )

    def clear_kv_cache(self):
        """Reset only between sequences, never on a prompt or chunk boundary."""
        super().clear_kv_cache()
        self._reset_memory()

    def _exit_timesteps(self, exit_index, device):
        if not self.same_step_across_blocks:
            return None, None
        schedule = self.scheduler.timesteps.to(device)

        def index_to_time(i):
            if i == len(self.denoising_step_list):
                return 0
            step = self.denoising_step_list[i]
            if torch.is_tensor(step):
                step = step.to(device)
            return 1000 - (schedule - step).abs().argmin().item()

        return index_to_time(exit_index), index_to_time(exit_index + 1)

    def generate_chunk_with_cache(
        self, noise, conditional_dict, *, current_start_frame=0, requires_grad=True,
        switch_frame_index=None, switch_conditional_dict=None, return_sim_step=False,
    ):
        """Generate only newly requested frames. Switch offsets are chunk-relative.

        The DMD loss uses the final prompt of the chunk. When a prompt changes
        inside it, the preceding blocks build context without gradient tracking.
        """
        batch_size, frames = noise.shape[:2]
        block = self.num_frame_per_block
        if frames <= 0 or frames % block or current_start_frame % block:
            raise ValueError("Training chunks must contain whole, aligned latent blocks")
        if switch_frame_index is not None:
            if not 0 <= switch_frame_index < frames or switch_frame_index % block:
                raise ValueError("A prompt switch must start a block in this chunk")
            if switch_conditional_dict is None:
                raise ValueError("A prompt switch requires switch_conditional_dict")

        if self.memory_top_k and self.memory_bank is None:
            self._initialize_memory_bank(batch_size)

        exits = self.generate_and_sync_list(
            frames // block, len(self.denoising_step_list), device=noise.device,
        )
        predictions = []
        for block_index, offset in enumerate(range(0, frames, block)):
            start = current_start_frame + offset
            if offset == switch_frame_index:
                conditional_dict = switch_conditional_dict
                self._switch_prompt(start, conditional_dict)

            prediction = self._denoise_block(
                noise[:, offset:offset + block], conditional_dict, start,
                exit_step=exits[0 if self.same_step_across_blocks else block_index],
                requires_grad=requires_grad and (switch_frame_index is None or offset >= switch_frame_index),
            )
            predictions.append(prediction)
            if self.memory_top_k:
                self._record_block(prediction, start)

        output = torch.cat(predictions, dim=1)
        start_time, end_time = self._exit_timesteps(exits[0], noise.device)
        if return_sim_step:
            return output, start_time, end_time, exits[0] + 1
        return output, start_time, end_time
