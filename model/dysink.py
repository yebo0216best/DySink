# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
"""DySink long tuning on noise sampled by the causal generator."""

import random

import torch
import torch.distributed as dist

from model.dmd import DMD
from pipeline.dysink_training import DySinkTrainingPipeline


def synchronized_choice(choices, device):
    """Keep all FSDP ranks on the same forward and recache schedule."""
    if not choices:
        raise ValueError("No valid choices for this training sequence")
    if not dist.is_initialized():
        return random.choice(choices)
    value = random.choice(choices) if dist.get_rank() == 0 else 0
    tensor = torch.tensor(value, dtype=torch.long, device=device)
    dist.broadcast(tensor, src=0)
    return tensor.item()


class DySinkModel(DMD):
    """DMD with the same context budget and PE settings used at inference."""

    @property
    def memory_encoder_config(self):
        return {
            "pe_config": self.args.memory_encoder_pe_config,
            "checkpoint_path": self.args.memory_encoder_pe_checkpoint,
        }

    def _initialize_inference_pipeline(self):
        # Construct only after the trainable modules have been FSDP-wrapped.
        self.inference_pipeline = DySinkTrainingPipeline.from_config(
            self.args, generator=self.generator, vae=self.vae, scheduler=self.scheduler,
            denoising_steps=self.denoising_step_list, context_budget=self.context_budget,
        )

    def _get_switch_frame_index(self, max_length):
        block = self.num_frame_per_block
        mode = getattr(self.args, "switch_mode", "random_choice")
        if mode == "fixed":
            choices = [self.args.fixed_switch_index]
        elif mode == "random":
            low, high = self.args.min_switch_frame_index, self.args.max_switch_frame_index
            choices = [low] if low == high else range(low, high, block)
        elif mode == "random_choice":
            choices = self.args.switch_choices
        else:
            raise ValueError(f"Unsupported switch_mode: {mode}")
        valid = [frame for frame in choices if 0 < frame < max_length]
        if not valid or any(frame % block for frame in valid):
            raise ValueError(f"Prompt switches must be on {block}-frame boundaries inside {max_length} frames")
        return synchronized_choice(valid, self.device)
