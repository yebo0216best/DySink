# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# To view a copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0
#
# No warranties are given. The work is provided "AS IS", without warranty of any kind, express or implied.
#
# SPDX-License-Identifier: Apache-2.0
"""Carry one DySink video across successive distribution matching updates."""

import torch

from model.dysink import synchronized_choice
from utils.wan_wrapper import WanDiffusionWrapper


class DySinkStreamingModel:
    """Roll out new blocks only, reusing the same memory across loss windows."""

    def __init__(self, base_model, config):
        self.base_model = base_model
        self.device = base_model.device
        self.dtype = base_model.dtype
        self.fake_score = base_model.fake_score
        self.scheduler = base_model.scheduler
        self.denoising_loss_func = base_model.denoising_loss_func
        self.num_frame_per_block = base_model.num_frame_per_block
        self.batch_size = config.batch_size
        self.latent_shape = tuple(config.image_or_video_shape[2:])
        self.chunk_size = config.streaming_chunk_size
        self.min_new_frame = config.streaming_min_new_frame
        self.max_length = config.streaming_max_length
        self.possible_max_length = getattr(config, "streaming_possible_max_length", None)
        if not 0 < self.min_new_frame <= self.chunk_size:
            raise ValueError("streaming_min_new_frame must fit in the training window")
        if any(n % self.num_frame_per_block for n in (self.chunk_size, self.min_new_frame)):
            raise ValueError("Streaming lengths must be whole generator blocks")
        if base_model.inference_pipeline is None:
            base_model._initialize_inference_pipeline()
        self.inference_pipeline = base_model.inference_pipeline
        self.current_length = 0
        self.sequence_length = 0
        self.previous_frames = None

    def choose_length(self):
        length = (synchronized_choice(self.possible_max_length, self.device)
                  if self.possible_max_length else self.max_length)
        if length < self.chunk_size or length % self.num_frame_per_block:
            raise ValueError("A training sequence must contain a full chunk and whole blocks")
        return length

    def setup_sequence(self, conditional_dict, unconditional_dict, switch_conditional_dict,
                       switch_frame_index, temp_max_length):
        """Reset all generation state exactly once per video, never at a chunk boundary."""
        pipe = self.inference_pipeline
        pipe.clear_kv_cache()
        if pipe.kv_cache1 is None:
            pipe._initialize_kv_cache(batch_size=self.batch_size, dtype=self.dtype, device=self.device)
        if pipe.crossattn_cache is None:
            pipe._initialize_crossattn_cache(batch_size=self.batch_size, dtype=self.dtype, device=self.device)
        self.current_length = 0
        self.sequence_length = temp_max_length
        self.previous_frames = None
        self.conditional_dict = conditional_dict
        self.unconditional_dict = unconditional_dict
        self.switch_conditional_dict = switch_conditional_dict
        self.switch_frame_index = switch_frame_index

    def can_generate_more(self):
        needed = self.chunk_size if self.previous_frames is None else self.min_new_frame
        return self.current_length + needed <= self.sequence_length

    def _generate_chunk(self, noise, requires_grad):
        start = self.current_length
        end = start + noise.shape[1]
        switch = self.switch_frame_index
        kwargs = {}
        if start <= switch < end:
            # A switch at the very start still needs a recache under the new prompt.
            kwargs.update(switch_frame_index=switch - start,
                          switch_conditional_dict=self.switch_conditional_dict)
        condition = self.switch_conditional_dict if start > switch else self.conditional_dict
        return self.inference_pipeline.generate_chunk_with_cache(
            noise=noise, conditional_dict=condition, current_start_frame=start,
            requires_grad=requires_grad, **kwargs,
        )

    @torch.no_grad()
    def _loss_window_anchor(self, previous_frames, overlap):
        """Turn the start of an overlapping loss window into an image latent.

        This short clip is used only by the score networks. The PE decoder has
        its own causal state, maintained by the training pipeline.
        """
        prefix = previous_frames[:, :previous_frames.shape[1] - overlap + 1]
        pixels = self.base_model.vae.decode_to_pixel(prefix)
        image = pixels[:, -1:].to(self.dtype).permute(0, 2, 1, 3, 4)
        return self.base_model.vae.encode_to_latent(image).to(self.dtype)

    def generate_next_chunk(self, requires_grad=True):
        if not self.can_generate_more():
            raise ValueError("No complete training window remains in this sequence")
        start = self.current_length
        previous = self.previous_frames
        new_frames = self.chunk_size
        if previous is not None:
            # As in the original long tuning schedule, retain at least one
            # overlapping block whenever the minimum allows it.
            maximum = min(self.sequence_length - start, self.chunk_size - self.num_frame_per_block)
            if self.min_new_frame < self.chunk_size:
                choices = range(self.min_new_frame, maximum + 1, self.num_frame_per_block)
                new_frames = synchronized_choice(choices, self.device)
        overlap = self.chunk_size - new_frames
        noise = torch.randn((self.batch_size, new_frames, *self.latent_shape),
                            device=self.device, dtype=self.dtype)
        generated, step_from, step_to = self._generate_chunk(noise, requires_grad)
        if overlap:
            history = previous[:, -overlap:]
            self.previous_frames = torch.cat((history, generated.detach()), dim=1)
            anchor = self._loss_window_anchor(previous, overlap)
            chunk = torch.cat((anchor, history[:, 1:], generated), dim=1)
        else:
            self.previous_frames = generated.detach().clone()
            chunk = generated

        # The visual bank and cache advance once for each newly generated block.
        self.current_length += new_frames
        mask = torch.ones_like(chunk, dtype=torch.bool)
        # A mixed-prompt chunk is scored against its final prompt only.
        # The prefix before the switch built context without gradients.
        ignored = overlap
        if start < self.switch_frame_index < self.current_length:
            ignored += self.switch_frame_index - start
        mask[:, :ignored] = False
        condition = (self.switch_conditional_dict if self.current_length > self.switch_frame_index
                     else self.conditional_dict)
        return chunk, {
            "denoised_timestep_from": step_from,
            "denoised_timestep_to": step_to,
            "chunk_start_frame": start,
            "new_frames_generated": new_frames,
            "conditional_dict": condition,
            "gradient_mask": mask,
        }

    def compute_generator_loss(self, chunk, chunk_info):
        return self.base_model.compute_distribution_matching_loss(
            image_or_video=chunk,
            conditional_dict=chunk_info["conditional_dict"],
            unconditional_dict=self.unconditional_dict,
            gradient_mask=chunk_info["gradient_mask"],
            denoised_timestep_from=chunk_info["denoised_timestep_from"],
            denoised_timestep_to=chunk_info["denoised_timestep_to"],
        )

    def compute_critic_loss(self, chunk, chunk_info):
        """Fit the critic on detached frames from the same causal rollout."""
        chunk = chunk.detach()
        batch_size, num_frame = chunk.shape[:2]
        model = self.base_model
        step_from = chunk_info["denoised_timestep_from"]
        step_to = chunk_info["denoised_timestep_to"]
        low = step_to if model.ts_schedule and step_to is not None else model.min_score_timestep
        high = step_from if model.ts_schedule_max and step_from is not None else model.num_train_timestep
        critic_timestep = model._get_timestep(low, high, batch_size, num_frame)
        if model.timestep_shift > 1:
            t = critic_timestep / 1000
            critic_timestep = 1000 * (model.timestep_shift * t / (1 + (model.timestep_shift - 1) * t))
        critic_timestep = critic_timestep.clamp(model.min_step, model.max_step)
        critic_noise = torch.randn_like(chunk)
        noisy_chunk = self.scheduler.add_noise(
            chunk.flatten(0, 1),
            critic_noise.flatten(0, 1),
            critic_timestep.flatten(0, 1)
        ).unflatten(0, (batch_size, num_frame))
        _, pred_fake_image = self.fake_score(
            noisy_image_or_video=noisy_chunk,
            conditional_dict=chunk_info["conditional_dict"],
            timestep=critic_timestep,
        )

        pred_fake_noise = None
        flow_pred = None
        if model.args.denoising_loss_type == "flow":
            flow_pred = WanDiffusionWrapper._convert_x0_to_flow_pred(
                scheduler=self.scheduler,
                x0_pred=pred_fake_image.flatten(0, 1),
                xt=noisy_chunk.flatten(0, 1),
                timestep=critic_timestep.flatten(0, 1),
            )
        elif model.args.denoising_loss_type == "noise":
            pred_fake_noise = self.scheduler.convert_x0_to_noise(
                x0=pred_fake_image.flatten(0, 1),
                xt=noisy_chunk.flatten(0, 1),
                timestep=critic_timestep.flatten(0, 1),
            )
        loss = self.denoising_loss_func(
            x=chunk.flatten(0, 1),
            x_pred=pred_fake_image.flatten(0, 1),
            noise=critic_noise.flatten(0, 1),
            noise_pred=pred_fake_noise,
            alphas_cumprod=self.scheduler.alphas_cumprod,
            timestep=critic_timestep.flatten(0, 1),
            flow_pred=flow_pred,
            gradient_mask=chunk_info["gradient_mask"].flatten(0, 1),
        )
        return loss, {}
