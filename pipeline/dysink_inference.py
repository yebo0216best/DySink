# SPDX-License-Identifier: Apache-2.0
"""Blockwise DySink inference with optional prompt changes and streamed RGB output."""

import torch

from pipeline.causal_inference import CausalInferencePipeline
from pipeline.dysink_memory import DySinkMemoryMixin
from utils.context_budget import prepare_inference_context


class DySinkInferencePipeline(DySinkMemoryMixin, CausalInferencePipeline):
    def __init__(self, args, device, generator=None, text_encoder=None, vae=None,
                 memory_encoder_config=None):
        args, budget = prepare_inference_context(args)
        super().__init__(args, device, generator, text_encoder, vae)
        pe = {
            "pe_config": getattr(args, "memory_encoder_pe_config", "PE-Core-S16-384"),
            "checkpoint_path": getattr(args, "memory_encoder_pe_checkpoint", None),
        }
        pe.update(memory_encoder_config or {})
        self._configure_memory(
            budget, getattr(args, "memory_dedup_threshold", 0.96), pe,
            getattr(args, "context_noise", 0), getattr(args, "global_sink", True),
        )
        self.last_memory_bank_stats = []

    @torch.no_grad()
    def inference_with_memory(
        self, noise, text_prompts, return_latents=False, profile=False, low_memory=False,
        use_memory_retrieval=True, video_callback=None, *, text_prompts_list=None,
        switch_frame_indices=None,
    ):
        """Process one sequence. A switch takes effect at the next block boundary.

        The optional callback receives [B, T, C, H, W] pixels in [0, 1].
        When supplied, the video return value is None. The causal VAE stream
        remains continuous across prompt changes and rejected memory entries.
        """
        self.last_memory_bank_stats = []
        self._reset_memory()
        batch_size, num_frames = noise.shape[:2]
        block = self.num_frame_per_block
        if num_frames <= 0 or num_frames % block:
            raise ValueError("The noise must contain a positive number of whole latent blocks")
        segments = text_prompts_list if text_prompts_list is not None else [text_prompts]
        switches = list(switch_frame_indices or [])
        if len(segments) != len(switches) + 1 or any(len(p) != batch_size for p in segments):
            raise ValueError("Provide one prompt per sample in each segment and a switch between segments")
        boundaries = [((int(t) + block - 1) // block) * block for t in switches]
        if any(left >= right for left, right in zip([0] + boundaries, boundaries + [num_frames])):
            raise ValueError("Each prompt segment must contain at least one generated block")

        conditions = [self.text_encoder(text_prompts=p) for p in segments]
        if low_memory:
            from utils.memory import get_cuda_free_memory_gb, move_model_to_device_with_memory_preservation

            move_model_to_device_with_memory_preservation(
                self.text_encoder, target_device=noise.device,
                preserved_memory_gb=get_cuda_free_memory_gb(noise.device) + 5,
            )

        output = None
        if video_callback is None or return_latents:
            output = torch.empty_like(noise, device="cpu" if low_memory else noise.device)
        self._initialize_kv_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device,
            kv_cache_size_override=self.kv_cache_size,
        )
        self._initialize_crossattn_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)
        retrieve = bool(use_memory_retrieval and self.memory_top_k)
        if retrieve:
            self._initialize_memory_bank(batch_size)

        segment = 0
        try:
            for start in range(0, num_frames, block):
                if segment < len(boundaries) and start == boundaries[segment]:
                    segment += 1
                    self._switch_prompt(start, conditions[segment])
                latent = self._denoise_block(noise[:, start:start + block], conditions[segment], start)
                if output is not None:
                    output[:, start:start + block] = latent.to(output.device)
                if retrieve or video_callback is not None:
                    pixels = self._record_block(latent, start)
                    if video_callback is not None:
                        video_callback(pixels)
                    del pixels
            stats = self._bank_statistics(batch_size, num_frames // block, retrieve)
        finally:
            self._reset_memory()

        video = None
        if video_callback is None:
            video = self.vae.decode_to_pixel(output.to(noise.device), use_cache=False)
            video = (video * 0.5 + 0.5).clamp(0, 1)
        self.last_memory_bank_stats = stats
        if return_latents:
            return video, output.to(noise.device)
        return video

    def _bank_statistics(self, batch_size, num_blocks, retrieve):
        stats = []
        for sample in range(batch_size):
            bank = self.memory_bank[sample] if retrieve else None
            admitted = bank.total_admitted_blocks if bank is not None else 0
            retained = len(bank) if bank is not None else 0
            stats.append({
                "retrieval_enabled": retrieve,
                "generated_blocks": num_blocks,
                "total_admitted_blocks": admitted,
                "retained_blocks": retained,
                "evicted_blocks": admitted - retained,
                "dedup_skipped_blocks": num_blocks - admitted if retrieve else 0,
            })
        return stats

    def inference(self, noise, text_prompts, return_latents=False, profile=False,
                  low_memory=False, video_callback=None):
        return self.inference_with_memory(
            noise=noise, text_prompts=text_prompts, return_latents=return_latents,
            profile=profile, low_memory=low_memory,
            use_memory_retrieval=self.context_budget.use_retrieval,
            video_callback=video_callback,
        )
