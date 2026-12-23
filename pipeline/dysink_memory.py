# SPDX-License-Identifier: Apache-2.0
"""Shared causal block rollout and visual memory for inference and long tuning."""

from collections import deque

import torch
import torch.distributed as dist

from utils.context_budget import ContextBudget
from utils.memory_bank import MemoryBank, extract_kv_cache_for_frame
from utils.vae_decode_stream import CausalVAEDecodeStream


class DySinkMemoryMixin:
    """Keep KV, visual memory and VAE history on one absolute latent timeline."""

    def _configure_memory(
        self, context_budget: ContextBudget, memory_dedup_threshold,
        memory_encoder_config, context_noise, global_sink,
    ):
        if context_budget is None or context_budget.block_frames != self.num_frame_per_block:
            raise ValueError("DySink requires a context budget matching num_frame_per_block")
        self.context_budget = context_budget
        self.local_attn_size = context_budget.total_frames
        self.kv_cache_size = context_budget.rolling_cache_frames * self.frame_seq_length
        self.memory_top_k = context_budget.retrieval_blocks
        self.memory_max_entries = context_budget.memory_bank_max_blocks
        self.memory_dedup_threshold = memory_dedup_threshold
        self.context_noise = context_noise
        self.global_sink = global_sink
        self._memory_encoder = None
        self._memory_encoder_config = memory_encoder_config or {}
        self._pe_decode_stream = CausalVAEDecodeStream(self.vae)
        self.memory_bank = None
        self._previous_block_feature = None
        # Retain only the prefix and recent latents required for prompt switches.
        # These remain available even when deduplication rejected their bank KV.
        self._sink_latents = {}
        self._recent_latents = deque(maxlen=context_budget.total_frames // self.num_frame_per_block)

    def _reset_memory(self):
        self._pe_decode_stream.reset()
        self._previous_block_feature = None
        self._sink_latents.clear()
        self._recent_latents.clear()
        if self.memory_bank is not None:
            for bank in self.memory_bank:
                bank.clear()
            self.memory_bank = None

    @property
    def _memory_device(self):
        # During FSDP offload the parameters may be sharded or off-device.
        if getattr(self, "kv_cache1", None):
            return self.kv_cache1[0]["k"].device
        return self.generator.model.patch_embedding.weight.device

    @property
    def memory_encoder(self):
        if self._memory_encoder is None:
            from utils.pe_encoder import PEEncoder

            self._memory_encoder = PEEncoder(
                pe_config=self._memory_encoder_config.get("pe_config", "PE-Core-S16-384"),
                checkpoint_path=self._memory_encoder_config.get("checkpoint_path"),
                device=self._memory_device,
                dtype=torch.float32,
            )
        return self._memory_encoder

    def _initialize_memory_bank(self, batch_size=1):
        self._previous_block_feature = None
        self.memory_bank = [
            MemoryBank(
                feature_dim=self.memory_encoder.feature_dim,
                top_k=self.memory_top_k,
                max_entries=self.memory_max_entries,
                device=self._memory_device,
            )
            for _ in range(batch_size)
        ]

    def _retrieve_kv_cache(self, query_feature, current_frame_idx, sample_idx, return_info=False):
        """Exclude the entire rolling history that the gate can backfill from."""
        if not self.memory_bank or not self.memory_bank[sample_idx]:
            return (None, [], []) if return_info else None
        return self.memory_bank[sample_idx].get_retrieval_kv_cache(
            query_feature=query_feature,
            target_device=self._memory_device,
            target_dtype=self.kv_cache1[0]["k"].dtype,
            exclude_frame_indices=self.context_budget.retrieval_exclusions(current_frame_idx),
            return_info=return_info,
            include_entry_metadata=True,
        )

    @staticmethod
    def _merge_retrieval_kv_cache_by_sample(per_sample_kv, batch_size):
        """Keep each sample's block IDs and lengths, including empty results."""
        if len(per_sample_kv) != batch_size:
            raise ValueError("Expected one retrieval result per batch item")
        first = next((cache for cache in per_sample_kv if cache is not None), None)
        if first is None:
            return None
        merged = []
        for layer in range(len(first)):
            rows = [cache[layer] if cache is not None else {} for cache in per_sample_kv]
            merged.append({
                "per_sample_k": [row.get("k") for row in rows],
                "per_sample_v": [row.get("v") for row in rows],
                "per_sample_entry_seq_lens": [row.get("entry_seq_lens", []) for row in rows],
                "per_sample_entry_frame_indices": [row.get("entry_frame_indices", []) for row in rows],
            })
        return merged

    def _retrieve_previous_block(self, current_start_frame):
        """The last generated block is the only query, including across chunks."""
        if self._previous_block_feature is None:
            return None
        caches = [
            self._retrieve_kv_cache(feature, current_start_frame, sample_idx)
            for sample_idx, feature in enumerate(self._previous_block_feature)
        ]
        return self._merge_retrieval_kv_cache_by_sample(caches, len(self.memory_bank))

    def _decode_latent_frame(self, latent, frame_idx):
        pixels = self._pe_decode_stream.decode(latent, start_frame=frame_idx)
        return (pixels * 0.5 + 0.5).clamp(0, 1)

    def _encode_block_features(self, decoded_frames):
        return self.memory_encoder.encode_frames(frames=decoded_frames, normalize=True)

    def _store_block_in_memory(self, block_start_frame, num_frames, feature, kv_cache,
                               sample_idx, latent=None):
        bank = self.memory_bank[sample_idx]
        bank.make_room_for_entry()
        # Slice the batch first. The rolling KV pointers are shared scalars.
        sample_cache = [
            {key: value[sample_idx:sample_idx + 1] if key in ("k", "v") else value
             for key, value in layer.items()}
            for layer in kv_cache
        ]
        block_cache = extract_kv_cache_for_frame(
            sample_cache, frame_idx=block_start_frame,
            frame_seq_length=self.frame_seq_length, num_frames_to_extract=num_frames,
        )
        bank.add_entry(
            frame_idx=block_start_frame, feature=feature, kv_cache=block_cache,
            latent=latent[sample_idx:sample_idx + 1] if latent is not None else None,
        )

    @torch.no_grad()
    def _record_block(self, latent, current_start_frame):
        """Advance causal decoding exactly once, after a block's clean KV refresh."""
        latent = latent.detach()
        pixels = self._decode_latent_frame(latent, current_start_frame)
        if self.memory_bank is not None:
            features = self._encode_block_features(pixels).detach()
            for i, bank in enumerate(self.memory_bank):
                if len(bank) and bank.check_similarity(features[i]) > self.memory_dedup_threshold:
                    continue
                self._store_block_in_memory(
                    current_start_frame, latent.shape[1], features[i], self.kv_cache1, i, latent,
                )
            # A duplicate still supplies the query for the next generation step.
            self._previous_block_feature = features
        return pixels

    def _denoise_block(self, noisy_input, conditional_dict, current_start_frame,
                       *, exit_step=None, requires_grad=False):
        """Use one retrieval for all steps and clean, retrieval-free KV refresh.

        Long tuning exits at a sampled denoising step. Only that prediction
        carries gradients. Inference runs the whole schedule.
        """
        if exit_step is None:
            exit_step = len(self.denoising_step_list) - 1
        retrieval = self._retrieve_previous_block(current_start_frame)
        inputs = dict(
            conditional_dict=conditional_dict,
            kv_cache=self.kv_cache1,
            crossattn_cache=self.crossattn_cache,
            current_start=current_start_frame * self.frame_seq_length,
            local_attn_size=self.context_budget.total_frames,
        )
        ones = torch.ones(noisy_input.shape[:2], dtype=torch.long, device=noisy_input.device)
        for index in range(exit_step + 1):
            timestep = ones * self.denoising_step_list[index]
            with torch.set_grad_enabled(requires_grad and index == exit_step):
                _, prediction = self.generator(
                    noisy_image_or_video=noisy_input, timestep=timestep,
                    retrieval_kv_cache=retrieval, **inputs,
                )
            if index < exit_step:
                flat = prediction.flatten(0, 1)
                next_timestep = ones.flatten() * self.denoising_step_list[index + 1]
                noisy_input = self.scheduler.add_noise(
                    flat, torch.randn_like(flat), next_timestep,
                ).unflatten(0, prediction.shape[:2])

        with torch.no_grad():
            clean = prediction.detach()
            self.generator(noisy_image_or_video=clean, timestep=ones * self.context_noise, **inputs)
            # Wan records per-layer gate decisions. Drain them on every rank
            # so a long rollout cannot accumulate an unbounded trace.
            summarize = getattr(getattr(self.generator, "model", None), "get_gate_stats_summary", None)
            if summarize is not None:
                summarize()
            if current_start_frame < self.context_budget.fixed_sink_frames:
                self._sink_latents[current_start_frame] = clean
            else:
                self._recent_latents.append((current_start_frame, clean))
        return prediction

    @torch.no_grad()
    def _recache_memory_bank_for_new_prompt(self, new_conditional_dict, dummy_latent=None):
        """Refresh stored KV at its original RoPE position without touching PE."""
        if self.memory_bank is None:
            return 0, 0
        entries = [(i, entry) for i, bank in enumerate(self.memory_bank) for entry in bank.entries]
        count = len(entries)
        # Dedup decisions differ by rank. FSDP requires the same number of
        # forwards everywhere, so pad the shorter replay lists with dummy KV.
        steps = count
        if dist.is_initialized():
            maximum = torch.tensor([count], device=self._memory_device, dtype=torch.long)
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
            steps = maximum.item()
        self._last_memory_recache_aligned_steps = steps
        for index in range(steps):
            sample, entry = entries[index] if index < count else (0, None)
            if entry is None:
                if dummy_latent is None:
                    raise RuntimeError("A replay block is required to align FSDP forwards")
                latent = dummy_latent[:1, -self.num_frame_per_block:]
                start = 0
            else:
                latent = entry.latent
                start = entry.frame_idx
            tokens = latent.shape[1] * self.frame_seq_length
            # Temporary caches belong to one historical block, never to the
            # current rollout. The absolute start preserves its original RoPE.
            temporary = [
                dict(k=torch.zeros_like(cache["k"][:1, :tokens]),
                     v=torch.zeros_like(cache["v"][:1, :tokens]),
                     global_end_index=torch.full_like(cache["global_end_index"], start * self.frame_seq_length),
                     local_end_index=torch.zeros_like(cache["local_end_index"]),
                     context_sink_disabled=True)
                for cache in self.kv_cache1
            ]
            cross = [
                dict(k=torch.zeros_like(cache["k"][:1]), v=torch.zeros_like(cache["v"][:1]), is_init=False)
                for cache in self.crossattn_cache
            ]
            condition = {
                key: value[sample:sample + 1] if torch.is_tensor(value) and value.ndim and value.shape[0] > 1 else value
                for key, value in new_conditional_dict.items()
            }
            self.generator(
                noisy_image_or_video=latent, conditional_dict=condition,
                timestep=torch.full(latent.shape[:2], self.context_noise, dtype=torch.long, device=latent.device),
                kv_cache=temporary, crossattn_cache=cross, current_start=start * self.frame_seq_length,
                sink_recache_after_switch=True, local_attn_size=latent.shape[1],
            )
            if entry is not None:
                entry.kv_cache = self.memory_bank[sample].copy_kv_cache(temporary, valid_tokens=tokens)
        return count, count

    def _clear_cross_attention(self):
        for cache in self.crossattn_cache:
            cache["k"].zero_()
            cache["v"].zero_()
            cache["is_init"] = False

    @torch.no_grad()
    def _recache_budget_context(self, current_start_frame, conditional_dict):
        """Rebuild just the retained prefix and recent tail in chronological order."""
        budget = self.context_budget
        frame_tokens = self.frame_seq_length
        keep = min(current_start_frame, budget.fixed_sink_frames) if self.global_sink else 0
        for cache in self.kv_cache1:
            cache["k"][:, keep * frame_tokens:].zero_()
            cache["v"][:, keep * frame_tokens:].zero_()
            cache["global_end_index"].fill_(keep * frame_tokens)
            cache["local_end_index"].fill_(keep * frame_tokens)
        self._clear_cross_attention()
        replay = [] if keep else list(self._sink_latents.items())
        replay.extend(self._recent_latents)
        for start, latent in replay:
            for cache in self.kv_cache1:
                # Skip evicted middle frames without inventing any local tokens.
                cache["global_end_index"].fill_(start * frame_tokens)
            self.generator(
                noisy_image_or_video=latent, conditional_dict=conditional_dict,
                timestep=torch.full(latent.shape[:2], self.context_noise, dtype=torch.long, device=latent.device),
                kv_cache=self.kv_cache1, crossattn_cache=self.crossattn_cache,
                current_start=start * frame_tokens, local_attn_size=budget.total_frames,
            )
        self._clear_cross_attention()

    def _switch_prompt(self, current_start_frame, conditional_dict):
        if not current_start_frame:
            return
        dummy = self._recent_latents[-1][1] if self._recent_latents else None
        self._recache_memory_bank_for_new_prompt(conditional_dict, dummy_latent=dummy)
        self._recache_budget_context(current_start_frame, conditional_dict)
