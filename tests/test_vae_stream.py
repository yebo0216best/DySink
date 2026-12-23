"""The PE decoder must see one continuous video, including across tuning chunks."""

from types import SimpleNamespace
import unittest

import torch

from utils.vae_decode_stream import CausalVAEDecodeStream
from utils.context_budget import ContextBudget


class TinyDecoder:
    """Emulate Wan's frame expansion and cache replacement on CPU."""

    def __init__(self):
        self.model = SimpleNamespace(_feat_map=[None], _conv_idx=[0])
        self.fail = False

    def decode_to_pixel(self, latent, use_cache=False):
        if not use_cache or latent.size(0) != 1:
            raise AssertionError("Expected one sample with cached decoding")
        frames = []
        for current in latent[0]:
            previous = self.model._feat_map[0]
            self.model._feat_map[0] = current.clone()
            self.model._conv_idx = [1]
            if self.fail:
                raise RuntimeError("Interrupted after a cache update")
            if previous is None:
                frames.append(current)
            else:
                frames.extend([current + previous * 0.25] * 4)
        return torch.stack(frames).unsqueeze(0)


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.vae = TinyDecoder()
        self.stream = CausalVAEDecodeStream(self.vae)
        self.latent = torch.arange(36, dtype=torch.float32).reshape(2, 6, 3, 1, 1)

    def test_split_decode_matches_single_pass_per_sample(self):
        reference = torch.cat([
            TinyDecoder().decode_to_pixel(sample, use_cache=True)
            for sample in self.latent.split(1)
        ])
        first = self.stream.decode(self.latent[:, :3], start_frame=0)
        # An unrelated call on the shared VAE replaces the model's cache.
        shared = [torch.full_like(self.latent[0, 0], -10)]
        self.vae.model._feat_map = shared
        second = self.stream.decode(self.latent[:, 3:], start_frame=3)
        self.assertIs(self.vae.model._feat_map, shared)
        self.assertEqual((first.size(1), second.size(1)), (9, 12))
        torch.testing.assert_close(torch.cat([first, second], dim=1), reference)

    def test_retry_and_reset_do_not_reuse_partial_history(self):
        first = self.stream.decode(self.latent[:, :3], start_frame=0)
        for invalid_start in (0, 4):
            with self.assertRaises(ValueError):
                self.stream.decode(self.latent[:, 3:], start_frame=invalid_start)
        shared = self.vae.model._feat_map
        self.vae.fail = True
        with self.assertRaisesRegex(RuntimeError, "Interrupted"):
            self.stream.decode(self.latent[:, 3:], start_frame=3)
        self.assertIs(self.vae.model._feat_map, shared)
        self.vae.fail = False
        second = self.stream.decode(self.latent[:, 3:], start_frame=3)
        torch.testing.assert_close(second[:, 0], self.latent[:, 3] + self.latent[:, 2] * 0.25)
        self.stream.reset()
        torch.testing.assert_close(self.stream.decode(self.latent[:, :3], start_frame=0), first)


class TinyGenerator(torch.nn.Module):
    """Trace denoising inputs and tag clean KV by prompt and absolute frame."""

    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.retrievals = {}

    def get_scheduler(self):
        return SimpleNamespace(timesteps=torch.arange(1000))

    def forward(self, noisy_image_or_video, conditional_dict, current_start, timestep,
                kv_cache, retrieval_kv_cache=None, **kwargs):
        if timestep[0, 0].item() == 0:
            if retrieval_kv_cache is not None:
                raise AssertionError("Clean refresh must not reuse retrieved keys")
            layer = kv_cache[0]
            layer["local_end_index"].fill_(3)
            layer["global_end_index"].fill_(current_start + 3)
            layer["k"][:, :3].fill_(conditional_dict["tag"] + current_start)
        else:
            keys = retrieval_kv_cache[0]["per_sample_k"] if retrieval_kv_cache else []
            self.retrievals[current_start] = [k[0, ::3, 0, 0].tolist() for k in keys]
        return None, noisy_image_or_video * self.scale


class RolloutTests(unittest.TestCase):
    def test_chunk_boundary_and_switch_match_interactive_inference(self):
        from pipeline import DySinkInteractivePipeline, DySinkTrainingPipeline

        args = SimpleNamespace(
            num_frame_per_block=3, denoising_step_list=[500], warp_denoising_step=False,
            model_kwargs=SimpleNamespace(), context=dict(
                total_frames=12, sink_frames=6, use_retrieval=True, memory_bank_max_blocks=20),
        )

        def condition(text_prompts):
            return {"tag": 100 if text_prompts[0] == "after" else 0}

        def encode_frames(frames, normalize):
            return torch.nn.functional.normalize(frames[:, -1, :, 0, 0] * 2 - 1, dim=-1)

        infer = DySinkInteractivePipeline(args, torch.device("cpu"), generator=TinyGenerator(),
                                         text_encoder=condition, vae=TinyDecoder())
        train = DySinkTrainingPipeline(
            generator=TinyGenerator(), vae=TinyDecoder(), scheduler=infer.scheduler,
            denoising_step_list=args.denoising_step_list, context_budget=ContextBudget.from_config(args),
        )
        for pipe in (infer, train):
            pipe.num_transformer_blocks = pipe.frame_seq_length = 1
            pipe.kv_cache_size = 12
            pipe._memory_encoder = SimpleNamespace(feature_dim=2, encode_frames=encode_frames)

        # Sample 0 revisits an earlier block at frame 15. Deduplication skips
        # the write but that block remains the query when the prompt changes.
        # The constant second sample admits just one entry throughout.
        blocks = torch.tensor([[1., 0], [0, 1], [-1, 0], [0, -1], [1, 0], [-1, 0], [0, 1]])
        noise = torch.stack([blocks, blocks[:1].expand_as(blocks)]).repeat_interleave(3, dim=1)
        noise = noise[..., None, None]
        before, after = ["before"] * 2, ["after"] * 2
        decoded = []
        infer.inference(noise, [before, after], [18], video_callback=decoded.append)
        self.assertEqual([chunk.size(1) for chunk in decoded], [9] + [12] * 6)

        train._initialize_kv_cache(2, noise.dtype, noise.device)
        train._initialize_crossattn_cache(2, noise.dtype, noise.device)
        train.generate_chunk_with_cache(noise[:, :18], condition(before), requires_grad=False)
        output, _, _ = train.generate_chunk_with_cache(
            noise[:, 18:], condition(before), current_start_frame=18, switch_frame_index=0,
            switch_conditional_dict=condition(after), requires_grad=True,
        )
        output.sum().backward()
        self.assertEqual(train.generator.scale.grad.item(), 6)
        self.assertEqual(train.generator.retrievals, infer.generator.retrievals)
        self.assertEqual(train.generator.retrievals[9], [])
        self.assertEqual(train.generator.retrievals[12], [[0], [0]])
        self.assertEqual(train.generator.retrievals[18], [[103, 106], [100]])
        self.assertEqual([len(bank) for bank in train.memory_bank], [4, 1])
