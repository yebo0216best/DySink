"""Public presets and worker layout. No CUDA or checkpoints required."""

import os
from pathlib import Path
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf

from inference import read_prompts
from scripts.launch import build_launch, parse_args
from utils.config import load_config
from utils.context_budget import prepare_inference_context
from utils.dataset import TwoTextDataset
from utils.inference_length import resolve_video_length

ROOT = Path(__file__).resolve().parents[1]


def preset(name):
    return load_config(ROOT / "configs" / f"{name}.yaml")


class PublicPresets(unittest.TestCase):
    def test_same_generator_and_retrieval_settings(self):
        common = OmegaConf.to_container(preset("common"), resolve=True)
        for name in ("inference", "interactive", "long_tuning"):
            cfg = preset(name)
            resolved = OmegaConf.to_container(cfg, resolve=True)
            for key, value in common.items():
                if key == "adapter":
                    for k, v in value.items():
                        self.assertEqual(resolved[key][k], v)
                else:
                    self.assertEqual(resolved[key], value)
            runtime, budget = prepare_inference_context(cfg)
            self.assertEqual((budget.local_frames, budget.retrieval_blocks), (6, 2))
            self.assertEqual(runtime.model_kwargs.local_attn_size, 12)
            self.assertEqual(runtime.model_kwargs.sink_size, 0)
            self.assertEqual(runtime.model_kwargs.sink_anomaly_gate_feature_mode, "all")
            self.assertEqual(runtime.model_kwargs.sink_anomaly_threshold, 0.8)
            self.assertEqual(runtime.memory_dedup_threshold, 0.96)
            self.assertEqual(runtime.memory_max_entries, 20)
            self.assertTrue(budget.use_backfill)
            self.assertNotIn("local_attn_size", cfg.model_kwargs)
        self.assertIsNone(preset("long_tuning").lora_ckpt)

    def test_old_window_fields_cannot_override_budget(self):
        cfg = preset("long_tuning")
        cfg.model_kwargs.local_attn_size = 9
        with self.assertRaises(ValueError):
            prepare_inference_context(cfg)

    def test_durations_and_prompt_formats(self):
        cfg = preset("inference")
        for seconds, latents in [(5, 21), (50, 201), (75, 303), (100, 402)]:
            cfg.duration_seconds = seconds
            self.assertEqual(resolve_video_length(cfg), (latents, seconds * 16, 16))
        single = read_prompts(ROOT / cfg.data_path, [])
        interactive = preset("interactive")
        prompts = read_prompts(ROOT / interactive.data_path, interactive.switch_frame_indices)
        train = preset("long_tuning")
        dataset = TwoTextDataset(ROOT / train.data_path, ROOT / train.switch_prompt_path)
        self.assertEqual(len(single), len(dataset))
        self.assertEqual(prompts[0], [dataset[0]["prompts"], dataset[0]["switch_prompts"]])
        self.assertTrue(all(s % train.num_frame_per_block == 0 for s in train.switch_choices))

    def test_torchrun_single_and_multi_node(self):
        with patch.dict(os.environ, {}, clear=True):
            args, extra = parse_args(["inference", "--nproc-per-node", "4"])
            command, _ = build_launch(args, extra, 4)
            self.assertIn("--nproc_per_node=4", command)
            self.assertIn("--standalone", command)
            with self.assertRaises(ValueError):
                build_launch(args, extra, 1)
        with patch.dict(os.environ, dict(MLP_WORKER_NUM="4", MLP_WORKER_GPU="8",
                                       MLP_WORKER_0_HOST="worker-0", MLP_ROLE_INDEX="2"), clear=True):
            args, extra = parse_args(["train", "--", "--no-visualize"])
            command, _ = build_launch(args, extra, 8)
            for flag in ("--nproc_per_node=8", "--nnodes=4", "--node_rank=2",
                         "--master_addr=worker-0", "--no-visualize"):
                self.assertIn(flag, command)
            self.assertIn(str(ROOT / "configs/long_tuning.yaml"), command)
