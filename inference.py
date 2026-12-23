# SPDX-License-Identifier: Apache-2.0
"""Single-prompt or prompt-switching DySink inference with streamed MP4 output."""

import argparse
import json
import os
from pathlib import Path

from utils.config import load_config
from utils.context_budget import ContextBudget
from utils.inference_length import resolve_video_length


def read_prompts(path, switches):
    """Keep global row indices stable, including when assigning work across GPUs."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    if not lines:
        raise ValueError(f"Empty prompt file: {path}")
    rows = []
    for number, line in enumerate(lines, start=1):
        if switches:
            try:
                segments = json.loads(line)["prompts"]
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"{path}:{number}: expected a JSON object with prompts") from error
        else:
            segments = [line]
        if (not isinstance(segments, list) or len(segments) != len(switches) + 1
                or any(not isinstance(s, str) or not s.strip() for s in segments)):
            raise ValueError(f"{path}:{number}: expected {len(switches) + 1} nonempty prompts")
        rows.append([segment.strip() for segment in segments])
    return rows


def build_pipeline(cfg, device, *, interactive=False, is_main_process=True):
    """Load one inference replica for generation or an alignment check."""
    import torch
    from pipeline import DySinkInferencePipeline, DySinkInteractivePipeline
    from utils.dysink_checkpoint import load_dysink_weights
    from utils.memory import DynamicSwapInstaller

    for name in ("generator_ckpt", "lora_ckpt", "memory_encoder_pe_checkpoint"):
        if cfg.get(name) and not Path(cfg[name]).is_file():
            raise FileNotFoundError(f"Missing {name}: {cfg[name]}. See the README for checkpoint layout.")
    with torch.no_grad():
        cls = DySinkInteractivePipeline if interactive else DySinkInferencePipeline
        pipe = cls(cfg, device=device)
        load_dysink_weights(pipe, cfg, is_main_process=is_main_process)
        pipe.eval().to(dtype=torch.bfloat16)
        if cfg.low_memory:
            DynamicSwapInstaller.install_model(pipe.text_encoder, device=device)
        else:
            pipe.text_encoder.to(device)
        pipe.generator.to(device)
        pipe.vae.to(device)
    return pipe


def generate(cfg, rows, switches, target, fps):
    import torch
    from utils.misc import set_seed

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if rank >= len(rows):
        return
    if not torch.cuda.is_available():
        raise RuntimeError("DySink inference requires a CUDA GPU.")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    set_seed(cfg.seed + rank)
    from utils.memory_bank_stats import make_video_records, write_memory_bank_report
    from utils.video_output import VideoOutput

    out = Path(cfg.output_folder)
    out.mkdir(parents=True, exist_ok=True)
    # Independent prompt shards need no collectives. An uneven last shard
    # must never force a prompt-switch replay on an unrelated rank.
    with torch.no_grad():
        pipe = build_pipeline(cfg, device, interactive=bool(switches), is_main_process=rank == 0)
        records = []
        for i in range(rank, len(rows), world):
            condition = (dict(text_prompts_list=[[p] for p in rows[i]], switch_frame_indices=switches)
                         if switches else dict(text_prompts=rows[i]))
            for sample in range(cfg.num_samples):
                filename = out / f"prompt_{i:06d}_s{sample:02d}.mp4"
                noise = torch.randn((1, cfg.num_output_frames, 16, 60, 104),
                                    device=device, dtype=torch.bfloat16)
                with VideoOutput(filename, fps=fps, max_frames=target) as writer:
                    pipe.inference(noise=noise, low_memory=cfg.low_memory,
                                   video_callback=lambda pixels: writer.write(pixels[0]), **condition)
                records.extend(make_video_records(
                    pipe.last_memory_bank_stats, [filename], prompt_index=i, sample_start=sample, rank=rank,
                ))
                print(f"[rank {rank}] Saved {filename}", flush=True)
    report_dir = out if world == 1 else out / "stats" / f"rank_{rank}"
    write_memory_bank_report(records, report_dir, metadata={
        "output_frames": target, "fps": fps, "seed": cfg.seed + rank, "world_size": world,
        "switch_frame_indices": switches, "memory_bank_max_blocks": pipe.memory_max_entries,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--config_path", default="configs/inference.yaml")
    parser.add_argument("--data-path")
    parser.add_argument("--output-folder")
    parser.add_argument("--duration-seconds", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--max-prompts", type=int)
    parser.add_argument("--switch-frame-indices", type=int, nargs="+", help="Latent-frame offsets")
    parser.add_argument("--dry-run", action="store_true", help="Validate the plan without weights or a GPU")
    args = parser.parse_args()
    cfg = load_config(args.config)
    for name in ("duration_seconds", "data_path", "output_folder", "seed", "num_samples",
                 "switch_frame_indices"):
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    budget = ContextBudget.from_config(cfg)
    if budget is None:
        parser.error("Missing context. Inherit configs/common.yaml.")
    frames, target, fps = resolve_video_length(cfg)
    cfg.num_output_frames = frames
    if cfg.num_samples <= 0 or (args.max_prompts is not None and args.max_prompts <= 0):
        parser.error("--num-samples and --max-prompts must be positive")
    switches = list(cfg.get("switch_frame_indices", []))
    if (any(not isinstance(p, int) or p % budget.block_frames for p in switches)
            or any(a >= b for a, b in zip([0] + switches, switches + [frames]))):
        parser.error("Switches must increase and fall on internal latent block boundaries.")
    rows = read_prompts(cfg.data_path, switches)[:args.max_prompts]
    print(f"[DySink] {len(rows)} prompts x {cfg.num_samples} samples, {frames} latents "
          f"-> {target} frames at {fps} fps. Output {cfg.output_folder}")
    print(budget.describe())
    if not args.dry_run:
        generate(cfg, rows, switches, target, fps)


if __name__ == "__main__":
    main()
