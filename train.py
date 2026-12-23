# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
"""Launch DySink long tuning under torchrun."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", "--config", "--config-path", default="configs/long_tuning.yaml")
    parser.add_argument("--logdir", default="logs/long_tuning", help="Checkpoint and preview directory")
    parser.add_argument("--no_save", "--no-save", action="store_true")
    parser.add_argument("--no_visualize", "--no-visualize", action="store_true")
    parser.add_argument("--no-auto-resume", action="store_true", help="Ignore adapters in the output directory")
    args = parser.parse_args()

    from utils.config import load_config

    config = load_config(args.config_path)
    config.logdir = str(Path(args.logdir).expanduser())
    config.no_save = args.no_save
    config.no_visualize = args.no_visualize
    config.auto_resume = not args.no_auto_resume and config.get("auto_resume", True)
    if "LOCAL_RANK" not in os.environ:
        parser.error("Launch long tuning with torchrun, including for a single GPU.")

    import torch
    import torch.distributed as dist

    # Bind the device before importing any modules that inspect the current GPU.
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    from trainer import ScoreDistillationTrainer

    try:
        ScoreDistillationTrainer(config).train()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
