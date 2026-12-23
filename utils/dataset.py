# Adapted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
"""Line-aligned text prompts for long tuning."""

from pathlib import Path
from torch.utils.data import Dataset


def _read(path):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise ValueError(f"Provide one nonempty prompt per line: {path}")
    return [line.strip() for line in lines]


class TwoTextDataset(Dataset):
    def __init__(self, prompt_path, switch_prompt_path):
        self.prompt_list = _read(prompt_path)
        self.switch_prompt_list = _read(switch_prompt_path)
        if len(self.prompt_list) != len(self.switch_prompt_list):
            raise ValueError("Training prompt files must have the same number of lines")

    def __len__(self):
        return len(self.prompt_list)

    def __getitem__(self, idx):
        return {"idx": idx, "prompts": self.prompt_list[idx],
                "switch_prompts": self.switch_prompt_list[idx]}
