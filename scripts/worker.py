"""Bind the local GPU before importing a DySink application entry point."""

import os
from pathlib import Path
import runpy
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise ValueError("A Python entry point is required")
    entry = Path(argv[0]).resolve()
    if not entry.is_file():
        raise FileNotFoundError(entry)

    import torch

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    # Match direct `python /path/to/entry.py` import and argv behavior.
    sys.path.insert(0, str(entry.parent))
    sys.argv = [str(entry), *argv[1:]]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
