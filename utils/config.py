"""Load a YAML experiment as overrides of a shared configuration."""

from pathlib import Path

from omegaconf import OmegaConf


def load_config(path, _parents=()):
    """Resolve optional base_config relative to the YAML containing it."""
    path = Path(path).resolve()
    if path in _parents:
        raise ValueError(f"Circular base_config reference: {path}")
    config = OmegaConf.load(path)
    base_path = config.pop("base_config", None)
    if base_path is not None:
        base = load_config(path.parent / base_path, _parents + (path,))
        config = OmegaConf.merge(base, config)
    if not _parents and config.get("context") is not None:
        from utils.context_budget import ContextBudget
        ContextBudget.from_config(config)
    return config
