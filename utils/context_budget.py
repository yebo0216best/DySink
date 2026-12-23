"""One source of truth for inference and long tuning, in latent frames.

The active budget includes the current block. A GPU KV reserve and the FIFO
memory bank are storage, not extra attention context.
"""

from copy import deepcopy
from dataclasses import dataclass
from collections.abc import Mapping


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _set(obj, key, value):
    if isinstance(obj, Mapping):
        obj[key] = value
    else:
        setattr(obj, key, value)


def _integer(name, value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class ContextBudget:
    total_frames: int
    sink_frames: int
    use_retrieval: bool
    memory_bank_max_blocks: int
    block_frames: int
    use_backfill: bool = True

    def __post_init__(self):
        for name, minimum in (("total_frames", 1), ("sink_frames", 0),
                              ("memory_bank_max_blocks", 1),
                              ("block_frames", 1)):
            _integer(name, getattr(self, name), minimum)
        if not isinstance(self.use_retrieval, bool):
            raise ValueError("context.use_retrieval must be true or false")
        if not isinstance(self.use_backfill, bool):
            raise ValueError("context.use_backfill must be true or false")
        for name in ("total_frames", "sink_frames"):
            if getattr(self, name) % self.block_frames:
                raise ValueError(f"context.{name} must be divisible by num_frame_per_block={self.block_frames}")
        if self.local_frames < self.block_frames:
            raise ValueError("context.sink_frames + current block must fit total_frames")
        if self.memory_bank_max_blocks < self.retrieval_blocks:
            raise ValueError("context.memory_bank_max_blocks cannot be smaller than the retrieval block limit")

    @property
    def fixed_sink_frames(self):
        return 0 if self.use_retrieval else self.sink_frames

    @property
    def retrieval_frames(self):
        return self.sink_frames if self.use_retrieval else 0

    @property
    def retrieval_blocks(self):
        return self.retrieval_frames // self.block_frames

    @property
    def local_frames(self):
        """Nominal local capacity INCLUDING the current block, before gates."""
        return self.total_frames - self.sink_frames

    @property
    def local_history_frames(self):
        return self.local_frames - self.block_frames

    @property
    def rolling_cache_frames(self):
        """Reserve enough recent keys to replace rejected retrievals."""
        return self.fixed_sink_frames + self.total_frames

    def retrieval_exclusions(self, current_start_frame):
        """Exclude fixed sink and the largest history window after insertion.

        Retrieval is deliberately from older history outside the local reserve:
        backfilling after a per-layer gate can neither duplicate a retained
        retrieval nor reintroduce a rejected memory entry as local context.
        """
        _integer("current_start_frame", current_start_frame)
        start = max(0, current_start_frame - (self.total_frames - self.block_frames))
        return sorted(set(range(min(self.fixed_sink_frames, current_start_frame))) |
                      set(range(start, current_start_frame)))

    def describe(self):
        source = "retrieved" if self.use_retrieval else "fixed"
        backfill = "on (use recent history)" if self.use_backfill else "off (leave missing sink slots empty)"
        return (f"active <= {self.total_frames} latent frames = {source} sink <= {self.sink_frames} + "
                f"nominal local history {self.local_history_frames} + current {self.block_frames}; "
                f"backfill={backfill}; "
                f"KV reserve={self.rolling_cache_frames} frames, "
                f"GPU memory bank <= {self.memory_bank_max_blocks} blocks")

    @classmethod
    def from_config(cls, config):
        section = _get(config, "context")
        if section is None:
            return None
        allowed = {"total_frames", "sink_frames", "use_retrieval", "memory_bank_max_blocks", "use_backfill"}
        keys = set(section.keys()) if hasattr(section, "keys") else set(vars(section))
        if keys - allowed:
            raise ValueError(f"Unknown context settings: {sorted(keys - allowed)}")
        model_kwargs = _get(config, "model_kwargs", {})
        conflicts = [name for name in ("use_memory_retrieval", "memory_top_k", "memory_max_entries")
                     if _get(config, name) is not None]
        conflicts += [f"model_kwargs.{name}" for name in
                      ("local_attn_size", "sink_size", "context_budget_frames", "context_block_frames",
                       "context_local_frames")
                      if _get(model_kwargs, name) is not None]
        if conflicts:
            raise ValueError("Use context settings only; remove ambiguous legacy keys: " + ", ".join(conflicts))
        return cls(total_frames=_get(section, "total_frames", 12),
                   sink_frames=_get(section, "sink_frames", 0),
                   use_retrieval=_get(section, "use_retrieval", False),
                   use_backfill=_get(section, "use_backfill", True),
                   memory_bank_max_blocks=_get(section, "memory_bank_max_blocks", 20),
                   block_frames=_get(config, "num_frame_per_block", 3))


def prepare_inference_context(config):
    """Derive model internals on a COPY; saved/user YAML keeps one public schema."""
    budget = ContextBudget.from_config(config)
    if budget is None:
        raise ValueError("DySink requires a context section. Inherit configs/common.yaml.")
    runtime = deepcopy(config)
    model_kwargs = _get(runtime, "model_kwargs")
    if model_kwargs is None:
        model_kwargs = {}
        _set(runtime, "model_kwargs", model_kwargs)
        model_kwargs = _get(runtime, "model_kwargs")
    _set(model_kwargs, "local_attn_size", budget.total_frames)
    _set(model_kwargs, "sink_size", budget.fixed_sink_frames)
    _set(model_kwargs, "context_budget_frames", budget.total_frames)
    _set(model_kwargs, "context_block_frames", budget.block_frames)
    # A cap applies only to the final attention inputs, never to the KV reserve.
    # Dynamic sinks have sink_size=0 in Wan, so derive it from the public budget.
    if not budget.use_backfill:
        _set(model_kwargs, "context_local_frames", budget.local_frames)
    _set(runtime, "use_memory_retrieval", budget.retrieval_blocks > 0)
    _set(runtime, "memory_top_k", budget.retrieval_blocks)
    _set(runtime, "memory_max_entries", budget.memory_bank_max_blocks)
    return runtime, budget
