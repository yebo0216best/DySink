"""DySink block memory: visual retrieval and stored attention KV caches."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class MemoryEntry:
    """A generated block's visual feature, attention cache, and latent frames."""

    frame_idx: int  # Absolute index of the first latent frame in the block.
    feature: torch.Tensor  # Normalized [feature_dim] vector on CPU.
    kv_cache: List[Dict[str, torch.Tensor]]  # Stored on the bank's device.
    latent: Optional[torch.Tensor] = None  # Same device; used for prompt-switch recache.


class MemoryBank:
    """Store block features and retrieve historical KV caches by cosine similarity.

    Each feature represents the PE embeddings averaged over a causally decoded
    block. DySink queries the bank with the immediate predecessor,
    including when that block was skipped during deduplication.

    ``device`` selects storage for KV tensors and recache latents. The small
    visual feature vectors stay on CPU to preserve retrieval/dedup numerics.
    """

    def __init__(
        self,
        feature_dim: int = 1024,
        top_k: int = 3,
        max_entries: Optional[int] = None,
        device: torch.device = torch.device("cpu"),
    ):
        if max_entries is not None and (
            isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries <= 0
        ):
            raise ValueError("max_entries must be a positive integer or None")
        self.feature_dim = feature_dim
        self.top_k = top_k
        self.max_entries = max_entries
        self.device = torch.device(device)
        self.entries: List[MemoryEntry] = []
        self.feature_matrix: Optional[torch.Tensor] = None
        # Lifetime admissions for this video, including blocks later evicted by FIFO.
        self.total_admitted_blocks: int = 0

    @staticmethod
    def _to_1d_feature(feature: torch.Tensor) -> torch.Tensor:
        """Reduce any leading dimensions, then normalize a CPU float32 vector."""
        feature_cpu = feature.detach().cpu().float()
        if feature_cpu.dim() == 1:
            return F.normalize(feature_cpu, dim=-1)
        if feature_cpu.dim() == 2:
            if feature_cpu.size(0) == 1:
                feature_cpu = feature_cpu.squeeze(0)
            else:
                feature_cpu = feature_cpu.mean(dim=0)
            return F.normalize(feature_cpu, dim=-1)
        feature_cpu = feature_cpu.view(-1, feature_cpu.shape[-1]).mean(dim=0)
        return F.normalize(feature_cpu, dim=-1)

    def clear(self):
        """Discard the current video's entries and reset its admission count."""
        self.entries = []
        self.feature_matrix = None
        self.total_admitted_blocks = 0

    def make_room_for_entry(self):
        """Evict the oldest admitted block before allocating its replacement.

        Call only after deduplication accepts a new block. Retrieval never
        changes insertion order. Repeated calls before add_entry are harmless.
        """
        if self.max_entries is None:
            return
        while len(self.entries) >= self.max_entries:
            del self.entries[0]
            self.feature_matrix = self.feature_matrix[1:]

    def copy_kv_cache(self, kv_cache, valid_tokens=None):
        """Take an independent snapshot on this bank's storage device.

        Both ordinary writes and prompt-switch recaching use this policy.
        Detaching and cloning prevents later rolling-cache updates from
        corrupting historical entries, even when source and storage share GPU.
        """
        copied = []
        for block_cache in kv_cache:
            block_copy = {}
            for key, value in block_cache.items():
                if isinstance(value, torch.Tensor):
                    if valid_tokens is not None and key in ("k", "v"):
                        value = value[:, :valid_tokens]
                    block_copy[key] = value.detach().to(device=self.device, copy=True)
                else:
                    block_copy[key] = value
            copied.append(block_copy)
        return copied

    def add_entry(
        self,
        frame_idx: int,
        feature: torch.Tensor,
        kv_cache: List[Dict[str, torch.Tensor]],
        latent: Optional[torch.Tensor] = None,
    ):
        """Store detached KV/latent snapshots on the configured device."""
        feature_cpu = self._to_1d_feature(feature)
        self.make_room_for_entry()
        stored_latent = (
            latent.detach().to(device=self.device, copy=True) if latent is not None else None
        )
        stored_kv = self.copy_kv_cache(kv_cache)

        self.entries.append(MemoryEntry(
            frame_idx=frame_idx,
            feature=feature_cpu,
            kv_cache=stored_kv,
            latent=stored_latent,
        ))
        if self.feature_matrix is None:
            self.feature_matrix = feature_cpu.unsqueeze(0)
        else:
            self.feature_matrix = torch.cat([
                self.feature_matrix, feature_cpu.unsqueeze(0)
            ], dim=0)
        self.total_admitted_blocks += 1

    def _build_exclusion_mask(
        self, exclude_frame_indices: Optional[List[int]]
    ) -> Optional[torch.Tensor]:
        if exclude_frame_indices is None:
            return None
        mask = torch.ones(len(self.entries), dtype=torch.bool)
        for idx in exclude_frame_indices:
            for i, entry in enumerate(self.entries):
                if entry.frame_idx == idx:
                    mask[i] = False
        return mask

    def _compute_similarities(
        self,
        query_features: List[torch.Tensor],
        exclude_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Average the cosine scores of individually normalized queries."""
        all_sims = []
        for feature in query_features:
            query_cpu = self._to_1d_feature(feature)
            all_sims.append(torch.matmul(self.feature_matrix, query_cpu))
        similarities = torch.stack(all_sims, dim=0).mean(dim=0)
        if exclude_mask is not None:
            similarities = similarities.masked_fill(~exclude_mask, float("-inf"))
        return similarities

    def retrieve(
        self,
        query_feature: torch.Tensor,
        exclude_frame_indices: Optional[List[int]] = None,
        query_features: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[List[MemoryEntry], torch.Tensor]:
        """Return the top-k eligible entries and scores in descending score order.

        When supplied, query_features takes precedence over query_feature.
        Exclusions identify entries by their absolute starting latent frame.
        """
        if len(self.entries) == 0:
            return [], torch.tensor([])

        queries = query_features if query_features is not None else [query_feature]
        exclude_mask = self._build_exclusion_mask(exclude_frame_indices)
        similarities = self._compute_similarities(queries, exclude_mask)
        valid_mask = torch.isfinite(similarities)
        k = min(self.top_k, valid_mask.sum().item())
        if k == 0:
            return [], torch.tensor([])

        top_k_values, top_k_indices = torch.topk(similarities, k)
        valid_results = torch.isfinite(top_k_values)
        top_k_values = top_k_values[valid_results]
        top_k_indices = top_k_indices[valid_results]
        retrieved_entries = [self.entries[idx.item()] for idx in top_k_indices]
        return retrieved_entries, top_k_values

    def get_retrieval_kv_cache(
        self,
        query_feature: torch.Tensor,
        target_device: torch.device,
        target_dtype: torch.dtype,
        exclude_frame_indices: Optional[List[int]] = None,
        return_info: bool = False,
        query_features: Optional[List[torch.Tensor]] = None,
        include_entry_metadata: bool = False,
    ):
        """Concatenate retrieved KV caches in ascending temporal order.

        With return_info=True, also return frame indices and visual scores in
        similarity ranking order: (cache, frame_indices, scores). Each cache
        layer records the temporal order and lengths of its constituent entries
        when multiple entries are selected, for the dynamic-sink anomaly gate.
        """
        retrieved_entries, similarities = self.retrieve(
            query_feature, exclude_frame_indices, query_features=query_features
        )
        if len(retrieved_entries) == 0:
            return (None, [], []) if return_info else None

        entries_sorted = sorted(retrieved_entries, key=lambda entry: entry.frame_idx)
        entry_frame_indices = [entry.frame_idx for entry in entries_sorted]
        num_blocks = len(entries_sorted[0].kv_cache)
        retrieval_kv_cache = []
        for block_idx in range(num_blocks):
            k_parts, v_parts = [], []
            entry_seq_lens = []
            meta = {}
            for entry in entries_sorted:
                for key, value in entry.kv_cache[block_idx].items():
                    if key == "k":
                        k_parts.append(value.to(device=target_device, dtype=target_dtype))
                        entry_seq_lens.append(value.shape[1])
                    elif key == "v":
                        v_parts.append(value.to(device=target_device, dtype=target_dtype))
                    elif key not in meta:
                        meta[key] = (
                            value.to(device=target_device, dtype=target_dtype)
                            if isinstance(value, torch.Tensor) else value
                        )

            merged_block: Dict[str, Any] = dict(meta)
            if k_parts:
                merged_block["k"] = torch.cat(k_parts, dim=1)
            if v_parts:
                merged_block["v"] = torch.cat(v_parts, dim=1)
            # Budgeted inference also needs single-entry identity. Keep the
            # historical default schema for legacy training callers.
            if include_entry_metadata or len(entry_seq_lens) > 1:
                merged_block["entry_seq_lens"] = entry_seq_lens
                merged_block["entry_frame_indices"] = entry_frame_indices
            retrieval_kv_cache.append(merged_block)

        if return_info:
            return (
                retrieval_kv_cache,
                [entry.frame_idx for entry in retrieved_entries],
                similarities.tolist(),
            )
        return retrieval_kv_cache

    def __len__(self) -> int:
        return len(self.entries)

    def check_similarity(self, query_feature: torch.Tensor) -> float:
        """Return the maximum visual similarity, floored at zero, for deduplication."""
        query_cpu = self._to_1d_feature(query_feature)
        if len(self.entries) == 0 or self.feature_matrix is None:
            return 0.0
        similarities = torch.matmul(self.feature_matrix, query_cpu)
        return max(0.0, similarities.max().item())


def extract_kv_cache_for_frame(
    full_kv_cache: List[Dict[str, torch.Tensor]],
    frame_idx: int,
    frame_seq_length: int = 1560,
    num_frames_to_extract: int = 1,
    local_end_index: Optional[int] = None,
) -> List[Dict[str, torch.Tensor]]:
    """Copy a generated block's KV entries from a full or rolling cache.

    For rolling caches, local_end_index marks the end of the newly generated
    block. Without it, use absolute frame_idx * frame_seq_length indexing.
    """
    if local_end_index is None and len(full_kv_cache) > 0:
        local_end_index = full_kv_cache[0].get("local_end_index", None)
        if local_end_index is not None and hasattr(local_end_index, "item"):
            local_end_index = local_end_index.item()

    if local_end_index is not None:
        end_idx = local_end_index
        start_idx = max(0, end_idx - num_frames_to_extract * frame_seq_length)
    else:
        start_idx = frame_idx * frame_seq_length
        end_idx = start_idx + num_frames_to_extract * frame_seq_length

    extracted_cache = []
    for block_cache in full_kv_cache:
        block_extracted = {}
        for key, value in block_cache.items():
            if key in ("k", "v"):
                actual_end = min(end_idx, value.shape[1])
                actual_start = min(start_idx, actual_end)
                if actual_end > actual_start:
                    block_extracted[key] = value[:, actual_start:actual_end].clone()
                else:
                    block_extracted[key] = value[:, :0].clone()
            else:
                block_extracted[key] = value
        extracted_cache.append(block_extracted)
    return extracted_cache
