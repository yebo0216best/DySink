"""Per-video memory-bank counts and an end-of-run, cross-rank report."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile


COUNT_FIELDS = (
    "total_admitted_blocks",
    "retained_blocks",
    "evicted_blocks",
    "dedup_skipped_blocks",
    "generated_blocks",
)


def make_video_records(
    batch_stats, output_paths, *, prompt_index, sample_start, rank,
    is_sampler_padding=False,
):
    """Attach identities to snapshots only after the corresponding videos save."""
    if batch_stats is None or len(batch_stats) != len(output_paths):
        raise ValueError("Memory-bank snapshots must match the saved video batch")
    records = []
    for local_index, (stats, output_path) in enumerate(zip(batch_stats, output_paths)):
        records.append({
            "prompt_index": int(prompt_index),
            "sample_index": int(sample_start + local_index),
            "rank": int(rank),
            "video_path": str(output_path),
            "is_sampler_padding": bool(is_sampler_padding),
            "retrieval_enabled": bool(stats["retrieval_enabled"]),
            **{field: int(stats[field]) for field in COUNT_FIELDS},
        })
    return records


def build_memory_bank_report(records, metadata=None):
    """Summarize final per-video counts, excluding DistributedSampler padding."""
    videos = [record for record in records if not record["is_sampler_padding"]]
    videos.sort(key=lambda record: (record["prompt_index"], record["sample_index"]))
    summary = {}
    for field in COUNT_FIELDS:
        values = [record[field] for record in videos]
        summary[field] = {
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "mean": sum(values) / len(values) if values else None,
        }
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "count_definition": (
            "total_admitted_blocks counts successful insertions after the actual "
            "deduplication decision; FIFO eviction never decreases it. It is not "
            "a rerun of deduplication against unlimited history. retained_blocks "
            "is the bank size just before end-of-video cleanup. Statistics are "
            "over successfully saved, non-padding videos in this invocation."
        ),
        "run": dict(metadata or {}),
        "num_videos": len(videos),
        "num_prompts": len({record["prompt_index"] for record in videos}),
        "excluded_padding_videos": len(records) - len(videos),
        "summary": summary,
        "videos": videos,
    }


def write_memory_bank_report(local_records, output_folder, metadata=None):
    """Gather all ranks once; global rank zero saves and prints the report."""
    import torch.distributed as dist

    if dist.is_initialized():
        rank = dist.get_rank()
        gathered = [None] * dist.get_world_size() if rank == 0 else None
        dist.gather_object(local_records, gathered, dst=0)
        if rank != 0:
            return None
        records = [record for rank_records in gathered for record in rank_records]
    else:
        records = local_records

    report = build_memory_bank_report(records, metadata)
    output_dir = Path(output_folder)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "memory_bank_stats.json"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_dir,
            prefix=".memory_bank_stats_", suffix=".tmp", delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temp_path, output_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()

    print(f"[MemoryBankStats] Completed videos={report['num_videos']}, "
          f"prompts={report['num_prompts']}, "
          f"excluded sampler padding={report['excluded_padding_videos']}", flush=True)
    labels = {
        "total_admitted_blocks": "Original cumulative admitted blocks (not capped)",
        "retained_blocks": "Retained blocks (after FIFO, before cleanup)",
    }
    for field, label in labels.items():
        values = report["summary"][field]
        if values["mean"] is None:
            print(f"[MemoryBankStats] {label}: no completed videos", flush=True)
        else:
            print(f"[MemoryBankStats] {label}: min={values['min']}, "
                  f"max={values['max']}, mean={values['mean']:.4f}", flush=True)
    print(f"[MemoryBankStats] Saved report to {output_path}", flush=True)
    return report
