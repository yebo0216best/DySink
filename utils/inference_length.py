"""Convert wall-clock duration to block-aligned Wan latents and exact frames."""

import math


def resolve_video_length(config):
    fps = int(getattr(config, "output_fps", 16))
    block = int(config.num_frame_per_block)
    if fps <= 0 or block <= 0:
        raise ValueError("output_fps and num_frame_per_block must be positive")
    duration = getattr(config, "duration_seconds", None)
    if duration is not None:
        frames = float(duration) * fps
        if not math.isfinite(frames) or frames <= 0 or not math.isclose(frames, round(frames)):
            raise ValueError("duration_seconds * output_fps must be a positive whole frame count")
        target_frames = round(frames)
        # Wan decodes N latents into 4*N-3 pixels; generate complete blocks.
        latent_frames = math.ceil((target_frames + 3) / (4 * block)) * block
    else:
        latent_frames = int(config.num_output_frames)
        target_frames = 4 * latent_frames - 3
    if latent_frames <= 0 or latent_frames % block:
        raise ValueError("num_output_frames must be positive and divisible by num_frame_per_block")
    return latent_frames, target_frames, fps
