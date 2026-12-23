"""Write generated video blocks without collecting a full video in memory."""

from contextlib import suppress
from fractions import Fraction
import os
from pathlib import Path
import tempfile

import av
import torch


class VideoOutput:
    """Encode sequential [T, C, H, W] float blocks in [0, 1] as one MP4.

    The destination is replaced only after successful encoding and, when
    supplied, an exact ``max_frames`` check. Extra frames in the final block
    are discarded. One writer belongs to one sample, with constant dimensions.
    """

    def __init__(self, path, fps=16, max_frames=None):
        self.path = Path(path)
        self.fps = Fraction(str(fps))
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if max_frames is not None and (
            isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames <= 0
        ):
            raise ValueError("max_frames must be a positive integer or None")
        self.max_frames = max_frames
        self.frames_written = 0
        self._container = None
        self._stream = None
        self._temporary_path = None
        self._shape = None
        self._entered = False

    def __enter__(self):
        if self._entered:
            raise RuntimeError("VideoOutput cannot be reused")
        self._entered = True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_path = tempfile.mkstemp(
            prefix=f".{self.path.stem}.", suffix=".mp4", dir=self.path.parent
        )
        os.close(fd)
        self._temporary_path = Path(temporary_path)
        try:
            self._container = av.open(str(self._temporary_path), mode="w", format="mp4")
        except BaseException:
            self._abort()
            raise
        return self

    def write(self, frames):
        """Append a block; return the number of frames actually written."""
        if self._container is None:
            raise RuntimeError("Use VideoOutput inside a with statement")
        if not isinstance(frames, torch.Tensor) or frames.ndim != 4:
            raise ValueError("Expected a tensor with shape [T, 3, H, W]")
        if frames.shape[1] != 3 or not frames.is_floating_point():
            raise ValueError("Expected three-channel floating-point frames in [0, 1]")
        height, width = frames.shape[2:]
        if min(height, width) <= 0 or height % 2 or width % 2:
            raise ValueError("H.264 yuv420p requires positive, even frame dimensions")
        if self._shape is not None and self._shape != (height, width):
            raise ValueError("Frame dimensions changed within a video")
        count = frames.shape[0]
        if self.max_frames is not None:
            count = min(count, self.max_frames - self.frames_written)
        if count == 0:
            return 0
        if self._stream is None:
            self._shape = (height, width)
            self._stream = self._container.add_stream("libx264", rate=self.fps)
            self._stream.width = width
            self._stream.height = height
            self._stream.pix_fmt = "yuv420p"
            self._stream.options = {"crf": "18"}

        # Only this block is converted or copied to CPU; no full-video buffer.
        pixels = (
            frames[:count].detach().clamp(0, 1).mul(255).to(torch.uint8)
            .permute(0, 2, 3, 1).contiguous().cpu().numpy()
        )
        for pixel_frame in pixels:
            frame = av.VideoFrame.from_ndarray(pixel_frame, format="rgb24")
            frame.pts = self.frames_written
            frame.time_base = 1 / self.fps
            for packet in self._stream.encode(frame):
                self._container.mux(packet)
            self.frames_written += 1
        return count

    def _abort(self):
        if self._container is not None:
            with suppress(Exception):
                self._container.close()
            self._container = None
        if self._temporary_path is not None:
            with suppress(FileNotFoundError):
                self._temporary_path.unlink()
            self._temporary_path = None

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            self._abort()
            return False
        try:
            if self.frames_written == 0:
                raise ValueError("Cannot finish an empty video")
            if self.max_frames is not None and self.frames_written != self.max_frames:
                raise ValueError(
                    f"Expected {self.max_frames} frames, wrote {self.frames_written}"
                )
            for packet in self._stream.encode(None):
                self._container.mux(packet)
            self._container.close()
            self._container = None
            os.replace(self._temporary_path, self.path)
            self._temporary_path = None
        except BaseException:
            self._abort()
            raise
        return False
