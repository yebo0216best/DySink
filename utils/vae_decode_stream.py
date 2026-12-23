"""Isolated, sequential Wan VAE decoding for memory encoder inputs."""

import torch


class CausalVAEDecodeStream:
    """Keep causal decoder history without owning another copy of the VAE.

    Wan's ordinary encode/decode methods clear the model's caches. Training
    uses those methods between memory-encoding chunks, so PE must own its
    decoder state separately. Swap that state in only for cached_decode and
    restore the shared model's state afterwards, including on failure.

    Each sample has its own cache because WanVAEWrapper.cached_decode accepts
    batch size one. Samples must keep their order within a video. Calls must
    consume consecutive, non-overlapping latent blocks starting at frame zero;
    reset before a new video. Like the underlying VAE, calls are synchronous
    and must not run concurrently on the same model.
    """

    def __init__(self, vae):
        self.vae = vae
        self.reset()

    def reset(self):
        """Release this stream's history without touching the shared VAE."""
        self._sample_caches = None
        self._signature = None
        self._next_frame = 0

    @torch.no_grad()
    def decode(self, latent: torch.Tensor, start_frame: int) -> torch.Tensor:
        """Decode [B, T, C, H, W] latents to pixels in [-1, 1].

        The first block produces 4*T-3 pixel frames; subsequent blocks produce
        4*T. Supplying a gap or replaying a block is an error, rather than
        silently decoding with an unrelated history.
        """
        if latent.ndim != 5 or any(size <= 0 for size in latent.shape):
            raise ValueError("Expected non-empty latents with shape [B, T, C, H, W]")
        if start_frame != self._next_frame:
            raise ValueError(
                f"VAE stream expected latent frame {self._next_frame}, got {start_frame}; "
                "consume every block in order and reset before a new video"
            )

        batch_size, num_frames, channels, height, width = latent.shape
        signature = (batch_size, channels, height, width, latent.device, latent.dtype)
        if self._signature is not None and signature != self._signature:
            raise ValueError("VAE stream batch, latent shape, device or dtype changed; reset first")

        model = self.vae.model
        shared_feat_map, shared_conv_idx = model._feat_map, model._conv_idx
        next_caches = []
        outputs = []
        expected_frames = 4 * num_frames - (3 if start_frame == 0 else 0)
        try:
            for sample_idx in range(batch_size):
                # Wan replaces cache slots with new tensors, never modifies
                # the saved tensors in place. Copy the list so a failed call
                # cannot partially advance this stream's committed history.
                model._feat_map = (
                    [None] * len(shared_feat_map)
                    if self._sample_caches is None
                    else list(self._sample_caches[sample_idx])
                )
                model._conv_idx = [0]
                pixels = self.vae.decode_to_pixel(
                    latent[sample_idx:sample_idx + 1].detach(), use_cache=True
                )
                if pixels.ndim != 5 or pixels.shape[0] != 1 or pixels.shape[1] != expected_frames:
                    raise RuntimeError(
                        f"Causal VAE returned {tuple(pixels.shape)}; expected "
                        f"[1, {expected_frames}, C, H, W] at latent frame {start_frame}"
                    )
                outputs.append(pixels)
                next_caches.append(list(model._feat_map))
        finally:
            model._feat_map, model._conv_idx = shared_feat_map, shared_conv_idx

        output = torch.cat(outputs, dim=0)
        # Commit only after all samples decoded successfully.
        self._sample_caches = next_caches
        self._signature = signature
        self._next_frame += num_frames
        return output
