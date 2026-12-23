"""Perception Encoder features for DySink's visual block memory."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

class PEEncoder(nn.Module):
    """
    Memory Encoder using PE-Core VisionTransformer (visual-only, no text encoder).

    Uniformly samples up to three frames per block (including both endpoints),
    extracts per-frame visual features with lcm_pe, then mean-pools them into
    a single block-level feature.

    Available PE-Core models:
        PE-Core-B16-224: output_dim=1024, image_size=224
        PE-Core-S16-384: output_dim=512,  image_size=384
        PE-Core-L14-336: output_dim=1024, image_size=336
        PE-Core-T16-384: output_dim=512,  image_size=384

    Usage:
        encoder = PEEncoder(
            pe_config="PE-Core-B16-224",
            checkpoint_path="/path/to/PE-Core-B16-224/PE-Core-B16-224.pt"
        )

        # Encode video frames (visual-only)
        features = encoder.encode_frames(frames)  # [B, output_dim]
    """

    def __init__(
        self,
        pe_config: str = "PE-Core-B16-224",
        checkpoint_path: Optional[str] = None,
        device: torch.device = torch.device("cuda"),
        dtype: torch.dtype = torch.float32,
    ):
        """
        Initialize the PE-Core Memory Encoder.

        Args:
            pe_config: PE-Core model config name (e.g. "PE-Core-B16-224")
            checkpoint_path: Path to the PE-Core checkpoint file (.pt).
                            If None, loads from HuggingFace via fetch_pe_checkpoint.
            device: Device to run the encoder on
            dtype: Data type for computation
        """
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.pe_config_name = pe_config

        from lcm_pe.core.vision_encoder.pe import VisionTransformer
        from lcm_pe.core.vision_encoder.config import PE_VISION_CONFIG

        if pe_config not in PE_VISION_CONFIG:
            raise ValueError(
                f"Unknown PE-Core config '{pe_config}'. "
                f"Available: {list(PE_VISION_CONFIG.keys())}"
            )

        print(f"[PEEncoder] Loading {pe_config} model")
        if checkpoint_path:
            print(f"[PEEncoder] Checkpoint: {checkpoint_path}")

        self.model = VisionTransformer.from_config(
            pe_config,
            pretrained=True,
            checkpoint_path=checkpoint_path,
        )
        self.model.eval()
        self.model.to(device=device, dtype=dtype)

        # Cache model properties
        self.image_size = self.model.image_size
        self._feature_dim = self.model.output_dim

        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False

        print(f"[PEEncoder] Loaded successfully: "
              f"image_size={self.image_size}, output_dim={self._feature_dim}")

    @property
    def feature_dim(self) -> int:
        """Get the feature dimension of the model."""
        return self._feature_dim

    @torch.no_grad()
    def encode_frames(
        self,
        frames: torch.Tensor,
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Encode up to three uniformly sampled frames and return their mean feature.

        Sampling spans the first and last frame, with fractional indices rounded
        down. Blocks with at most three frames use every frame without repetition.

        Args:
            frames: Input frames, shape [num_frames, C, H, W] or [B, num_frames, C, H, W]
                   Values should be in range [0, 1]
            normalize: Whether to L2 normalize the output features

        Returns:
            Mean sampled-frame feature, shape [feature_dim] or [B, feature_dim]
        """
        if frames.dim() == 4:
            # [num_frames, C, H, W] -> [1, num_frames, C, H, W]
            frames = frames.unsqueeze(0)
            squeeze_batch = True
        else:
            squeeze_batch = False

        batch_size, num_frames, c, h, w = frames.shape
        if num_frames == 0:
            raise ValueError("PEEncoder requires at least one frame per block")

        # Sample before resizing/device transfer so PE processes at most 3 frames.
        # For 9 / 12 decoded frames, select [0, 4, 8] / [0, 5, 11].
        if num_frames > 3:
            frame_indices = torch.linspace(
                0, num_frames - 1, steps=3, device=frames.device
            ).long()
            frames = frames.index_select(1, frame_indices)
            num_frames = frames.shape[1]

        # Resize if needed
        if h != self.image_size or w != self.image_size:
            frames_resized = F.interpolate(
                frames.reshape(-1, c, h, w),
                size=(self.image_size, self.image_size),
                mode='bilinear',
                align_corners=False
            ).reshape(batch_size, num_frames, c, self.image_size, self.image_size)
        else:
            frames_resized = frames

        # Convert from [0, 1] to [-1, 1] (PE uses Normalize([0.5]*3, [0.5]*3))
        frames_normalized = frames_resized * 2.0 - 1.0

        # Move to device
        frames_normalized = frames_normalized.to(device=self.device, dtype=self.dtype)

        # Flatten batch and frame dims: [B * N, C, H, W]
        flat_frames = frames_normalized.reshape(-1, c, self.image_size, self.image_size)

        # Forward through VisionTransformer -> [B * N, output_dim]
        frame_features = self.model(flat_frames)

        # Reshape back: [B, N, output_dim]
        frame_features = frame_features.reshape(batch_size, num_frames, -1)

        # Mean-pool across frames: [B, output_dim]
        features = frame_features.mean(dim=1)

        if normalize:
            features = F.normalize(features, dim=-1)

        if squeeze_batch:
            features = features.squeeze(0)  # [feature_dim]

        return features
