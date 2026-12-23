# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
from torch import nn
import torch

from utils.scheduler import resolve_denoising_steps

from utils.context_budget import prepare_inference_context
from utils.loss import get_denoising_loss
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper


class BaseModel(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        runtime, self.context_budget = prepare_inference_context(args)
        if self.context_budget is None:
            raise ValueError("Long tuning requires the same context section as inference")
        # Keep args unmodified so validation can instantiate the actual inference pipeline.
        self._initialize_models(runtime, device)
        self.denoising_loss_func = get_denoising_loss(args.denoising_loss_type)()

        self.device = device
        self.args = args
        self.dtype = torch.bfloat16 if args.mixed_precision else torch.float32
        self.denoising_step_list = resolve_denoising_steps(args, self.scheduler)

    def _initialize_models(self, args, device):
        self.generator = WanDiffusionWrapper(model_name=args.model_name, **args.model_kwargs, is_causal=True)
        self.generator.model.requires_grad_(True)

        # The DMD target, both score networks and flow inversion use the
        # generator's sigma schedule at the same noisy timestep.
        shift = args.model_kwargs.timestep_shift
        self.real_score = WanDiffusionWrapper(model_name=args.real_name, timestep_shift=shift, is_causal=False)
        self.real_score.model.requires_grad_(False)

        self.fake_score = WanDiffusionWrapper(model_name=args.fake_name, timestep_shift=shift, is_causal=False)
        self.fake_score.model.requires_grad_(True)

        self.text_encoder = WanTextEncoder()
        self.text_encoder.requires_grad_(False)

        self.vae = WanVAEWrapper()
        self.vae.requires_grad_(False)

        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

    def _get_timestep(self, min_timestep, max_timestep, batch_size, num_frame):
        """Use the same noise level for all frames in each DMD training clip."""
        return torch.randint(min_timestep, max_timestep, (batch_size, 1),
                             device=self.device, dtype=torch.long).repeat(1, num_frame)
