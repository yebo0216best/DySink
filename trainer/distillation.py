# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
"""FSDP long tuning for the DySink generator and its LoRA critic."""

from contextlib import ExitStack
import gc
from pathlib import Path
import time

import peft
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from model import DySinkModel
from model.dysink_streaming import DySinkStreamingModel
from pipeline import DySinkInteractivePipeline
from utils.dataset import TwoTextDataset
from utils.dysink_checkpoint import load_checkpoint
from utils.distributed import fsdp_state_dict, fsdp_wrap, launch_distributed_job
from utils.lora_utils import configure_lora_for_model
from utils.misc import set_seed


def _train_batches(loader):
    epoch = 0
    while True:
        loader.sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def _checkpoints(logdir):
    """Only consider completed adapter checkpoints in this run directory."""
    paths = [p for p in logdir.glob("checkpoint_model_*/model.pt")
             if p.parent.name.removeprefix("checkpoint_model_").isdigit() and p.is_file()]
    return sorted(paths, key=lambda p: int(p.parent.name.removeprefix("checkpoint_model_")))


def _restore_adapter(model, weights):
    loaded = peft.set_peft_model_state_dict(model, weights)
    missing = [k for k in loaded.missing_keys if "lora_" in k]
    if missing or loaded.unexpected_keys or not weights:
        raise ValueError(f"Incompatible LoRA weights: missing={missing[:4]}, unexpected={loaded.unexpected_keys[:4]}")


def _adapter_state(wrapper):
    # Gather at the FSDP root so adapters in both wrapped and unwrapped
    # submodules are unsharded before removing the WanDiffusionWrapper prefix.
    full = fsdp_state_dict(wrapper)
    if dist.get_rank() != 0:
        return None
    state = {name.removeprefix("model."): tensor for name, tensor in full.items()
             if name.startswith("model.") and "lora_" in name}
    if not state:
        raise RuntimeError("No LoRA parameters found under the FSDP model")
    return peft.get_peft_model_state_dict(wrapper.module.model, state_dict=state)


class Trainer:
    def __init__(self, config):
        self.config = config
        if config.distribution_loss != "dysink" or not config.streaming_training:
            raise ValueError("Long tuning requires DySink streaming training")
        if not config.adapter.apply_to_critic:
            raise ValueError("Long tuning requires adapters on the generator and critic")
        if getattr(config, "i2v", False) or getattr(config, "independent_first_frame", False):
            raise ValueError("Long tuning uses text prompts and full latent blocks")
        if min(config.gradient_accumulation_steps, config.dfake_gen_update_ratio,
               config.batch_size, config.log_iters) < 1:
            raise ValueError("Batch size, update intervals and accumulation steps must be positive")

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        launch_distributed_job()
        self.rank = dist.get_rank()
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.output_path = Path(config.logdir)
        self.step = 0
        self._prepare_data()

        # Initialize the same adapter weights everywhere, then sample independent noise.
        set_seed(config.seed)
        self.model = DySinkModel(config, device=self.device)
        self._load_weights()
        self._wrap_models()
        set_seed(config.seed + self.rank)
        self.model.eval()
        self.streaming_model = DySinkStreamingModel(self.model, config)

        self.generator_optimizer = torch.optim.AdamW(
            [p for p in self.model.generator.parameters() if p.requires_grad],
            lr=config.lr, betas=(config.beta1, config.beta2), weight_decay=config.weight_decay,
        )
        self.critic_optimizer = torch.optim.AdamW(
            [p for p in self.model.fake_score.parameters() if p.requires_grad],
            lr=config.lr_critic, betas=(config.beta1_critic, config.beta2_critic),
            weight_decay=config.weight_decay,
        )
        self.unconditional_dict = None
        if self.rank == 0:
            print(f"[long tuning] {self.model.context_budget.describe()}")
            print(f"Effective batch size: {config.batch_size * config.gradient_accumulation_steps * dist.get_world_size()}")

    def _prepare_data(self):
        cfg = self.config
        dataset = TwoTextDataset(cfg.data_path, cfg.switch_prompt_path)
        sampler = DistributedSampler(dataset, shuffle=True, seed=cfg.seed)
        loader = DataLoader(dataset, batch_size=cfg.batch_size, sampler=sampler,
                            num_workers=getattr(cfg, "num_workers", 0), drop_last=True)
        if len(loader) == 0:
            raise ValueError("Need at least one full training batch per rank")
        self.dataloader = _train_batches(loader)

        self.fixed_vis_batch = None
        if not cfg.no_visualize and cfg.vis_interval > 0 and cfg.vis_video_lengths:
            val = TwoTextDataset(getattr(cfg, "val_data_path", None) or cfg.data_path,
                                 getattr(cfg, "val_switch_prompt_path", None) or cfg.switch_prompt_path)
            if not len(val):
                raise ValueError("No paired validation prompts")
            val_loader = DataLoader(val, batch_size=cfg.val_batch_size,
                                    sampler=DistributedSampler(val, shuffle=False))
            self.fixed_vis_batch = next(iter(val_loader))

    def _load_weights(self):
        cfg = self.config
        base = load_checkpoint(cfg.generator_ckpt)
        generator = base.get("generator", base.get("model"))
        if generator is None:
            raise ValueError("The base checkpoint must contain generator or model weights")
        self.model.generator.load_state_dict(generator, strict=True)
        critic = base.get("critic")
        if getattr(cfg, "critic_ckpt", None):
            extra = load_checkpoint(cfg.critic_ckpt)
            critic = extra.get("critic", extra.get("model", extra))
        if critic is not None:
            self.model.fake_score.load_state_dict(critic, strict=True)
        del generator, base, critic

        for name in ("generator", "fake_score"):
            wrapper = getattr(self.model, name)
            wrapper.model = configure_lora_for_model(
                wrapper.model, model_name=name, lora_config=cfg.adapter, is_main_process=self.rank == 0
            )

        previous = _checkpoints(self.output_path) if cfg.auto_resume else []
        path = previous[-1] if previous else getattr(cfg, "lora_ckpt", None)
        if path:
            adapter = load_checkpoint(path)
            _restore_adapter(self.model.generator.model, adapter["generator_lora"])
            if "critic_lora" in adapter:
                _restore_adapter(self.model.fake_score.model, adapter["critic_lora"])
            if not getattr(cfg, "reset_step", False):
                self.step = int(adapter.get("step", 0))
            if self.rank == 0:
                print(f"Loaded adapters from {path} at step {self.step} with fresh optimizers")

    def _wrap_models(self):
        cfg = self.config
        for name in ("generator", "real_score", "fake_score", "text_encoder"):
            wrapped = fsdp_wrap(
                getattr(self.model, name), sharding_strategy=cfg.sharding_strategy,
                mixed_precision=cfg.mixed_precision, wrap_strategy=getattr(cfg, f"{name}_fsdp_wrap_strategy"),
                cpu_offload=(name == "text_encoder" and getattr(cfg, "text_encoder_cpu_offload", False)),
            )
            setattr(self.model, name, wrapped)
        self.model.vae.to(device=self.device, dtype=self.model.dtype)

    def save(self):
        generator = _adapter_state(self.model.generator)
        critic = _adapter_state(self.model.fake_score)
        if self.rank == 0:
            folder = self.output_path / f"checkpoint_model_{self.step:06d}"
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / "model.pt.partial"
            torch.save({
                "generator_lora": generator,
                "critic_lora": critic,
                "lora_config": OmegaConf.to_container(self.config.adapter, resolve=True),
                "step": self.step,
            }, tmp)
            tmp.replace(folder / "model.pt")
            print(f"Saved adapters at {folder}")
            keep = getattr(self.config, "max_checkpoints", 0)
            if keep > 0:
                for path in _checkpoints(self.output_path)[:-keep]:
                    path.unlink()
                    if not any(path.parent.iterdir()):
                        path.parent.rmdir()
        dist.barrier()

    @torch.no_grad()
    def start_new_sequence(self):
        batch = next(self.dataloader)
        first = self.model.text_encoder(text_prompts=batch["prompts"])
        second = self.model.text_encoder(text_prompts=batch["switch_prompts"])
        if self.unconditional_dict is None:
            self.unconditional_dict = self.model.text_encoder(
                text_prompts=[self.config.negative_prompt] * self.config.batch_size,
            )
        length = self.streaming_model.choose_length()
        self.streaming_model.setup_sequence(
            conditional_dict=first,
            unconditional_dict=self.unconditional_dict,
            switch_conditional_dict=second,
            switch_frame_index=self.model._get_switch_frame_index(length),
            temp_max_length=length,
        )
        if not self.config.train_first_chunk:
            self.streaming_model.generate_next_chunk(requires_grad=False)
            if not self.streaming_model.can_generate_more():
                raise ValueError("A warm-up chunk requires room for at least one more training chunk")

    def fwdbwd_one_step_streaming(self, train_generator):
        stream = self.streaming_model
        if not stream.can_generate_more():
            self.start_new_sequence()
        chunk, info = stream.generate_next_chunk(requires_grad=train_generator)
        if train_generator:
            loss, logs = stream.compute_generator_loss(chunk, info)
        else:
            loss, logs = stream.compute_critic_loss(chunk, info)
        (loss / self.config.gradient_accumulation_steps).backward()
        return loss.detach(), logs

    def train(self):
        cfg = self.config
        while self.step < cfg.max_iters:
            start = time.monotonic()
            update_generator = self.step % cfg.dfake_gen_update_ratio == 0
            if update_generator:
                self.generator_optimizer.zero_grad(set_to_none=True)
            self.critic_optimizer.zero_grad(set_to_none=True)
            generator_losses, critic_losses, gradient_norms = [], [], []
            for _ in range(cfg.gradient_accumulation_steps):
                if update_generator:
                    loss, logs = self.fwdbwd_one_step_streaming(True)
                    generator_losses.append(loss)
                    gradient_norms.append(logs["dmdtrain_gradient_norm"])
                loss, _ = self.fwdbwd_one_step_streaming(False)
                critic_losses.append(loss)

            if update_generator:
                gen_norm = self.model.generator.clip_grad_norm_(getattr(cfg, "max_grad_norm_generator", 10.0))
                self.generator_optimizer.step()
            critic_norm = self.model.fake_score.clip_grad_norm_(getattr(cfg, "max_grad_norm_critic", 10.0))
            self.critic_optimizer.step()
            self.step += 1
            if self.rank == 0:
                message = (f"step={self.step} critic_loss={torch.stack(critic_losses).mean().item():.5g} "
                           f"critic_grad_norm={critic_norm.item():.5g}")
                if update_generator:
                    message += (f" generator_loss={torch.stack(generator_losses).mean().item():.5g} "
                                f"generator_grad_norm={gen_norm.item():.5g} "
                                f"dmd_gradient_norm={torch.stack(gradient_norms).mean().item():.5g}")
                print(f"{message} seconds={time.monotonic() - start:.2f}", flush=True)
            if not cfg.no_save and (self.step % cfg.log_iters == 0 or self.step == cfg.max_iters):
                self.save()
            if self.fixed_vis_batch is not None and self.step % cfg.vis_interval == 0:
                self._visualize()
            if cfg.gc_interval > 0 and self.step % cfg.gc_interval == 0:
                gc.collect()
                torch.cuda.empty_cache()

    @torch.no_grad()
    def _visualize(self):
        from utils.video_output import VideoOutput

        # Share FSDP weights with the actual inference path. Pass the public
        # configuration so the pipeline derives its own independent caches.
        pipeline = DySinkInteractivePipeline(
            args=self.config, device=self.device, generator=self.model.generator,
            text_encoder=self.model.text_encoder, vae=self.model.vae,
            memory_encoder_config=self.model.memory_encoder_config,
        )
        batch = self.fixed_vis_batch
        prompts = [batch["prompts"], batch["switch_prompts"]]
        folder = self.output_path / "vis" / f"step_{self.step:07d}"
        for length in self.config.vis_video_lengths:
            switch = self.model._get_switch_frame_index(length)
            noise = torch.randn((len(prompts[0]), length, *self.streaming_model.latent_shape),
                                device=self.device, dtype=self.model.dtype)
            with ExitStack() as stack:
                writers = [
                    stack.enter_context(VideoOutput(
                        folder / f"rank{self.rank}_sample{index}_{length}_switch{switch}.mp4", fps=16,
                    ))
                    for index in range(len(prompts[0]))
                ]

                def write_block(pixels):
                    for writer, frames in zip(writers, pixels):
                        writer.write(frames)

                pipeline.inference(
                    noise=noise, text_prompts_list=prompts, switch_frame_indices=[switch],
                    video_callback=write_block,
                )
