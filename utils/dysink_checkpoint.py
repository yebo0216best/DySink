"""Shared checkpoint loading for DySink inference."""

import torch


def load_checkpoint(path):
    """Map large training archives lazily so unused optimizer tensors stay on disk."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (OSError, RuntimeError) as error:
        if not isinstance(error, OSError) and "mmap" not in str(error).lower():
            raise
        return torch.load(path, map_location="cpu", weights_only=True)


def load_dysink_weights(pipeline, config, is_main_process=True):
    """Load the base generator and optionally merge its DySink LoRA adapter.

    Checkpoint tensor keys are unchanged, so existing generator and
    generator_lora checkpoints remain usable after the module renames.
    """
    if config.generator_ckpt:
        checkpoint = load_checkpoint(config.generator_ckpt)
        if "generator" in checkpoint or "generator_ema" in checkpoint:
            key = "generator_ema" if config.use_ema else "generator"
            state_dict = checkpoint[key]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            raise ValueError(f"Generator state dict not found in {config.generator_ckpt}")

        if config.use_ema:
            state_dict = {
                name.replace("_fsdp_wrapped_module.", ""): value
                for name, value in state_dict.items()
            }
            missing, unexpected = pipeline.generator.load_state_dict(state_dict, strict=False)
            if is_main_process and (missing or unexpected):
                print(f"[DySink] Missing generator keys: {missing[:8]}; unexpected: {unexpected[:8]}")
        else:
            pipeline.generator.load_state_dict(state_dict)

        del state_dict, checkpoint

    pipeline.is_lora_enabled = False
    lora_path = getattr(config, "lora_ckpt", None)
    if not lora_path:
        return
    adapter = getattr(config, "adapter", None)
    if not adapter:
        raise ValueError("lora_ckpt requires an adapter configuration")

    import peft
    from utils.lora_utils import configure_lora_for_model

    if is_main_process:
        print(f"[DySink] Loading LoRA: {lora_path}")
    pipeline.generator.model = configure_lora_for_model(
        pipeline.generator.model,
        model_name="generator",
        lora_config=adapter,
        is_main_process=is_main_process,
    )
    checkpoint = load_checkpoint(lora_path)
    state_dict = checkpoint.get("generator_lora", checkpoint)
    result = peft.set_peft_model_state_dict(pipeline.generator.model, state_dict)
    missing = [k for k in result.missing_keys if "lora_" in k]
    if missing or result.unexpected_keys or not state_dict:
        raise ValueError(f"LoRA mismatch. Missing {missing[:4]}, unexpected {result.unexpected_keys[:4]}")
    pipeline.generator.model = pipeline.generator.model.merge_and_unload()
    pipeline.is_lora_enabled = True
