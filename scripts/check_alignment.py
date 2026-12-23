"""Compare full-schedule inference and the long-tuning rollout with real weights."""

import torch

from inference import build_pipeline, read_prompts
from pipeline import DySinkTrainingPipeline
from utils.config import load_config
from utils.context_budget import prepare_inference_context
from utils.misc import set_seed
from utils.scheduler import resolve_denoising_steps


@torch.no_grad()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This check needs one CUDA GPU and the inference checkpoints.")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    infer = load_config("configs/interactive.yaml")
    train = load_config("configs/long_tuning.yaml")
    train.last_step_only = True  # DMD normally samples the exit. Here both runs finish all steps.
    runtime, budget = prepare_inference_context(train)
    set_seed(infer.seed)
    pipe = build_pipeline(infer, device, interactive=True)
    if budget != pipe.context_budget or runtime.model_kwargs != pipe.args.model_kwargs:
        raise ValueError("Inference and long tuning disagree on the generator context.")

    block = budget.block_frames
    cut, switch = 3 * block, 4 * block
    segments = [[text] for text in read_prompts(infer.data_path, [switch])[0]]
    noise = torch.randn((1, 7 * block, 16, 60, 104), dtype=torch.bfloat16, device=device)
    state = torch.cuda.get_rng_state()
    _, reference = pipe.inference(
        noise=noise, text_prompts_list=segments, switch_frame_indices=[switch],
        return_latents=True, low_memory=infer.low_memory, video_callback=lambda pixels: None,
    )
    pipe.kv_cache1 = pipe.crossattn_cache = None

    rollout = DySinkTrainingPipeline.from_config(
        train, generator=pipe.generator, vae=pipe.vae, scheduler=pipe.scheduler,
        denoising_steps=resolve_denoising_steps(train, pipe.scheduler), context_budget=budget,
    )
    if rollout._memory_encoder_config != pipe._memory_encoder_config:
        raise ValueError("Inference and long tuning disagree on the PE checkpoint.")
    rollout._memory_encoder = pipe.memory_encoder
    rollout._initialize_kv_cache(1, noise.dtype, device)
    rollout._initialize_crossattn_cache(1, noise.dtype, device)
    torch.cuda.set_rng_state(state)
    first, second = [pipe.text_encoder(text_prompts=segment) for segment in segments]
    a = rollout.generate_chunk_with_cache(noise[:, :cut], first, requires_grad=False)[0]
    b = rollout.generate_chunk_with_cache(
        noise[:, cut:], first, requires_grad=False, current_start_frame=cut,
        switch_frame_index=switch - cut, switch_conditional_dict=second,
    )[0]
    actual = torch.cat((a, b), dim=1)
    if not torch.isfinite(actual).all():
        raise FloatingPointError("Non-finite latents in the training rollout")
    print(f"Latents {actual.shape[1]}, cut {cut}, switch {switch}, "
          f"max absolute error {(actual.float() - reference.float()).abs().max().item():.8g}")
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    print("Inference and the full-schedule training rollout agree exactly.")


if __name__ == "__main__":
    main()
