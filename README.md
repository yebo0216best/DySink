# DySink 
(reconstructed by GPT 6.3 Astra)

DySink generates long videos from a single text prompt. A Perception Encoder (PE) embeds each newly decoded block. DySink uses that embedding to retrieve historical attention keys and values (KV) for the next block.

[Paper (arXiv PDF)](https://arxiv.org/pdf/2605.21028) · [Video comparison](#video-comparison) · [Weights](#weights) · [Single-prompt inference](#inference) · [Long tuning](#long-tuning) · [Checks](#checks) · [简体中文](README.zh-CN.md)

## Video comparison

Each column shows the same prompt for both methods. The previews loop through all 50 seconds at 8 fps. Select a preview to open the original MP4 (832 × 480, 16 fps).

| Method | Desert rider | Mountain road | Reading in the clouds | Running astronaut |
|:---|:---:|:---:|:---:|:---:|
| **DySink** | [![DySink · Desert rider](assets/previews/dysink1.webp)](assets/videos/dysink1.mp4) | [![DySink · Mountain road](assets/previews/dysink2.webp)](assets/videos/dysink2.mp4) | [![DySink · Reading in the clouds](assets/previews/dysink3.webp)](assets/videos/dysink3.mp4) | [![DySink · Running astronaut](assets/previews/dysink4.webp)](assets/videos/dysink4.mp4) |
| **LongLive** | [![LongLive · Desert rider](assets/previews/longlive1.webp)](assets/videos/longlive1.mp4) | [![LongLive · Mountain road](assets/previews/longlive2.webp)](assets/videos/longlive2.mp4) | [![LongLive · Reading in the clouds](assets/previews/longlive3.webp)](assets/videos/longlive3.mp4) | [![LongLive · Running astronaut](assets/previews/longlive4.webp)](assets/videos/longlive4.mp4) |

For synchronized playback, open [`assets/compare.html`](assets/compare.html) locally after cloning the repository. One timeline controls all eight videos.

## Setup

Run from the repository root on Linux with an NVIDIA GPU supporting BF16. The reference environment uses Python 3.10, PyTorch 2.8.0 with CUDA 12.6, torchvision 0.23.0, PyAV 13.1.0 and FlashAttention 2.8.3. Use a PyTorch build and a FlashAttention wheel compatible with your CUDA installation.

```bash
conda create -n dysink python=3.10 -y
conda activate dysink
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install packaging ninja
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

### Weights

DySink inference requires both FP32 checkpoints from [yebo0216best/DySink on Hugging Face](https://huggingface.co/yebo0216best/DySink). Download the [Stage 1 generator](https://huggingface.co/yebo0216best/DySink/resolve/main/stage1_base.pt) and [Stage 2 LoRA adapter](https://huggingface.co/yebo0216best/DySink/resolve/main/stage2_lora.pt) into `checkpoints/` by running these commands from the repository root.

```bash
mkdir -p checkpoints
repo=https://huggingface.co/yebo0216best/DySink/resolve/main
curl -fL --retry 3 -o checkpoints/stage1_base.pt "$repo/stage1_base.pt"
curl -fL --retry 3 -o checkpoints/stage2_lora.pt "$repo/stage2_lora.pt"
```

Download Wan 1.3B and PE-Core-S16-384 separately using the links below. Only long tuning requires the Wan 14B teacher. The following layout matches the default configuration.

```text
checkpoints/
├── stage1_base.pt
├── stage2_lora.pt
├── PE-Core-S16-384.pt
└── wan_models/
    ├── Wan2.1-T2V-1.3B/
    │   ├── config.json
    │   ├── diffusion_pytorch_model.safetensors
    │   ├── models_t5_umt5-xxl-enc-bf16.pth
    │   ├── google/umt5-xxl/
    │   └── Wan2.1_VAE.pth
    └── Wan2.1-T2V-14B/             # teacher for long tuning only
```

| Input | Override | Expected content |
|---|---|---|
| [Wan 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) and [Wan 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) | `WAN_MODEL_DIR` | Parent directory containing the model folders |
| [PE-Core-S16-384](https://huggingface.co/facebook/PE-Core-S16-384) | `DYSINK_PE` | Visual encoder checkpoint |
| DySink stage 1 | `DYSINK_BASE` | Base checkpoint containing `generator` or `model`, optionally `critic` for training |
| DySink stage 2 | `DYSINK_LORA` | Inference adapter containing `generator_lora` or a compatible PEFT state dict |

Use absolute paths for environment overrides. The stage 1 and stage 2 files must be compatible with the causal Wan 1.3B generator and the rank-256 adapter in [common.yaml](configs/common.yaml). Stock Wan weights alone do not include these learned parameters.

## Inference

Our experiments use one fixed prompt per video. Each line in [examples/prompts.txt](examples/prompts.txt) is a separate prompt. To preview the first prompt, generate a five-second clip.

```bash
python inference.py --duration-seconds 5 --max-prompts 1 --output-folder outputs/preview
```

For a longer run, select a prompt file and a new output directory. The same filenames are reused when you repeat a run in an existing directory.

```bash
python inference.py --data-path examples/prompts.txt --duration-seconds 50 --output-folder outputs/50s
bash inference.sh --nproc-per-node 4 -- --data-path examples/prompts.txt --duration-seconds 100 --output-folder outputs/100s
```

The launcher accepts options before `--` and passes subsequent arguments to the Python program. It honors `CUDA_VISIBLE_DEVICES` and runs one process per visible GPU by default. Each row goes to one worker. Seeds start at `seed + global_rank`. Keep the worker count and prompt order fixed when comparing results. Use `--num-samples` for multiple samples per row.

The writer streams H.264 MP4 files at 832 × 480 and 16 fps. It rounds latent lengths up to a complete three-frame block and trims RGB frames to the requested duration. The sample IDs in `prompt_000000_s00.mp4` are zero-based. Memory statistics are in `memory_bank_stats.json` or `stats/rank_*/memory_bank_stats.json` for distributed runs.

| Duration | Latent frames | Saved RGB frames |
|---|---:|---:|
| 5 s | 21 | 80 |
| 50 s | 201 | 800 |
| 75 s | 303 | 1200 |
| 100 s | 402 | 1600 |

## Shared memory policy

Inference and long tuning share the generator settings in [configs/common.yaml](configs/common.yaml). [DySinkMemoryMixin](pipeline/dysink_memory.py) handles denoising, clean KV updates, causal VAE decoding and retrieval. PE and the video writer reuse the same decoded frames during inference.

| Setting | Default behavior |
|---|---|
| Attention | Up to 12 latent frames, including the current 3 |
| Dynamic sinks | Up to 6 frames from two historical blocks |
| Local context | Normally 3 preceding frames and 3 current frames |
| Selection | Query with the previous block, exclude the recent backfill reserve, rank by visual cosine similarity |
| Gate | Per-layer anomaly threshold 0.8, feature mode `all`. Refill missing or rejected slots with available recent history |
| Storage | FIFO of up to 20 blocks per sample. Skip insertions with similarity above 0.96 |
| PE input | Sample up to three frames from each causal decode. The first block yields 9 RGB frames and each following block yields 12 |

The FIFO is separate from the active attention budget. A skipped insertion still advances the causal decoder and supplies the next query. Change the budget in one place. The runtime derives the rolling cache, retrieval count and local allowance.

## Long tuning

Long tuning starts from the stage 1 generator and trains LoRA adapters for the generator and critic using distribution matching. It requires the 14B teacher. Replace the two format examples in [configs/long_tuning.yaml](configs/long_tuning.yaml) with line-aligned prompt files before a full run. Row i in the second file is the continuation of row i in the first. Set validation paths separately if needed.

```bash
# Inspect the worker command on an allocated node.
bash train.sh --nproc-per-node 8 --dry-run

# Launch on a single node.
bash train.sh --nproc-per-node 8 --logdir logs/long_tuning

# On each of four nodes, provide that node's unique NODE_RANK (0 through 3)
# and the same reachable MASTER_ADDR and MASTER_PORT.
NNODES=4 NPROC_PER_NODE=8 NODE_RANK="$NODE_RANK" MASTER_ADDR="$MASTER_ADDR" MASTER_PORT=29500 bash train.sh
```

Run the launcher once per node. It can also read worker count, GPU count, rank and the master address from MLP worker variables. No cluster address is hard-coded.

The loss window starts with 21 latent frames and normally adds 18 new frames per update. Overlapping frames supply loss context only. The memory bank and causal decoder advance once per new block and reset between sequences. Training samples a denoising exit for the gradient step. Inference uses the full schedule. The training-only score networks and loss do not add to the generator's attention budget.

Training uses FSDP, gradient checkpointing and a default per-rank batch size of one. Full long tuning requires substantial GPU and host memory. The example worker counts describe launch topology, not a hardware guarantee. Use `-- --no-visualize` to disable validation previews.

The trainer saves adapters in `logs/long_tuning/checkpoint_model_XXXXXX/model.pt`. Automatic resume restores both adapters and the step, with fresh optimizers. Use a new log directory for a new experiment. To sample an adapter, point `DYSINK_LORA` to the saved `model.pt` and run inference with the same base checkpoint.

## Checks

The following commands require no model weights. The tests cover context limits, FIFO eviction, gate backfill, decoder state and equivalence of chunked and uninterrupted generation on small fixtures.

```bash
python inference.py --dry-run
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
```

To check alignment with real weights on one GPU, run `python -m scripts.check_alignment`. The script uses the same checkpoints and noise tensor to compare all 21 latents from uninterrupted inference against a 9 + 12 frame training rollout. Both paths use the final denoising step for this check. It does not load the teacher or run an optimizer step.

## Attribution

See [third-party notices](THIRD_PARTY_NOTICES.md) and the per-file license headers. In particular, [the causal transformer](wan/modules/causal_model.py) carries the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) notice. Weights and datasets have their own terms.
