# Third-party code

[wan/modules/causal_model.py](wan/modules/causal_model.py) is adapted from [Self Forcing](https://github.com/guandeh17/Self-Forcing) and retains its [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) identifier. DySink changes include visual-memory attention, anomaly gating, backfill and checkpoint replay. The license includes attribution, noncommercial and share-alike conditions.

The distribution keeps attribution and license headers in the relevant source files. The Apache License 2.0 text is included in [lcm_pe/LICENSE.PE](lcm_pe/LICENSE.PE).

- [Wan2.1](https://github.com/Wan-Video/Wan2.1) by the Alibaba Wan Team provides the transformer, T5, tokenizer, attention and causal VAE modules under `wan/`. This tree includes the DySink attention and cache changes.
- [Self Forcing](https://github.com/guandeh17/Self-Forcing) provides parts of the generator wrapper, training loss and inference scaffolding. The local training and inference paths share the DySink memory implementation.
- The streaming and LoRA code includes NVIDIA Corporation and affiliates' code, with notices retained in the relevant files. See [LongLive](https://github.com/NVlabs/LongLive).
- The visual tower in `lcm_pe/` contains the vision components of [Perception Encoder](https://github.com/facebookresearch/perception_models) by Meta Platforms, Inc. and affiliates. The local copy uses package-relative imports and omits the text tower. See [LICENSE.PE](lcm_pe/LICENSE.PE).
- The memory management helpers in `utils/memory.py` derive from [FramePack](https://github.com/lllyasviel/FramePack).

Model weights, training datasets and generated videos are distributed separately from this source tree. Consult the corresponding provider for the terms of each asset.
