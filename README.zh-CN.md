# DySink 使用说明

[English](README.md) · [共享配置](configs/common.yaml) · [第三方代码声明](THIRD_PARTY_NOTICES.md)

## 下载权重

按[安装说明](README.md#setup)建好环境。推理需要 [Hugging Face 上的两份 DySink FP32 权重](https://huggingface.co/yebo0216best/DySink)。在代码仓库根目录执行以下命令，将 [Stage 1 生成器](https://huggingface.co/yebo0216best/DySink/resolve/main/stage1_base.pt)和 [Stage 2 LoRA 适配器](https://huggingface.co/yebo0216best/DySink/resolve/main/stage2_lora.pt)下载到 `checkpoints/`。

```bash
mkdir -p checkpoints
repo=https://huggingface.co/yebo0216best/DySink/resolve/main
curl -fL --retry 3 -o checkpoints/stage1_base.pt "$repo/stage1_base.pt"
curl -fL --retry 3 -o checkpoints/stage2_lora.pt "$repo/stage2_lora.pt"
```

另请下载 [Wan 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) 和 [PE-Core-S16-384](https://huggingface.co/facebook/PE-Core-S16-384)，按[默认目录结构](README.md#weights)放置。自定义路径时，`WAN_MODEL_DIR` 指向包含 Wan 模型子目录的父目录，`DYSINK_PE`、`DYSINK_BASE` 和 `DYSINK_LORA` 分别指向视觉编码器、Stage 1 和 Stage 2 的权重文件。

## 先跑推理

在仓库根目录运行。第一行只检查配置和输入格式，后两行分别生成单条视频和中途切换提示词的视频。

```bash
python inference.py --dry-run
python inference.py --duration-seconds 5 --max-prompts 1 --output-folder outputs/preview
python inference.py --config configs/interactive.yaml --duration-seconds 5 --switch-frame-indices 12
```

[单提示词示例](examples/prompts.txt) 每行一条。[切换示例](examples/interactive.jsonl) 每行是一个带 `prompts` 数组的 JSON 对象。切换点以 latent 帧计，需为 3 的倍数。每个切换点对应数组中的下一段文字。

四卡批量推理时，每个进程处理不同的行。建议每个实验使用单独的输出目录。

```bash
bash inference.sh --nproc-per-node 4 -- --data-path examples/prompts.txt --duration-seconds 50 --output-folder outputs/50s
```

## 推理与长视频微调如何对齐

三种入口均继承 [common.yaml](configs/common.yaml)，并调用 [同一套逐块生成逻辑](pipeline/dysink_memory.py)。每个块有 3 帧 latent。当前块计入 12 帧注意力预算，最多取回 2 个历史块。门控按层筛选，缺少的历史位置由可用的近期帧回填。每个样本的 FIFO 最多保存 20 个块。

PE 使用连续的因果 VAE 缓存。首块解出 9 帧，后续每块 12 帧。即使当前块因相似度过高而未写入记忆库，它仍是下一块的查询。训练切换 chunk、推理切换提示词时都保留这段视觉历史。

### 验证两条路径的一致性

在装好推理权重的单卡环境中运行 `python -m scripts.check_alignment`。脚本在第 12 个 latent 帧切换提示词，用相同噪声比较连续推理和按 9＋12 帧分块的训练前向，要求全部 21 帧逐元素相等。检查时两边都跑完全部去噪步，不加载 14B 教师，也不更新参数。

## Long tuning

训练另需 Wan 14B 教师模型。请在 [long_tuning.yaml](configs/long_tuning.yaml) 中将 `data_path` 和 `switch_prompt_path` 换成行数相等、逐行配对的训练文本。自带的四行样例仅用于说明格式。

```bash
bash train.sh --nproc-per-node 8 --dry-run
bash train.sh --nproc-per-node 8 --logdir logs/long_tuning
```

多机任务每节点执行一次。启动器支持 MLP 环境变量，也支持手动指定 `NNODES`、`NPROC_PER_NODE`、`NODE_RANK`、`MASTER_ADDR` 和 `MASTER_PORT`。具体命令见 [多机示例](README.md#long-tuning)。

训练保留 DMD 随机退出步和重叠损失窗口，只有新增块会推进记忆库与解码历史。默认从 Stage 1 初始化，在已有日志目录下可恢复最新的生成器和 critic 适配器及步数，优化器重新初始化。将 `DYSINK_LORA` 指向保存的 `model.pt` 即可推理。

各文件的授权说明见 [第三方声明](THIRD_PARTY_NOTICES.md)。因果模型保留了 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 标注。
