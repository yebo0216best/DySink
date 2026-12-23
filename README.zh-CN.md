# DySink 使用说明

[论文（arXiv PDF）](https://arxiv.org/pdf/2605.21028) · [视频对比](#视频对比) · [English](README.md) · [共享配置](configs/common.yaml) · [第三方代码声明](THIRD_PARTY_NOTICES.md)

## 视频对比

每列对应同一条提示词，上排是 DySink，下排是 LongLive。预览以 8 fps 循环播放完整的 50 秒，点击可打开原始 MP4（832 × 480，16 fps）。

| 方法 | 沙漠骑马 | 山路越野 | 云上读书 | 宇航员跑步 |
|:---|:---:|:---:|:---:|:---:|
| **DySink** | [![DySink · 沙漠骑马](assets/previews/dysink1.webp)](assets/videos/dysink1.mp4) | [![DySink · 山路越野](assets/previews/dysink2.webp)](assets/videos/dysink2.mp4) | [![DySink · 云上读书](assets/previews/dysink3.webp)](assets/videos/dysink3.mp4) | [![DySink · 宇航员跑步](assets/previews/dysink4.webp)](assets/videos/dysink4.mp4) |
| **LongLive** | [![LongLive · 沙漠骑马](assets/previews/longlive1.webp)](assets/videos/longlive1.mp4) | [![LongLive · 山路越野](assets/previews/longlive2.webp)](assets/videos/longlive2.mp4) | [![LongLive · 云上读书](assets/previews/longlive3.webp)](assets/videos/longlive3.mp4) | [![LongLive · 宇航员跑步](assets/previews/longlive4.webp)](assets/videos/longlive4.mp4) |

克隆仓库后，用浏览器在本地打开 [`assets/compare.html`](assets/compare.html)，即可用同一条进度条控制八个原始视频。

## 下载权重

按[安装说明](README.md#setup)建好环境。推理需要 [Hugging Face 上的两份 DySink FP32 权重](https://huggingface.co/yebo0216best/DySink)。在代码仓库根目录执行以下命令，将 [Stage 1 生成器](https://huggingface.co/yebo0216best/DySink/resolve/main/stage1_base.pt)和 [Stage 2 LoRA 适配器](https://huggingface.co/yebo0216best/DySink/resolve/main/stage2_lora.pt)下载到 `checkpoints/`。

```bash
mkdir -p checkpoints
repo=https://huggingface.co/yebo0216best/DySink/resolve/main
curl -fL --retry 3 -o checkpoints/stage1_base.pt "$repo/stage1_base.pt"
curl -fL --retry 3 -o checkpoints/stage2_lora.pt "$repo/stage2_lora.pt"
```

另请下载 [Wan 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) 和 [PE-Core-S16-384](https://huggingface.co/facebook/PE-Core-S16-384)，按[默认目录结构](README.md#weights)放置。自定义路径时，`WAN_MODEL_DIR` 指向包含 Wan 模型子目录的父目录，`DYSINK_PE`、`DYSINK_BASE` 和 `DYSINK_LORA` 分别指向视觉编码器、Stage 1 和 Stage 2 的权重文件。

## 单提示词推理

当前实验中，每条视频从头到尾使用同一条提示词。[示例文件](examples/prompts.txt)每行一条提示词。在仓库根目录运行以下命令，先检查配置和输入格式，再用第一条提示词生成 5 秒预览。

```bash
python inference.py --dry-run
python inference.py --duration-seconds 5 --max-prompts 1 --output-folder outputs/preview
```

四卡批量推理时，每个进程处理不同的行。建议每个实验使用单独的输出目录。

```bash
bash inference.sh --nproc-per-node 4 -- --data-path examples/prompts.txt --duration-seconds 50 --output-folder outputs/50s
```

## 推理与长视频微调如何对齐

推理和长视频微调共用 [common.yaml](configs/common.yaml) 和[同一套逐块生成逻辑](pipeline/dysink_memory.py)。每个块有 3 帧 latent。当前块计入 12 帧注意力预算，最多取回 2 个历史块。门控按层筛选，缺少的历史位置由可用的近期帧回填。每个样本的 FIFO 最多保存 20 个块。

因果 VAE 在块之间保留解码缓存。首块解出 9 帧，后续每块 12 帧。推理时，PE 和视频写入器共用同一批解码帧。即使当前块因相似度过高而未写入记忆库，下一块仍会用它的视觉特征检索历史块。

### 验证两条路径的一致性

在装好推理权重的单卡环境中运行 `python -m scripts.check_alignment`。脚本用相同噪声比较连续推理和按 9＋12 帧分块的训练前向，要求全部 21 帧逐元素相等。检查时两边都跑完全部去噪步，不加载 14B 教师，也不更新参数。

## Long tuning

训练另需 Wan 14B 教师模型。请在 [long_tuning.yaml](configs/long_tuning.yaml) 中将 `data_path` 和 `switch_prompt_path` 换成行数相等、逐行配对的训练文本。自带的四行样例仅用于说明格式。

```bash
bash train.sh --nproc-per-node 8 --dry-run
bash train.sh --nproc-per-node 8 --logdir logs/long_tuning
```

多机任务每节点执行一次。启动器支持 MLP 环境变量，也支持手动指定 `NNODES`、`NPROC_PER_NODE`、`NODE_RANK`、`MASTER_ADDR` 和 `MASTER_PORT`。具体命令见 [多机示例](README.md#long-tuning)。

训练保留 DMD 随机退出步和重叠损失窗口，只有新增块会推进记忆库与解码历史。默认从 Stage 1 初始化，在已有日志目录下可恢复最新的生成器和 critic 适配器及步数，优化器重新初始化。将 `DYSINK_LORA` 指向保存的 `model.pt` 即可推理。

各文件的授权说明见 [第三方声明](THIRD_PARTY_NOTICES.md)。因果模型保留了 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 标注。
