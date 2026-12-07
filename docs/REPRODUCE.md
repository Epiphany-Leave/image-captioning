# 环境、数据与复现步骤

本页只复现原 BLIP/CLIP 实验。当前方案请使用独立的 [Florence 复现环境和命令](FLORENCE.md)；若只需要成品，可直接下载 [Florence 测试预测 CSV](../runs/florence_last2_seed42/submission.csv)，无需重训。

## 1. 已有 WSL 环境

先将仓库克隆到工作目录，再在 WSL 终端中运行：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gigaworld-policy
cd image-captioning
```

所有路径都相对于仓库根目录。现有环境已经完成训练，通常不需要重新安装。

已验证的参考环境：Python 3.11.18、PyTorch 2.7.1+cu128、torchvision 0.22.1+cu128、Transformers 4.54.1，显卡 RTX 5060 8 GB。BLIP 推理使用 FP16，冻结 CLIP 评分使用 FP32。训练在 FP32 参数上使用 BF16 自动混合精度。

需要新环境时：

```bash
conda create -n buaa-caption python=3.11 -y
conda activate buaa-caption
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

`requirements.txt` 记录实测的直接依赖版本。安装后用 `python -c "import torch; print(torch.cuda.is_available())"` 确认 CUDA 可用。

## 2. 准备数据

图片、标注和提交样例已经包含在仓库中。按 [data/README.md](../data/README.md) 在仓库根目录生成一次本地输入包：

```bash
python -m zipfile -c data/image_captioning.zip data/flickr8k_dataset
```

已有该 ZIP 时直接使用。打包的目录必须保留 `flickr8k_dataset/` 顶层；训练也需要其中的解压图片。

仓库带有固定 `runs/fixed_caption/split.csv` 和小型历史结果。划分是按图片进行的，每张图的 5 条描述都进入同一个集合。延续实验时保持这份划分。

## 3. 先复算已有结果

这些命令只处理保存的预测文字，不加载模型权重，不需要 GPU：

```bash
python fixed_caption.py data/image_captioning.zip --out runs/reproduce_fixed
python validate_output_format.py --out runs/reproduce_format
python submit_adjacent_merged.py --out runs/reproduce_submission
cmp runs/reproduce_fixed/split.csv runs/fixed_caption/split.csv
cmp runs/reproduce_format/metrics.json runs/output_format_comparison/metrics.json
cmp runs/reproduce_submission/submission.csv runs/blip_rerank_a200_no_repeat3/test_adjacent_merged/submission.csv
```

预期：

- 固定句 BLEU-4 为 5.1773，新建的划分与原 `split.csv` 一致。
- 格式对照的原始分数分别为 27.2984、27.5043、27.5407；同时规范大小写和句末标点后分别为 34.7943、35.0026、35.0631。
- 相邻词合并改动 2/500 条测试描述，生成 `runs/reproduce_submission/submission.csv`，与历史最终文件逐行一致。

上述输出目录已存在时，换一个新的 `--out`，保留上次结果。

## 4. 准备 BLIP 权重缓存

训练与微调推理从本地缓存加载指定版本。首次需要联网下载一次：

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Salesforce/blip-image-captioning-base",
    revision="82a37760796d32b1411fe092ab5d4e227313294b",
    allow_patterns=["*.json", "*.txt", "pytorch_model.bin"],
)
PY
```

BLIP-base 直接生成的入口：

```bash
python blip_baseline.py data/image_captioning.zip --preview
python blip_baseline.py data/image_captioning.zip --out runs/reproduce_blip_base
```

这个早期脚本通过模型仓库默认版本加载，并将实际版本写入输出指标。历史微调流程使用已保存 `runs/blip_base/metrics.json` 中的明确 revision。复现历史训练时保留这个文件。

## 5. 复现 A200 轻量微调

先做 2 次更新的小试跑，检查只有指定层在更新：

```bash
python finetune_blip.py --smoke
```

只训练到预先选定的第 200 步：

```bash
python finetune_blip.py --training-seed 42 --learning-rate 1e-5 --fixed-step 200 --out runs/reproduce_a200
```

参数更新方法为 AdamW。每个小批 2 张图，累积 4 个小批后更新一次，相当于每次更新处理 8 张图。训练每次为图片随机选取一条参考描述。

结果包含：

```text
runs/reproduce_a200/
├── metrics.json
├── curve.csv
├── validation_comparison.csv
└── step_200/decoder_last2.pt
```

`decoder_last2.pt` 只保存最后两层参数；加载时先还原指定版本的完整 BLIP-base，再把这部分参数放回去。加载实现见 `validate_blip_beams.load_finetuned_model()`。

完整 A 曲线复跑：

```bash
python finetune_blip.py --training-seed 42 --learning-rate 1e-5 --compare-steps --epochs 2 --out runs/reproduce_a_curve
```

2 个 epoch（遍历训练图片两次）对应 500 次参数更新，每 50 步验证一次，另含第 0 步。B 使用 `5e-6`；训练到 750 步对应 3 个 epoch。

## 6. 复现历史 BLIP 提交文件

使用已有预测复现最后一步：

```bash
python submit_adjacent_merged.py --out runs/reproduce_submission
```

脚本读取上一版 `test_fallback/submission.csv`，应用与验证集相同的相邻词合并规则，写出新 CSV 和改动清单。它核对官方列名、500 个唯一图片 ID、顺序、非空描述以及重复情况。

若要从 A200 权重重新进行测试集推理，按顺序运行：

```bash
python submit_rerank_a200.py
python submit_no_repeat_fallback.py
python submit_adjacent_merged.py
```

这三个命令的默认输出已在历史记录中存在，程序会拒绝覆盖。**完整推理复跑请使用独立的仓库副本**，在该副本里先把以下历史目录改名保存：

- `runs/blip_rerank_a200/test/`
- `runs/blip_rerank_a200_no_repeat3/test_fallback/`
- `runs/blip_rerank_a200_no_repeat3/test_adjacent_merged/`

保持父目录和其他验证记录的位置。为副本准备数据和权重：

```text
runs/blip_steps_a/step_200/decoder_last2.pt
```

该文件可从原机器复制，也可由第 5 节重新训练得到。重训后先检查新结果，避免把新权重当作原来的实测权重。现有原始 checkpoint 存在时保留它。

三个脚本依次生成全部候选、重生成剩余 3 张重复图片、合并剩余 2 条描述中的相邻重复词。最后一个脚本支持 `--out`；前两个历史脚本使用固定路径。各阶段都会按官方样例检查输出。

## 7. 可选 CLIP 验证

现有候选和结果位于 `runs/blip_word_completion/`、`runs/blip_clip_completion/`。重新评分需要另外缓存：

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="openai/clip-vit-base-patch32",
    revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    allow_patterns=["*.json", "*.txt", "pytorch_model.bin"],
)
PY
```

在独立工作副本将 `runs/blip_clip_completion/` 改名保存后运行 `python validate_clip_completion.py`。它只对既有候选评分，保持 BLIP 和 CLIP 权重冻结。参考描述只用于选句完成后的 BLEU 计算。

验证和分析脚本各有固定输入路径；部分分析会重写其输出，因此进一步研究前先查看 [代码导航](CODE_MAP.md) 并使用独立工作副本。

## 上游来源与复用选择

| 来源 | 用途 | 许可与兼容性 |
|---|---|---|
| [Hugging Face Transformers](https://github.com/huggingface/transformers) | 使用已有 BLIP/CLIP 实现，保留当前训练和验证脚本 | Apache-2.0，当前实测 4.54.1 |
| [官方图像描述示例](https://github.com/huggingface/transformers/blob/main/docs/source/en/tasks/image_captioning.md) | 对照图像预处理、训练与生成接口 | 随 Transformers 源码许可 |
| [Salesforce BLIP](https://github.com/salesforce/BLIP) | 原论文与实现来源 | BSD-3-Clause；原仓库依赖 Transformers 4.15.0，与当前环境不同 |
| [BLIP-base 模型卡](https://huggingface.co/Salesforce/blip-image-captioning-base) | 预训练权重与模型说明 | 模型卡标注 BSD-3-Clause |
| [OpenAI CLIP](https://github.com/openai/CLIP) | 图像与文本相似度的依据 | MIT；本项目使用 Transformers 加载其权重 |

现有 Transformers 路线已经跑通。继续复用这些接口，避免引入旧 BLIP 仓库的另一套训练依赖。

## 文件保存范围与限制

Git 保存代码、一份解压数据、固定划分、小型指标、生成文字和纯曲线图。重复 ZIP、模型 checkpoint、缓存和本机配置留在本地。因此 GitHub 备份不包含训练权重，A200 的 `decoder_last2.pt` 需要单独备份或重新训练。

本次建库验证了 CPU 复算和最终 CSV 合并；没有重跑完整 GPU 训练，也没有在全新 Conda 环境安装所有依赖。实际显存和生成结果以使用的软硬件为准。本地比较范围详见 [实验解释](EXPERIMENTS.md#解释范围)。
