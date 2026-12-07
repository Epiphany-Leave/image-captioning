# 图像文字生成

输入一张图片，生成一句英文描述。项目围绕“先理解微调，再用对照实验改进模型”展开，运行环境是 WSL Ubuntu、Python 3.11 和 RTX 5060 8 GB。

**BLIP 对照基准采用种子 42 的 A200 权重**（学习率 `1e-5`，训练 200 次参数更新，只更新文本解码器最后两层）。在此基础上比较解码、去重复、格式处理与冻结 CLIP 选句。

**当前最佳单模型：Florence-2-base-ft。** 只微调解码器最后两层，500 张固定验证图 BLEU-4 从 31.18 提至 **39.46**。见 [Florence 实验与复现](docs/FLORENCE.md)。

## 从哪里开始

1. 阅读 [实验结果与下一步](docs/EXPERIMENTS.md)，分清模型进步和文字格式带来的分数变化。
2. 按 [环境、数据与复现步骤](docs/REPRODUCE.md) 准备本地数据并运行。
3. 按 [代码导航](docs/CODE_MAP.md) 找到对应阶段的脚本。
4. 由其他 agents 接手时，先读 [AGENTS.md](AGENTS.md)。

```mermaid
flowchart TD
    A[官方图片与五条参考描述] --> B[固定图片划分 split.csv]
    B --> C[2000 张训练图片]
    B --> D[500 张验证图片]
    C --> E[BLIP-base 仅微调解码器最后两层]
    E --> F[A200 权重]
    F --> G[生成多种解码候选]
    G --> H[默认选句与去重复]
    H --> I[剩余重复句重新生成与相邻重复词合并]
    I --> J[验证集 BLEU 与错例检查]
    D --> J
    I --> K[测试集 500 条英文描述]
    K --> L[核对官方列名、图片 ID 与顺序]
    L --> M[submission.csv]
    I --> N[研究分支：CLIP 修正与输出格式对照]
    N --> J
```

## 已验证结果

统一使用 500 张验证图片、每图 5 条参考描述。BLEU-4（衡量生成句子与参考描述中词语片段的匹配程度）按 0–100 展示，**它不是正确率**。

| 方法 | 本地 BLEU-4 | 结果位置 |
|---|---:|---|
| 固定句基线 | 5.1773 | `runs/fixed_caption/` |
| BLIP-base 直接生成，贪心解码 | 18.4903 | `runs/blip_base/` |
| A200，beam=3，length_penalty=0 | 27.2984 | `runs/blip_steps_a/` |
| A200 + 去重复、局部重生成、相邻词合并 | 27.5043 | `runs/blip_rerank_a200_no_repeat3/` |
| 上一行 + CLIP 自动补全选句 | 27.5407 | `runs/blip_clip_completion/` |
| Florence-2-base-ft，零样本 | 31.1686 | `runs/florence_last2_seed42/zero_shot_metrics.json` |
| **Florence-2-base-ft，微调最后两层** | **39.4573** | `runs/florence_last2_seed42/` |

上述表格保留原始输出格式。大小写和句末标点的单独对照见 [实验结果](docs/EXPERIMENTS.md)。

## 当前提交文件

[Florence 测试预测 CSV](runs/florence_last2_seed42/submission.csv)：500 条非空英文描述、`image_id,caption` 两列，图片 ID 与顺序按官方样例排列。39.4573 是本地验证 BLEU-4，不是测试分；此文件未向评分平台提交。

[原 BLIP-A200 提交文件](runs/blip_rerank_a200_no_repeat3/test_adjacent_merged/submission.csv) 保留供对照。

## 仓库结构

```text
.
├── README.md
├── AGENTS.md              # agents 的项目规则
├── requirements.txt
├── docs/                  # 实验解释、运行步骤、代码导航
├── *.py                   # 可直接运行、互相复用的实验脚本
├── data/                  # 图片、英文标注、提交样例与说明
└── runs/                  # 固定划分、小型指标、预测和训练曲线
```

运行命令时将工作目录设为仓库根目录。源码保留现有导入关系；实验输出集中在 `runs/`。仓库包含一份约 416 MB 的解压数据。模型权重、重复 ZIP、缓存及额外错例拼图保存在本地。

克隆后先按 [数据说明](data/README.md) 生成本地 ZIP，再运行现有脚本。已精简的文件和保留理由见 [文件整理说明](docs/REPOSITORY.md)。

## 来源

采用 [Hugging Face Transformers 的 BLIP 接口](https://huggingface.co/docs/transformers/model_doc/blip) 和 [Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base)，思路参考 [BLIP 论文](https://arxiv.org/abs/2201.12086)。CLIP 修正使用 [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)。

复用选择、依赖许可与环境版本见 [复现说明](docs/REPRODUCE.md#上游来源与复用选择)。

## 已知限制

本地分数适用于记录的固定划分、分词、大小写和标点配置。验证集已用于多轮选择，小幅提升可能包含选择偏差。CLIP 补全当前只改变了 1 张验证图片，尚不足以证明普遍有效。更换软硬件可能改变训练和生成结果，仓库记录的是指定环境的实测结果。
