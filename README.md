# 图像文字生成

输入一张图片，生成一句英文描述。项目围绕“先理解微调，再用对照实验改进模型”展开，运行环境是 WSL Ubuntu、Python 3.11 和 RTX 5060 8 GB。

**BLIP 对照基准采用种子 42 的 A200 权重**（学习率 `1e-5`，训练 200 次参数更新，只更新文本解码器最后两层）。在此基础上比较解码、去重复、格式处理与冻结 CLIP 选句。

**当前最佳单模型：Florence-2-base-ft。** 只微调解码器最后两层，500 张固定验证图 BLEU-4 从 31.18 提至 **39.46**。见 [Florence 实验与复现](docs/FLORENCE.md)。

## 从哪里开始

- 复现最佳单模型：[Florence 独立环境、训练、验证和生成测试 CSV](docs/FLORENCE.md)。
- 学习历史基线：[BLIP/CLIP 实验](docs/EXPERIMENTS.md)与[原流程复现](docs/REPRODUCE.md)。
- 查找脚本和输入：[代码导航](docs/CODE_MAP.md) · [数据说明](data/README.md) · [协作约定](AGENTS.md)。

```mermaid
flowchart TD
    A[有标注图片：每图 5 条参考] --> B[按图片固定划分]
    B --> C[2000 张训练图片]
    B --> D[500 张验证图片]
    C --> E[Florence：只微调解码器末两层]
    C --> F[历史对照：BLIP-A200]
    E --> G[对验证图生成描述]
    F --> G
    D --> G
    D --> H[与每图 5 条参考计算 BLEU-4]
    G --> H
    E --> J[对 500 张无标注测试图生成描述]
    I[无标注测试图片] --> J
    J --> K[按官方样例核对 ID 和顺序]
    K --> L[输出测试预测 CSV]
```

## 固定验证集结果

同一批 500 张验证图，每图 5 条参考。BLEU-4 衡量词语片段与参考描述的匹配程度，**不是正确率**。原格式与统一首字母/句末标点分别报告，避免把格式增益算成模型改进。

| 方法 | 原格式 BLEU-4 | 统一格式 BLEU-4 |
|---|---:|---:|
| BLIP-A200 + 去重复（历史基线） | 27.5043 | 35.0026 |
| Florence-2-base-ft，零样本 | 31.1686 | 31.1768 |
| GIT 最佳单模解码（Y4a） | 32.6573 | 36.7495 |
| BLIP + 两个 GIT 检查点融合（Y5） | 33.4411 | 38.0274 |
| **Florence-2-base-ft，微调末两层** | **39.4573** | **39.4573** |

GIT 和融合是[组员分支的实验结果](https://github.com/EVENYYF/image-captioning/blob/e5a286cef47f2cced5f4feb8b9e0573fd3ef9582/docs/YIFAN_EXPERIMENTS.md)，不是本仓库中的新训练。比较模型大小、训练量和推理成本，见[精度与复杂度对照](docs/COMPLEXITY.md)。更多基线、评分配置和结论边界见 [BLIP/CLIP 实验](docs/EXPERIMENTS.md)与 [Florence 实验](docs/FLORENCE.md)。

## 当前测试预测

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
