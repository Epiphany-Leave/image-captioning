# 图像文字生成

输入一张图片，生成一句英文描述。**最终提交 [F23 Joint](runs/florence_large/f23/submission.csv) 的公开榜成绩为 0.44421**，比此前最高的 F20 提高 0.01430。两套独立训练的 Florence-2-large-ft 在同一前缀上联合预测下一个词，采用 5 束搜索。固定 500 张验证图的语料级 BLEU-4 为 **44.5526**。公开榜只覆盖部分测试图，私榜成绩与最终排名未知。

**BLIP 对照基准采用种子 42 的 A200 权重**（学习率 `1e-5`，训练 200 次参数更新，只更新文本解码器最后两层）。在此基础上比较解码、去重复、格式处理与冻结 CLIP 选句。

**仅用课程数据的对照：Florence-2-base-ft（F5b）。** 微调解码器末两层并进行 RLOO 序列对齐，固定验证集 BLEU-4 为 41.0938（无缓存直推 40.9669）。Large 方案同时改变了底座、训练数据和可训练参数，分差不能单独归因于模型规模。

## 从哪里开始

- **最终方案**：[F20–F23 实验与复现](docs/FLORENCE_LARGE.md) · [F23 Colab 笔记本](notebooks/F23_Colab.ipynb) · [五路逐图预测与指标](runs/florence_large/f23/)。
- **课程数据对照**：[Florence-2 单模型优化日志（F0–F6）](docs/YIFAN_FLORENCE_EXPERIMENTS.md) · [Florence 基础环境与复现](docs/FLORENCE.md)。
- **课程报告与参考文献**：[课程报告素材索引与学术参考文献](docs/REPORT_GUIDE.md)（按章节映射全部证据、图表与已核验论文）。
- **跨代对照与复杂度权衡**：[精度与复杂度对照](docs/COMPLEXITY.md) · [BLIP/CLIP 实验](docs/EXPERIMENTS.md) · [LSTM / GIT / MBR 历史归档（Y0–Y5）](docs/YIFAN_EXPERIMENTS.md)。
- **脚本与工程规范**：[代码导航](docs/CODE_MAP.md) · [原 BLIP 流程复现](docs/REPRODUCE.md) · [数据说明](data/README.md) · [协作约定](AGENTS.md)。

```mermaid
flowchart TD
    A[有标注图片：每图 5 条参考] --> B[按图片固定划分]
    B --> C[2000 张训练图片]
    B --> D[500 张验证图片]
    C --> E[Florence Base：微调解码器末两层]
    C --> M[Florence Large：微调末两层与视觉投影，再冻结投影进行 RLOO]
    X[过滤后的外部训练图 5090 张] --> M
    M --> N[F23：句级与批量奖励模型逐词联合解码]
    N --> G
    N --> J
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

Large 方案在课程训练图之外增加了 5,090 张排重后的 Flickr8k 图片。以下为三次 Large 提交，均使用同一固定验证集；下方的历史基线只使用课程训练集微调。

| 方案 | 验证 BLEU-4（0–100） | 公开榜（0–1） |
|---|---:|---:|
| F20 单模型，3 束 | 43.4309 | 0.42991 |
| F21 同一模型，5 束 | 44.1735 | 0.42528 |
| **F23 双模型联合，5 束** | **44.5526** | **0.44421** |

### 课程数据基线

同一批 500 张验证图，每图 5 条参考。BLEU-4 衡量词语片段与参考描述的匹配程度，**不是正确率**。原格式与统一首字母/句末标点分别报告，避免把格式增益算成模型改进。

| 方法 | 原格式 BLEU-4 | 统一格式 BLEU-4 |
|---|---:|---:|
| 常数基线（`fixed_caption`） | 5.1773 | 5.1773 |
| ResNet50 + 注意力 LSTM（Y3，从头训解码器） | 17.3179 | 22.9136 |
| BLIP-A200 + 去重复（历史基线） | 27.5043 | 35.0026 |
| Florence-2-base-ft，零样本 | 31.1686 | 31.1768 |
| GIT 最佳单模解码（Y4a） | 32.6573 | 36.7495 |
| BLIP + 两个 GIT 检查点融合（Y5，601M） | 33.4411 | 38.0274 |
| Florence-2-base-ft，微调末两层基线（BF16, `3:1.0`） | 39.4573 | 39.4573 |
| Florence-2-base-ft，纯 FP32 + 解码优化（F1b, `3:0.8`） | 40.5832 | 40.5832 |
| **Florence-2-base-ft，末两层 + RLOO + `3:0.8`（F5b，预注册 `seed=42`）** | **41.0938** *(直推 40.9669)* | **41.0938** *(直推 40.9669)* |
| **Florence-2-base-ft，独立三种子复核均值（F6，`seed=42/43/44`）** | **40.79 ± 0.40** *(直推 40.80 ± 0.33)* | **40.79 ± 0.40** *(直推 40.80 ± 0.33)* |

![Florence-2 单模型优化路径与 RLOO 对齐机理总结](runs/yifan_florence_final_submission/learning_curves_florence_summary.png)

LSTM / GIT / MBR 历史对照详见本仓库已归档的 [Y0–Y5 实验日志](docs/YIFAN_EXPERIMENTS.md)；Florence-2 系统优化、消融与三种子复核详见 [F0–F6 实验日志](docs/YIFAN_FLORENCE_EXPERIMENTS.md)。比较模型大小、训练量和推理成本，见 [精度与复杂度对照](docs/COMPLEXITY.md)；更多基线、评分配置和结论边界见 [BLIP/CLIP 实验](docs/EXPERIMENTS.md) 与 [Florence 基础复现](docs/FLORENCE.md)。

## 测试预测

- **最终提交**：[F23 Joint 原始 CSV](runs/florence_large/f23/submission.csv) · [成绩与文件摘要](runs/florence_large/f23/metrics.json)。使用双模型的联合输出，不是 CLIP 辅助的逐图选句版本。
- **F20 单模型对照**：[独立导出笔记本](notebooks/Submission_Colab.ipynb) 读取自行训练的 `F20_SAVE.zip`。

- **F5b（`seed=42`）**：[Base 测试预测 CSV](runs/yifan_florence_final_submission/submission.csv) · [核验指标](runs/yifan_florence_final_submission/metrics.json)。`41.09 / 40.97` 为本地固定验证集 BLEU-4，非测试分。
- **历史对照提交保留**：[Florence 基础微调测试预测](runs/florence_last2_seed42/submission.csv)（验证 `39.46`）与 [原 BLIP-A200 提交文件](runs/blip_rerank_a200_no_repeat3/test_adjacent_merged/submission.csv)（验证原格式 `27.50`）保留供回溯对照。

## 仓库结构

```text
.
├── README.md
├── AGENTS.md              # agents 的项目规则
├── requirements.txt
├── docs/                  # 实验解释、运行步骤、代码导航
├── notebooks/             # F20–F23 Colab 训练、验证和测试预测
├── *.py                   # 可直接运行、互相复用的实验脚本
├── data/                  # 图片、英文标注、提交样例与说明
└── runs/                  # 固定划分、小型指标、预测和训练曲线
```

运行命令时将工作目录设为仓库根目录。源码保留现有导入关系；实验输出集中在 `runs/`。仓库包含一份约 416 MB 的解压数据。模型权重、重复 ZIP、缓存及额外错例拼图保存在本地。

Large 笔记本会在 Colab 自动下载固定版本的数据。运行旧版脚本时先按 [数据说明](data/README.md) 生成本地 ZIP。已精简的文件和保留理由见 [文件整理说明](docs/REPOSITORY.md)。

## 来源与参考文献

- **核心预训练模型**：[Florence-2-base-ft](https://huggingface.co/florence-community/Florence-2-base-ft/tree/0b03b6f15a4a211370fb204aee4e7dd48887ea37)（[Florence-2 论文](https://arxiv.org/abs/2311.06242)）、[Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base)（[BLIP 论文](https://arxiv.org/abs/2201.12086)）、[microsoft/git-base-coco](https://huggingface.co/microsoft/git-base-coco)（[GIT 论文](https://arxiv.org/abs/2205.14100)）、[openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)（[CLIP 论文](https://arxiv.org/abs/2103.00020)）。
- **核心算法与评测论文**：[Show, Attend and Tell](https://arxiv.org/abs/1502.03044)、[SCST](https://arxiv.org/abs/1612.00563)、[RLOO](https://arxiv.org/abs/2402.14740)、[GRPO / DeepSeekMath](https://arxiv.org/abs/2402.03300)、[SacreBLEU](https://arxiv.org/abs/1804.08771)。
- 完整学术文献列表、章节素材索引与依赖版本见 [课程报告素材索引与参考文献](docs/REPORT_GUIDE.md) 及 [复现说明](docs/REPRODUCE.md#上游来源与复用选择)。

## 已知限制

本地分数适用于记录的固定划分、分词、大小写和标点配置。验证集已用于多轮选择，小幅提升可能包含选择偏差。CLIP 补全当前只改变了 1 张验证图片，尚不足以证明普遍有效。更换软硬件可能改变训练和生成结果，仓库记录的是指定环境的实测结果。
