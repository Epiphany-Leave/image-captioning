# Florence-2 Large：从训练到测试预测（F20–F23）

最终采用 **F23 Joint：双模型逐词联合解码，5 束搜索，长度惩罚 0.8**。公开榜 0.44421，对应 [500 行测试预测](../runs/florence_large/f23/submission.csv)。[验证结果](../runs/florence_large/f23/validation.csv) 可离线复算，无需模型或 GPU。

| 实验及预测列 | 本地 BLEU-4（0–100） | 公开榜（0–1） |
|---|---:|---:|
| F20 监督学习 `mle` | 42.3747 | — |
| F20 句级强化 `rloo`，3 束 | 43.4309 | 0.42991 |
| F21 同一权重 `short`，3 束、长度惩罚 0.6 | 43.8037 | — |
| F21 同一权重 `beam5`，5 束 | 44.1735 | 0.42528 |
| F22 第二模型 `mle`，5 束 | 42.6861 | — |
| F22 批量奖励 `rloo`，5 束 | 43.7979 | — |
| F22 双模型 `joint`，5 束 | 43.9821 | — |
| F23 同机复跑 F20 `A3`，3 束 | 42.8129 | — |
| F23 同机复跑 F20 `A5`，5 束 | 43.6084 | — |
| F23 重训第二模型 `B5`，5 束 | 44.1158 | — |
| F23 五折逐图选句 `adaptive` | 44.3719 | — |
| **F23 联合解码 `joint`，5 束** | **44.5526** | **0.44421** |

公开榜分数来自三次 Large 方案的提交反馈，只覆盖约 10% 的测试图。私榜结果未知。验证图被多次用于选型，按图配对抽样区间不含模型选择、训练种子和硬件差异，不能当作线上成绩的预测区间。

## 数据和训练

沿用[固定划分](../runs/fixed_caption/split.csv)：课程标注图 2,000 张训练、500 张验证，每图五句。另有 500 张无标注测试图。对 [Flickr8k 扩充数据](https://github.com/jbrownlee/Datasets/releases/tag/Flickr8k) 先按图片 ID、文件摘要和感知哈希排除与课程图片重合或疑似重复的样本，再只读取入选训练图的描述。新增 5,090 张，共 7,090 张、35,450 对图文。名单和排除记录随训练产物保存为 `split_audit.json`。复现前请确认使用场景允许外部数据。

- **F20**：从 [Florence-2-large-ft 固定版本](https://huggingface.co/florence-community/Florence-2-large-ft/tree/26b734a54fdfbf9c398351eedfabb7f27fc470b7) 开始，种子 42。监督阶段每图五句共享编码，同时更新视觉投影与解码器最后两层，1,773 步、峰值学习率 2e−5、标签平滑 0.1。随后冻结投影，用 RLOO（每句奖励减去同图其他三句的平均奖励）更新末两层 444 步，学习率 2e−6。温度 0.6、top-p 0.9，KL 约束与参考句交叉熵权重各 0.1。相对监督端点提高 1.0562 分，95% 配对区间 [0.089, 1.993]。
- **F21**：固定 F20 端点，分别改变长度惩罚、束数，或融合监督和强化端点。5 束相对 3 束改写 158 张图，提高 0.7426 分，区间 [−0.190, 1.800]，不足以说明一定更好。两种融合均低于 3 束基线。
- **F22**：种子 2026 从底座独立训练。奖励改为候选对整批 BLEU 的边际贡献：固定其他图片的描述，替换当前候选，在四组背景上取平均。联合生成时两模型分别投影和编码，在同一前缀上等权平均下一词的对数概率。相对 F20 的 5 束结果下降 0.1914 分，区间 [−1.081, 0.639]。训练种子和奖励都变了，不能据此单独判断奖励优劣。

## F23：为什么选联合解码

模型 A 沿用 F20 的句级奖励权重。模型 B 按 F22 的批量奖励配置从底座重训，**不是历史 F22 的同一份权重**。两套模型使用相同的 7,090 张训练图，分别通过自己的视觉投影与编码器路径。每步给定相同的已生成前缀，将两套下一词对数概率等权平均并归一化，再进行一次联合束搜索。限制重复三元组，最多生成 32 个新标记。未平均模型参数。

另一条路线 `adaptive` 在生成后才选句。用两套模型的句子概率、CLIP 图文相似度、候选间的词组共识和训练语料词频等特征，拟合替换首选句时的语料 BLEU 增量。500 张验证图按图分五折，每次只用另外四折的参考和背景统计训练排序器。每图所有候选留在同一折。独立解码首句不一定等于多候选的第一句，缺失时补入并重新打分。最终联合解码不依赖排序器或 CLIP。

同机比较中，Joint 高于 A5 0.9442 分，按图配对重采样 5,000 次的 95% 区间为 [0.0829, 1.6989]。Joint 比 `adaptive` 高 0.1807 分，区间为 [−1.1323, 1.2832]，不足以证明普遍领先。选用 Joint 是因为它在这批图上得分最高，也无需用验证参考训练额外的选句器。`metrics.json` 中的 `adaptive_gate_passed` 和 `adaptive_vs` 只描述选句对照，并非联合方案的检验。

F23 在 A100 上复跑的 A3、A5 与历史版本分数不同，不能把本次复跑值当作历史提交的验证分。模型权重摘要、软件版本和推理设置见 [config.json](../runs/florence_large/f23/config.json)，公开榜反馈及原始 CSV 的 SHA-256 见 [metrics.json](../runs/florence_large/f23/metrics.json)。公开榜成绩不能由验证集推算。

## 在 Colab 复现

使用独立 GPU 运行时，优先 L4，临时盘至少留 10 GB。笔记本使用 Transformers 5.8.0 和 SacreBLEU 2.6.0，不要混用仓库旧版 BLIP 环境。第一步会下载[固定版本的课程数据](https://github.com/Epiphany-Leave/image-captioning/tree/c5f4a8f003e6ce181709f4e558a34e1ce0dd7963)、外部数据及模型。权重包不纳入 Git，只加载自己生成或可信来源的包。

1. [F20 训练](../notebooks/F20_Colab.ipynb)：运行全部，下载 `/content/F20_v1/F20_SAVE.zip`，其中含监督和强化两份增量权重。使用同一虚拟机时可只重启 Python 会话释放显存。若换实例，将完整包放在 `/content/F20_SAVE.zip`。
2. [F23 最终实验](../notebooks/F23_Colab.ipynb)：使用新实例和自己的 F20 包，建议 A100、临时盘至少 12 GB。笔记本会训练 B 并生成本轮 `F22_SAVE.zip`，然后完成五路评估和测试预测。不需要先跑 F21 或历史 F22。下载 `/content/F23_SAVE.zip`；公开版内 `submission.csv` 为 Joint，`adaptive_submission.csv` 为选句对照。**原始实验包**的 `submission.csv` 是选句结果，实际提交按 `test_pool.json` 的 `info.ids` 顺序逐图取 `rows[i].main[3]`。仓库中的发布文件已与该列核对。
3. 可选：[F21 解码对照](../notebooks/F21_Colab.ipynb) 与 [F22 第二模型训练](../notebooks/F22_Colab.ipynb) 各自只依赖 F20 包，不必按顺序执行。不同训练产物的权重摘要和分数可能变化；校验使用所提供包内的记录，不要求重训恰好复现历史数值。

只想复跑 F20 单模型时，用 [单模型导出笔记本](../notebooks/Submission_Colab.ipynb)，`BEAMS` 可选 3 或 5。它不生成 Joint。

## 不加载模型复算验证成绩

[结果目录](../runs/florence_large/) 每个实验包含 `config.json`、`metrics.json` 和 `validation.csv`。F21 配置记录六个推理分支，F22 的 `F20_beam5` 是同机复跑的对照。CSV 的 `ref1` 至 `ref5` 是验证参考，不是测试标签。安装 `sacrebleu==2.6.0` 后，从仓库根目录运行：

```python
import csv, json
from pathlib import Path
from sacrebleu.metrics import BLEU

metric = BLEU(tokenize='13a', lowercase=False, smooth_method='exp', effective_order=False)
for tag in ('f20', 'f21', 'f22', 'f23'):
    root = Path('runs/florence_large') / tag
    with (root / 'validation.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    refs = [[r[f'ref{i}'] for r in rows] for i in range(1, 6)]
    report = json.loads((root / 'metrics.json').read_text(encoding='utf-8'))
    scores = report.get('scores', report)
    for key in ('mle', 'rloo') if tag == 'f20' else scores:
        score = metric.corpus_score([r[key] for r in rows], refs).score
        assert abs(score - scores[key]['bleu']) < 1e-6
        print(tag, key, round(score, 4))
```
