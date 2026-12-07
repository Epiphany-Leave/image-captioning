# 仓库文件的保留范围

## 保留的内容

- 源代码、运行说明和 `AGENTS.md`：其他使用者及 agents 的入口。
- `data/flickr8k_dataset/`：一份解压的图片、标注和提交样例。
- `runs/fixed_caption/{metrics.json,split.csv}`：固定划分与低成本参照。
- `runs/blip_base/metrics.json` 及验证预测：预训练权重版本、评分对照和训练所需元信息。
- A/B、种子、解码实验的指标与验证预测：解释为什么选定 A200，并供现有分析脚本复算。
- A200 候选、去重复、CLIP 和格式对照：复现历史 BLIP 验证与测试 CSV 的输入。
- [Florence 实验产物](../runs/florence_last2_seed42/)：零样本/微调指标、训练曲线数据、验证预测、对照统计及当前 500 条测试预测。可按 [复现说明](FLORENCE.md)重新生成；本仓库不跟踪基础或微调权重。

这些基线与中间结果有下游读取关系，清理前应检查引用。缓存和下载权重不在 Git 中。

## 已从当前版本移出的旧输出

| 文件 | 处理理由 |
|---|---|
| `runs/fixed_caption/submission.csv` | 旧固定句提交已被后续方案取代 |
| `runs/blip_base/submission.csv` | 旧直接生成提交已被后续方案取代 |
| `runs/blip_last2/submission.csv` | 旧一轮微调提交已被后续方案取代 |
| `runs/blip_last2_beam3/submission.csv` | 旧解码提交已被后续方案取代 |
| `runs/blip_last2_beam3_lp0/submission.csv` | 旧解码提交已被 A200 流程取代 |
| `runs/blip_steps_b/learning_curves_ab.png` | 保留延长 B 至 750 步的最终对照图 |
| `submit_blip_beam3.py` | 旧单策略入口后来由 BLIP 候选流程取代 |
| `runs/blip_last2/validation_predictions.csv` | 500 条内容已完整保存在 beam 对照中 |
| `runs/blip_steps_b/peak_comparison.json` | 保留延长至 750 步后的最终峰值报告 |
| `runs/blip_steps_a/learning_curves.png` | 保留最终 A/B 联合曲线即可 |

这些旧输出在原机器上保留并加入忽略规则。其余基线代码和用于复算的验证记录继续保留。

## 本地文件

`__pycache__/` 是 Python 可重新生成的缓存，可以删除。模型 checkpoint 保留在原机器，未在本次清理中删除。ZIP 是从仓库数据打包生成的本地输入，避免在远程重复保存。当前输入路径统一由固定句模块的 ARCHIVE 常量指定为 data/image_captioning.zip；历史指标中的归档文件名保留当时记录。

公开分支历史已清理参赛链接，并从所有历史版本移除上述冗余文件。原历史以本地离线备份保存；其他人已有的旧克隆应重新克隆，避免把旧历史重新合入。
