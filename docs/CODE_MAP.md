# 代码导航

[当前 Large 路线](FLORENCE_LARGE.md)在独立的 Colab GPU 环境运行：[F20 训练](../notebooks/F20_Colab.ipynb) → [F23 双模型训练、验证与最终导出](../notebooks/F23_Colab.ipynb)。可选对照：[F21 解码](../notebooks/F21_Colab.ipynb)、[历史 F22 集成](../notebooks/F22_Colab.ipynb)、[单模型导出](../notebooks/Submission_Colab.ipynb)。下表是历史路线，从仓库根目录执行；[Base 环境](FLORENCE.md)与 [BLIP/CLIP 环境](REPRODUCE.md)分开。

| 学习阶段 | 脚本 | 主要问题 |
|---|---|---|
| 最终单模型优化（F0–F6） | `analyze_florence_errors.py`、`train_florence_exp.py`、`train_florence_scst.py`、`plot_florence_summary.py` | Florence-2 错例诊断、纯 FP32 监督消融（范围/LoRA/EMA/解码）、SCST vs RLOO 序列对齐、3 种子复核与最终测试 CSV 生成（见 [F0–F6 日志](YIFAN_FLORENCE_EXPERIMENTS.md)）。 |
| Florence 基础微调 | `finetune_florence.py` | 分别运行 `train`、`eval`、`test`：微调末两层（BF16 基线 `39.46`）、评分验证图、生成无标签测试 CSV。 |
| 历史跨代对照（Y0–Y5） | `analyze_dataset_and_errors.py`、`train_sat_lstm.py`、`train_git.py`、`eval_git_decoding.py`、`eval_mbr_ensemble.py`、`eval_final_mbr.py` | 数据体检、经典 ResNet50+注意力 LSTM、GIT-base 消融与 BLIP+GIT 跨架构 MBR 融合（见 [Y0–Y5 日志](YIFAN_EXPERIMENTS.md)）。 |
| 数据与固定句 | `fixed_caption.py` | 图片、5 条参考描述和 train/validation 如何对应？ |
| 预训练基线 | `blip_baseline.py` | 图片怎样变成描述，BLEU 如何计算，CSV 怎样写出？ |
| 轻量微调 | `finetune_blip.py` | 哪些参数更新，损失怎样反向传播，如何保存最后两层？ |
| 定期验证 | `step_validation.py` | 为什么训练损失下降时，验证分数仍可能下降？ |
| 解码对照 | `validate_blip_beams.py`、`validate_length_penalty.py` | 保持权重不变，怎样比较生成策略？ |
| 学习率与种子 | `plot_step_curves.py`、`analyze_lr_peaks.py`、`compare_training_seeds.py` | 提升是否稳定，峰值是否只是出现得更晚？ |
| 生成候选 | `generate_rerank_candidates.py` | 同一图片能否得到多个有用描述？ |
| 候选重排 | `score_rerank_images.py`、`evaluate_reranking.py` | 模型打分高的句子是否更贴合图片？ |
| 限制重复 | `compare_no_repeat_trigrams.py`、`validate_adjacent_words.py` | 哪种重复处理影响最小？ |
| 自动补全 | `validate_word_completion.py`、`validate_clip_completion.py` | 候选从哪里来，BLIP 与 CLIP 如何选句？ |
| 格式对照 | `validate_output_format.py` | 大小写和标点各自影响多少分？ |
| BLIP 测试集输出 | `submit_rerank_a200.py` → `submit_no_repeat_fallback.py` → `submit_adjacent_merged.py` | 怎样复现原 BLIP 提交流程？ |

## 三个容易混淆的概念

- **权重**：训练学到的参数。A200 是第 200 次优化器更新后的参数。
- **解码**：固定参数后，选择下一个词并组成句子的方法。改变 beam 或 length penalty 不会训练模型。
- **后处理**：对已经生成的文字做规则处理，例如合并相邻重复词、首字母大写。

CLIP 选句是让另一个冻结模型给“图片与候选句是否相配”打分，然后选候选。这里没有把完整描述重新输入 BLIP，让它循环重写一遍。
