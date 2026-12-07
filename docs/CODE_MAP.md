# 代码导航

所有命令从仓库根目录执行。先阅读一条主线，再按需要查看研究扩展。

| 学习阶段 | 脚本 | 主要问题 |
|---|---|---|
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
| Florence 轻量微调与评估 | `finetune_florence.py` | 怎样冻结编码器、只训练末两层并复现验证和测试预测？ |
| BLIP 测试集输出 | `submit_rerank_a200.py` → `submit_no_repeat_fallback.py` → `submit_adjacent_merged.py` | 怎样复现原 BLIP 提交流程？ |

## 三个容易混淆的概念

- **权重**：训练学到的参数。A200 是第 200 次优化器更新后的参数。
- **解码**：固定参数后，选择下一个词并组成句子的方法。改变 beam 或 length penalty 不会训练模型。
- **后处理**：对已经生成的文字做规则处理，例如合并相邻重复词、首字母大写。

CLIP 选句是让另一个冻结模型给“图片与候选句是否相配”打分，然后选候选。这里没有把完整描述重新输入 BLIP，让它循环重写一遍。
