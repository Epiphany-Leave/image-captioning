# 课程报告素材索引与参考文献

**最终实验**：[F20–F23 训练方案与结果](FLORENCE_LARGE.md) · [F23 逐图证据与提交文件](../runs/florence_large/f23/)。F23 Joint 验证 BLEU-4 为 44.5526，公开榜 0.44421。逐图选句为对照，未提交。将额外使用 5,090 张训练图的 Large 实验与下文只使用课程训练集的 Base 实验分列。

本页汇总团队仓库内所有可直接用于撰写课程报告与答辩演示的**章节素材映射、图表索引、严谨性自查要点**，以及经过核验的**学术参考文献与开源权重版本清单**。

---

## 1. 报告分章素材对照表

建议按“问题与口径 → 跨代模型演进 → 精度/复杂度取舍 → Florence-2 单模型深度优化 → 序列级强化对齐 → 稳健性复核与反思”组织正文，每一章均可直接对应到仓库内的可复查证据：

| 建议报告章节 | 核心内容与技术主线 | 主要参考文档 | 对应代码与机器可读证据 |
|---|---|---|---|
| **1. 问题定义、数据体检与评分口径** | Flickr8k 2,500 张标注图（每图 5 条英文描述，固定按图划分 2,000 训 / 500 验）+ 500 张无标注测试图；零重复图与长宽比核验；统一 `sacrebleu` corpus BLEU-4 口径；**揭示首字母大写与句末标点带来约 `+7.5` 分格式效应**，确立原格式与规范格式分开报告原则。 | [README.md](../README.md)<br>[data/README.md](../data/README.md)<br>[EXPERIMENTS.md](EXPERIMENTS.md)<br>[YIFAN_EXPERIMENTS.md](YIFAN_EXPERIMENTS.md)（Exp Y0） | `runs/fixed_caption/split.csv`<br>`runs/output_format_comparison/metrics.json`<br>`runs/yifan_eda_diagnosis/summary.json`<br>`validate_output_format.py` |
| **2. 跨代架构演进与精度–复杂度权衡** | 建立统一验证口径下的完整技术阶梯：**常数句（5.18）→ 经典 `ResNet50+Bahdanau 注意力 LSTM`（Y3, 22.91, 30.18M）→ 双塔交叉注意力 `BLIP-base`（A200 去重复 35.00, +CLIP 35.06）→ 单塔自回归 `GIT-base`（Y4a, 36.75）→ 三成员 MBR 融合（Y5, 38.03, 600.65M）→ `Florence-2-base-ft` 末两层微调（39.46, 231.44M 仅训 8.17%）**；结合同机显存/耗时小测解释为何放弃 601M 多模型融合、转向单模型深挖。 | [COMPLEXITY.md](COMPLEXITY.md)<br>[EXPERIMENTS.md](EXPERIMENTS.md)<br>[FLORENCE.md](FLORENCE.md)<br>[YIFAN_EXPERIMENTS.md](YIFAN_EXPERIMENTS.md) | `train_sat_lstm.py`、`train_git.py`、`finetune_blip.py`、`finetune_florence.py`、`eval_final_mbr.py`<br>`runs/florence_last2_seed42/complexity_bench.json`<br>`runs/yifan_sat_lstm/metrics.json`<br>`runs/yifan_stage_c_final_mbr/metrics.json` |
| **3. 监督微调深入诊断与控制变量消融** | ① **BLIP 阶段规律**：恒定学习率后期复读、去重复流水线、CLIP 补全仅改 1/500 图的收益边界；<br>② **GIT 阶段发现**：排查 `transformers==4.54.1` 内置损失双左移缺陷、`length_penalty` 倒 U 曲线、解冻视觉层引发的**全局梯度裁剪挟持效应**（梯度范数 `~95` vs `~5.3`）；<br>③ **Florence-2 F0–F4 消融**：F0 错例诊断定位长句（`≥14` 词）掉分 `-9.6` 与训练平台；F1a 定位 Apple MPS `bfloat16` 编码器漂移（纯 FP32 提至 `40.20`）；F1b 解码扫描（`lp=0.8` 提至 `40.58`，验证束搜索诅咒）；F2–F4 拆解解冻层数、手写 LoRA（`0.82%` 参数）、EMA、短程退火证伪中间尖峰；**F4d `random1` vs `all5` 填补团队开放问题**（`all5` 净增 `+0.73`）。 | [EXPERIMENTS.md](EXPERIMENTS.md)<br>[YIFAN_EXPERIMENTS.md](YIFAN_EXPERIMENTS.md)（Exp Y1–Y4）<br>[YIFAN_FLORENCE_EXPERIMENTS.md](YIFAN_FLORENCE_EXPERIMENTS.md)（Exp F0–F4） | `analyze_florence_errors.py`<br>`train_florence_exp.py`<br>`runs/yifan_florence_diagnosis/diagnosis.json`<br>`runs/yifan_florence_f1b_decode_sweep/sweep.csv`<br>`runs/yifan_florence_f4d_last2_random1/metrics.json` |
| **4. 序列级强化对齐机理（核心创新点）** | 针对纯交叉熵微调在 `40.0–40.6` 触顶的曝光偏差（Exposure Bias）与训练/评测目标失配问题：<br>① **Exp F5a（反面机理对照）**：复现经典贪心基线 SCST，实证强预训练模型下采样奖励（`~0.25`）系统性低于贪心奖励（`~0.40`），引发持续负优势漂移与 KL 爆炸（`5.22`），验证分崩至 `27.16`（终值 `38.47`）；<br>② **Exp F5b（正向突破方案）**：引入组内留一零均值基线 **RLOO / 类 GRPO**（$K=4$，严格满足 $\sum_k A_{i,k}\equiv 0$）+ 冻结参考模型 KL 约束（Schulman k3 估计，$\beta=0.10$）+ 轻量 CE 锚定（`0.10`），仅用训练集 5 参考句计算奖励；KL 锁在 `0.013`，在**零额外推理参数与延迟**下将验证 BLEU-4 推至 **`41.0938`**（直推 **`40.9669`**），相对基线 `39.46` 配对 Bootstrap `+1.64`（95% CI `[+0.49, +2.64]`，`P=0.9985`）。 | [YIFAN_FLORENCE_EXPERIMENTS.md](YIFAN_FLORENCE_EXPERIMENTS.md)（Exp F5a–F5b） | `train_florence_scst.py`<br>`runs/yifan_florence_f5a_scst_last2/curve.csv`<br>`runs/yifan_florence_f5b_rloo_last2/metrics.json`<br>`runs/yifan_florence_final_submission/learning_curves_florence_summary.png` |
| **5. 多随机种子复核、定性案例与局限反思** | ① **Exp F6 稳健性复核**：3 组独立随机种子（`42 / 43 / 44`）全链路重跑 **3/3 全部胜出**，端到端无缓存直推均值 **`40.80 ± 0.33`**（最弱种子 `40.35` 仍领先基线 `+0.89`），且全部 0 重复 / 0 截断；<br>② **零泄露与预注册规范**：核查 3,000 图 0 字节重叠、特征缓存 0 跨分重叠、坚持提交预注册主种子 `seed=42`（不跨种子挑点）；<br>③ **定性正反案例**：对比 `runs/florence_last2_seed42/`、`runs/blip_rerank_a200_no_repeat3/` 与 `runs/yifan_florence_f5b_rloo_last2/` 逐图预测；<br>④ **局限性讨论**：验证集反复选型风险、BLEU 对高频模板的偏好（人类留一法 BLEU 仅 `22.83`）、跨硬件数值精度差异、无标注测试集无法直接观测真实测试分。 | [YIFAN_FLORENCE_EXPERIMENTS.md](YIFAN_FLORENCE_EXPERIMENTS.md)（Exp F6）<br>[COMPLEXITY.md](COMPLEXITY.md)<br>[README.md](../README.md#已知限制) | `runs/yifan_florence_f6_*/metrics.json`<br>`runs/yifan_florence_final_submission/submission.csv`<br>`runs/yifan_florence_final_submission/metrics.json`<br>`runs/yifan_florence_f5b_rloo_last2/validation_predictions.csv` |

---

## 2. 可直接引用的仓库图表与绘图脚本

| 图表文件 | 展示内容 | 对应绘图脚本 |
|---|---|---|
| [`runs/yifan_florence_final_submission/learning_curves_florence_summary.png`](../runs/yifan_florence_final_submission/learning_curves_florence_summary.png) | **主总结双联图**：(a) Florence-2 单模型系统优化路径（含 3 种子误差棒与前期 601M 融合基线对照）；(b) F5a 贪心 SCST 熵崩塌 vs F5b 零均值 RLOO 稳步攀升曲线。 | `plot_florence_summary.py` |
| [`runs/blip_steps_b750/learning_curves_ab.png`](../runs/blip_steps_b750/learning_curves_ab.png) | BLIP-base 学习率与步数对比曲线（展示“训练损失继续下降但验证 BLEU 反跌与复读飙升”）。 | `plot_step_curves.py` |
| [`runs/yifan_sat_lstm/learning_curves_sat.png`](../runs/yifan_sat_lstm/learning_curves_sat.png) | 经典 `ResNet50 + Bahdanau 注意力 + LSTM` 20 轮从头训练曲线（第 6 轮峰值 `22.91` 与小样本过拟合轨迹）。 | `train_sat_lstm.py` |
| *(可按需本地重绘)* | GIT 阶段 B 消融与梯度裁剪对比图、阶段 C 三代模型与 MBR 演进图。 | `plot_stage_b_ablations.py`<br>`plot_stage_c_summary.py` |

---

## 3. 报告写作严谨性自查要点

1. **统一并声明评价口径**：全文所有 BLEU-4 均在 `runs/fixed_caption/split.csv` 的 500 张固定验证图上按 `sacrebleu` 签名 `nrefs:5|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` 计算；**BLEU-4 不是分类准确率**，也不能直接与不同划分或不同分词器下的外部论文数值横向相比。
2. **区分格式增益与模型能力**：BLIP-A200 从原格式 `27.50` 到规范格式 `35.00` 的约 `+7.5` 分属于标点/大小写格式对齐，不能归因为视觉理解提升；Florence-2 微调后原格式与规范格式完全一致（`0` 差异），因此 `39.46 → 41.09` 为纯模型与解码/对齐增益。
3. **区分验证分与测试分**：500 张测试集无人工参考描述，因此 `41.09` / `40.80 ± 0.33` 均为本地验证集实测值；测试集输出仅做完整性（500 行、ID 顺序）与质量体检（0 重复、0 截断）。
4. **区分训练参数量、推理总参数量与实测速度**：仅微调 8.17% 参数降低了训练显存与过拟合风险，但推理仍需加载完整 231.44M 模型；且速度同时受输入分辨率（`768×768` vs `384×384`）和解码配置影响，不能仅凭参数量推断吞吐。

---

## 4. 学术参考文献（已核验）

### 4.1 数据集与自动评价指标

1. **Hodosh, M., Young, P., & Hockenmaier, J.** (2013). *Framing Image Description as a Ranking Task: Data, Models and Evaluation Metrics*. Journal of Artificial Intelligence Research (JAIR), 47, 853–899. （Flickr8k 基准数据集来源）
2. **Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J.** (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation*. Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics (ACL), 311–318.
3. **Post, M.** (2018). *A Call for Clarity in Reporting BLEU Scores*. Proceedings of the Third Conference on Machine Translation (WMT), 186–191. [arXiv:1804.08771](https://arxiv.org/abs/1804.08771) （SacreBLEU 标准化评分工具与签名规范）

### 4.2 视觉特征与跨代图像描述架构

4. **He, K., Zhang, X., Ren, S., & Sun, J.** (2016). *Deep Residual Learning for Image Recognition*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 770–778. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) （Exp Y3 冻结 ResNet50 视觉骨干）
5. **Xu, K., Ba, J., Kiros, R., Cho, K., Courville, A., Salakhutdinov, R., Zemel, R., & Bengio, Y.** (2015). *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*. Proceedings of the 32nd International Conference on Machine Learning (ICML), 2048–2057. [arXiv:1502.03044](https://arxiv.org/abs/1502.03044) （Exp Y3 经典空间注意力 + LSTM 端到端架构）
6. **Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I.** (2021). *Learning Transferable Visual Models From Natural Language Supervision*. Proceedings of the 38th International Conference on Machine Learning (ICML), 8748–8763. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) （BLIP 阶段冻结 CLIP 图像-文本匹配选句扩展实验）
7. **Li, J., Li, D., Xiong, C., & Hoi, S.** (2022). *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation*. Proceedings of the 39th International Conference on Machine Learning (ICML), 12888–12900. [arXiv:2201.12086](https://arxiv.org/abs/2201.12086) （`BLIP-base` 双塔交叉注意力基线）
8. **Wang, J., Yang, Z., Hu, X., Li, L., Lin, K., Gan, Z., Liu, Z., Liu, C., & Wang, L.** (2022). *GIT: A Generative Image-to-text Transformer for Vision and Language*. Transactions on Machine Learning Research (TMLR). [arXiv:2205.14100](https://arxiv.org/abs/2205.14100) （Exp Y1–Y4 `GIT-base` 单塔自回归模型）
9. **Xiao, B., Wu, H., Xu, W., Dai, X., Hu, H., Lu, Y., Zeng, M., Liu, C., & Yuan, L.** (2024). *Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 4818–4829. [arXiv:2311.06242](https://arxiv.org/abs/2311.06242) （最终单模型 `Florence-2-base-ft` 骨干架构）

### 4.3 参数高效微调、解码策略与共识融合

10. **Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W.** (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. International Conference on Learning Representations (ICLR). [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) （Exp F3b / F4a 全解码器低秩适配消融对照）
11. **Koehn, P., & Knowles, R.** (2017). *Six Challenges for Neural Machine Translation*. Proceedings of the First Workshop on Neural Machine Translation (WMT), 28–39. [arXiv:1706.03872](https://arxiv.org/abs/1706.03872) （Exp F1b 束搜索宽度与长度惩罚退化现象理论参照）
12. **Kumar, S., & Byrne, W.** (2004). *Minimum Bayes-Risk Decoding for Statistical Machine Translation*. Proceedings of HLT-NAACL, 169–176. （Exp Y2 / Y5 多候选最小贝叶斯风险共识融合方法）

### 4.4 序列级强化学习对齐（Exp F5–F6 核心方法）

13. **Ranzato, M., Chopra, S., Auli, M., & Zaremba, W.** (2016). *Sequence Level Training with Recurrent Neural Networks*. International Conference on Learning Representations (ICLR). [arXiv:1511.06732](https://arxiv.org/abs/1511.06732) （指出交叉熵 Teacher-Forcing 的曝光偏差与评价目标失配问题）
14. **Rennie, S. J., Marcheret, E., Mroueh, Y., Ross, J., & Goel, V.** (2017). *Self-critical Sequence Training for Image Captioning*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 7008–7024. [arXiv:1612.00563](https://arxiv.org/abs/1612.00563) （SCST 策略梯度优化图像描述序列指标；对应 Exp F5a 贪心基线对照）
15. **Ahmadian, A., Cremer, C., Gallé, M., Fadaee, M., Kreutzer, J., Pietquin, O., Üstün, A., & Hooker, S.** (2024). *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*. Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL), 12248–12267. [arXiv:2402.14740](https://arxiv.org/abs/2402.14740) （Exp F5b / F6 留一组内零均值相对基线 RLOO）
16. **Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., & Guo, D.** (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) （无 Critic 组内相对策略优化 GRPO 与参考策略 KL 正则设计）
17. **Schulman, J.** (2020). *Approximating KL Divergence*. Technical Blog. [joschu.net/blog/kl-approx.html](http://joschu.net/blog/kl-approx.html) （`train_florence_scst.py` 所用非负无偏 $k_3$ KL 散度估计器）

---

## 5. 开源预训练权重与锁定版本

| 模型 | 仓库标识 | 锁定 Revision | 用途 |
|---|---|---|---|
| `Florence-2-base-ft` | [`florence-community/Florence-2-base-ft`](https://huggingface.co/florence-community/Florence-2-base-ft)（转换自 [`microsoft/Florence-2-base-ft`](https://huggingface.co/microsoft/Florence-2-base-ft)） | `0b03b6f15a4a211370fb204aee4e7dd48887ea37` | 最终单模型基线与 Exp F0–F6 优化 |
| `BLIP-base` | [`Salesforce/blip-image-captioning-base`](https://huggingface.co/Salesforce/blip-image-captioning-base) | `82a37760796d32b1411fe092ab5d4e227313294b` | 历史对照基线（A200 去重复）与 MBR 成员 |
| `GIT-base-coco` | [`microsoft/git-base-coco`](https://huggingface.co/microsoft/git-base-coco) | `a13141da42abd4a8cbf283601a8104265f537cee` | Exp Y1–Y4 跨架构对照与 MBR 成员 |
| `CLIP ViT-B/32` | [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` | BLIP 阶段冻结视觉-文本匹配补全扩展 |
| `ResNet50` | `torchvision.models.resnet50`（`IMAGENET1K_V2`） | `torchvision==0.22.1` | Exp Y3 经典空间注意力 LSTM 冻结图像编码器 |
