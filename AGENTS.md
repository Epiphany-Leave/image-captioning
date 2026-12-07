# 图像文字生成：Agent 协作规则

## 接手与沟通

- 目标是输入图片、输出英文描述，并帮助用户理解实验。用通俗中文解释原理，首次出现术语时用括号简释。
- 先读 `README.md`、`docs/CODE_MAP.md`、`docs/REPRODUCE.md` 和涉及的脚本。结果以 `docs/EXPERIMENTS.md` 及对应指标文件为准。
- 命令从仓库根目录运行。根目录脚本相互导入，改路径或入口时一并核对调用者和文档。
- 复用已有 `read_inputs`、`generate_captions`、`load_finetuned_model`、`dedup_source`，按任务做最小完整改动。
- GPU 训练、联网下载和发布按用户授权的任务范围执行；只整理文档或文件时无需启动训练。

## 数据与评分

- 数据位于 `data/flickr8k_dataset/`，有标注图片在其 `data/images/`，12,500 条描述在 `data/captions.txt`。
- 测试图片在其 `test/images/`；`sample_submission.csv` 规定 500 个测试 ID 的顺序及 `image_id,caption` 列名。
- 现有脚本读取本地 `data/image_captioning.zip`，训练也使用解压图片。ZIP 缺失时按 `data/README.md` 打包，保留 `flickr8k_dataset/` 顶层。
- 延续现有对照时，保持 `runs/fixed_caption/split.csv` 的 2,000 张训练图、500 张验证图及其顺序。同一图片的 5 条描述始终在同一集合。
- 只用训练集拟合参数或统计词典。验证参考描述用于评测生成结果；测试候选生成和选句不使用参考答案。
- 参考辅助选句只能作为明确标注的诊断结果，不能成为可部署方法或正式测试输出的依据。
- BLEU 配置固定为 `nrefs:5|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`，按 corpus BLEU-4 计算；0–100 分值不代表正确率。
- 对照实验保持图片、参考描述、计分和输出格式一致。新划分或新评分配置另立实验，分开报告。
- 大小写、句末标点、候选重排及模型训练分开说明，不能把文字格式增益解释为视觉理解能力提升。

## 模型与当前产物

- 参考环境为 Python 3.11、PyTorch 2.7.1+cu128、torchvision 0.22.1、Transformers 4.54.1、RTX 5060 8 GB；安装方法见复现文档。
- BLIP-base revision 为 `82a37760796d32b1411fe092ab5d4e227313294b`。A200 指种子 42、学习率 `1e-5` 下的第 200 次参数更新。
- A200 仅训练解码器第 10、11 层（从 0 编号）；其余参数含视觉编码器冻结。小批 2、累积 4，共 8 张图更新一次。
- 默认生成参数为 `num_beams=3`、`length_penalty=0`、`max_new_tokens=32`。BLIP 推理 FP16，训练 BF16/FP32 参数，冻结 CLIP 评分 FP32。
- `runs/blip_steps_a/step_200/decoder_last2.pt` 只含最后两层参数。先加载指定版本的完整 BLIP，再严格加载这部分权重；它不含优化器状态，不能直接恢复完整训练进度。
- 原 BLIP 提交流程为三种解码候选 → 默认优先、去重复选句 → 仅全部重复图片重生成 → 合并相邻重复词。
- 词级重复检查与生成时的 token 约束单位不同，不能假定 `no_repeat_ngram_size=3` 消除了所有重复词。
- 最终文件为 `runs/blip_rerank_a200_no_repeat3/test_adjacent_merged/submission.csv`，对应原始格式的验证流程，尚未应用 CLIP 补全或新格式转换。
- CLIP 补全目前只改变 1 张验证图片，属于待进一步复核的研究扩展。

- 当前最佳单模型和测试预测见 [Florence 复现说明](docs/FLORENCE.md)；其依赖与 BLIP 分开，验证分数不是正式测试分。

## 修改、清理与交付

- 新实验使用独立输出目录；有 `--out` 参数时指定新路径。脚本未提供参数时先读源码，在独立工作副本中复跑。
- 分析脚本也可能直接重写输出。不要为绕过“目录已存在”检查而删除历史结果或默认覆盖。
- 精简前核对 Python、指标和文档中的下游引用。固定划分、模型 revision、历史验证预测和候选可能是运行输入。
- Git 保存一份解压数据、代码和必要实验证据。忽略 ZIP、checkpoint、缓存、凭据、本机配置及聊天记录。
- 不清理唯一训练权重。旧提交的保留范围见 `docs/REPOSITORY.md`；没有用户指令时不重写已发布历史。
- 跟踪文件中不加入参赛网址，也不填写个人绝对路径或未经核实的许可信息。
- 最终提交 CSV 必须恰有 `image_id,caption` 两列、500 个唯一 ID，顺序与样例逐行一致，描述均非空。
- 按改动选择必要检查，使用新的 `runs/reproduce_*` 输出目录；文档小改无需重训模型。
- 数据、评分或提交路径改动，至少复算固定句、格式对照及最终 CSV；检查划分和历史结果一致。精确命令见下方。
- 汇报改动、实际运行的命令、实测结果及输出路径。说明未验证的部分；语法检查不能代替训练或效果实测。

## CPU 复算命令

先确保本地 ZIP 存在，以下输出目录尚未存在：

```bash
python fixed_caption.py data/image_captioning.zip --out runs/reproduce_fixed
python validate_output_format.py --out runs/reproduce_format
python submit_adjacent_merged.py --out runs/reproduce_submission
```

预期分数、格式对照和文件比较方法见 `docs/REPRODUCE.md`。
