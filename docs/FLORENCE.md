# Florence-2-base-ft：冻结编码器，只微调解码器最后两层

这个实验不增大模型，只检验同一预训练权重能否通过轻量微调适应课程数据。原有 BLIP 基线和结果保留。

| 方法 | 原格式 BLEU-4 | 统一首字母和句末标点 |
|---|---:|---:|
| Florence-2-base-ft，未在课程数据上训练 | 31.1686 | 31.1768 |
| GIT-Y1b，微调后（本地复算组员预测） | 32.5509 | 36.6381 |
| GIT-Y4a，组员的最佳单模解码对照 | 32.6573 | 36.7495 |
| BLIP + 两个 GIT 检查点融合（Y5） | 33.4411 | 38.0274 |
| **Florence-2-base-ft，只微调最后两层** | **39.4573** | **39.4573** |

同一固定划分：2,000 张训练图（全部 10,000 对图文）、500 张验证图（每图 5 条参考）。评分采用 SacreBLEU 2.6.0 的 corpus BLEU-4，签名为 `nrefs:5|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`。组员方案见[固定版本实验记录](https://github.com/EVENYYF/image-captioning/blob/e5a286cef47f2cced5f4feb8b9e0573fd3ef9582/docs/YIFAN_EXPERIMENTS.md)。

微调更新 18,903,552 / 231,443,968 个参数（8.17%）。种子 42，一轮 625 步，有效批量 16；AdamW 峰值学习率 3e-5，10% 预热后余弦衰减，标签平滑 0.1、全局梯度裁剪 1.0。训练先缓存冻结编码器的输出；小批量测试确认缓存与直接前向的 logits 一致，训练阶段不需要为每条描述重新编码同一张图。推理使用 `<CAPTION>`、beam=3、最多生成 32 个 token、不采样。

**结论。** 同一模型、划分和解码设置下，微调比零样本提高 8.28 分；微调后原格式和统一格式相同，提升不能归因于标点处理。相较复算的 GIT-Y1b，差值为 +2.82（5,000 次按图像配对重采样，固定预测的 95% 区间 [0.65, 4.96]）。GIT 和 Florence 的训练范围与解码并不完全相同，且只跑了一个 Florence 种子、验证集已反复使用，不足以推断架构优劣或正式测试成绩。

跨方案的参数量、权重占用和推理成本见[精度与复杂度对照](COMPLEXITY.md)。

## 从仓库根目录复现

使用独立环境，避免改动 BLIP 所用依赖。实测为 WSL Ubuntu、Python 3.11、RTX 5060 8 GB、PyTorch 2.11.0+cu130；训练使用 BF16 自动混合精度，评估用 FP16。需支持相应 CUDA 版本的驱动。

```bash
python3.11 -m venv .venv/florence
source .venv/florence/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-florence.txt
test -f data/image_captioning.zip || python -m zipfile -c data/image_captioning.zip data/flickr8k_dataset

python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    'florence-community/Florence-2-base-ft',
    revision='0b03b6f15a4a211370fb204aee4e7dd48887ea37',
    local_dir='.cache/florence-2-base-ft',
    allow_patterns=['*.json', 'merges.txt', 'model.safetensors'],
)
PY
echo 'ab06dea66b16d5e54513256d64854be2194443452fd0d84353b40a278bf87d42  .cache/florence-2-base-ft/model.safetensors' | sha256sum -c -

model=.cache/florence-2-base-ft
train=runs/reproduce_florence_train
python finetune_florence.py smoke --model-dir "$model" --out runs/reproduce_florence_smoke
python finetune_florence.py train --model-dir "$model" --out "$train"
python finetune_florence.py eval --model-dir "$model" --out runs/reproduce_florence_zero
python finetune_florence.py eval --model-dir "$model" --weights "$train/decoder_last2.safetensors" --out runs/reproduce_florence_val
python finetune_florence.py test --model-dir "$model" --weights "$train/decoder_last2.safetensors" --out runs/reproduce_florence_test
```

请为每次运行使用新输出目录。模型为 [Microsoft Florence-2-base-ft](https://huggingface.co/microsoft/Florence-2-base-ft) 的 [Transformers 原生转换权重](https://huggingface.co/florence-community/Florence-2-base-ft/tree/0b03b6f15a4a211370fb204aee4e7dd48887ea37)，运行不加载模型仓库的自定义 Python。基础权重与本地微调权重不进 Git；微调权重由上面的训练命令生成。

[实验产物](../runs/florence_last2_seed42/)中保留验证预测、训练曲线数据、指标和[测试预测 CSV](../runs/florence_last2_seed42/submission.csv)。测试输出只使用 500 张测试图和官方样例顺序，无测试参考描述，不计算测试分。
