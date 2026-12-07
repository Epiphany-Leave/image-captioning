# 图像与标注数据

仓库包含一份解压数据，总计 3,000 张 JPG、12,500 条英文描述及 500 行提交样例，约 416 MB。

```text
data/
├── README.md
└── flickr8k_dataset/
    ├── data/
    │   ├── captions.txt        # image,caption；每张图片 5 条描述
    │   └── images/             # 2,500 张有标注图片
    ├── test/
    │   └── images/             # 500 张无标注测试图片
    └── sample_submission.csv   # image_id,caption；规定测试输出顺序
```

固定图片划分见 [split.csv](../runs/fixed_caption/split.csv)：2,000 张用于训练，500 张用于验证。同一图片的 5 条描述跟随图片一起划分。

## 本地准备

现有训练和评分脚本通过 ZIP 读取标注与图片。克隆后，在仓库根目录运行一次：

```bash
python -m zipfile -c data/image_captioning.zip data/flickr8k_dataset
```

这会生成本地输入包 `data/image_captioning.zip`，ZIP 顶层目录为 `flickr8k_dataset/`。
已有该 ZIP 时直接使用。ZIP 是解压数据的副本，已由 Git 忽略。

历史 BLIP 训练还会直接读取解压后的 `data/flickr8k_dataset/data/images/`，因此保留该目录。
数据按本次实验的原文件保存，项目没有为上游图片和标注另行指定许可。

[Florence 当前方案](../docs/FLORENCE.md)沿用同一划分。测试图片只用于生成描述，输出按样例顺序排列；[现成 CSV](../runs/florence_last2_seed42/submission.csv)未包含测试参考答案或评分。
