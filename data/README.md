# 官方数据

图片与标注的准备方式见本地数据说明。

```text
data/buaa-ml-2026-fall-team3-ic.zip
```

在项目根目录解压一次：

```bash
python -m zipfile -e data/buaa-ml-2026-fall-team3-ic.zip data
```

预期结构：

```text
data/
├── buaa-ml-2026-fall-team3-ic.zip
└── flickr8k_dataset/
    ├── data/
    │   ├── captions.txt
    │   └── images/             # 2,500 张有标注图片
    ├── test/
    │   └── images/             # 500 张测试图片
    └── sample_submission.csv   # image_id,caption
```

每张有标注图片有 5 条英文描述。固定的图片划分见
[split.csv](../runs/fixed_caption/split.csv)：2,000 张用于训练、500 张用于验证。
同一张图片的 5 条描述跟随图片一起划分。

原始图片、标注和 ZIP 由使用者从官方渠道取得，保留在本地。
