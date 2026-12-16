"""Plot Stage B GIT-base single-variable ablation summary and gradient-norm diagnostic."""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def configure_fonts():
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "Songti SC", "Noto Sans CJK SC", "DejaVu Sans"]
    chosen = [c for c in candidates if c in available] or ["DejaVu Sans"]
    plt.rcParams.update({
        "font.family": chosen,
        "axes.unicode_minus": False,
        "font.size": 10.2,
        "text.color": "#18263C",
        "axes.labelcolor": "#35455E",
    })


def parse_grad_curve(log_path: Path):
    steps, grads = [], []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        m = re.search(r"step\s+(\d+)/625\s+\|\s+loss=([0-9.]+)\s+\|\s+lr=([0-9.eE+-]+)\s+\|\s+grad=([0-9.]+)", line)
        if m:
            steps.append(int(m.group(1)))
            grads.append(float(m.group(4)))
    return steps, grads


def main():
    out_dir = Path("runs/yifan_git_ablation_summary")
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = [
        ("零样本\n(Y1a)", Path("runs/yifan_git_base_zeroshot/metrics.json"), "raw_fmt_nested"),
        ("单标注1轮\nrandom1\n(Y4b-2)", Path("runs/yifan_git_base_ablation_random1/metrics.json"), "train"),
        ("全5标注1轮\nlr=1.5e-5\n(Y4b-1)", Path("runs/yifan_git_base_all5_ep1_cosine/metrics.json"), "train"),
        ("全5标注1轮\nlr=2.4e-5\n(Y4b-1b)", Path("runs/yifan_git_base_ep1_lr24e5/metrics.json"), "train"),
        ("冻结视觉1轮\nlr=2.4e-5\n(Y4b-3)", Path("runs/yifan_git_base_ablation_frozen_vision/metrics.json"), "train"),
        ("2轮半程峰值\nFP16\n(Y1b/Y4a)", Path("runs/yifan_git_lp_sweep/metrics.json"), "sweep"),
    ]

    labels, raw_scores, fmt_scores = [], [], []
    for label, path, kind in runs:
        d = json.loads(path.read_text(encoding="utf-8"))
        labels.append(label)
        if kind == "raw_fmt_nested":
            raw_scores.append(d["raw"]["bleu_4"])
            fmt_scores.append(d["capitalized_and_period"]["bleu_4"])
        elif kind == "sweep":
            raw_scores.append(d["best_raw_bleu_4"])
            fmt_scores.append(d["best_fmt_bleu_4"])
        else:
            raw_scores.append(d["best_val_bleu4_raw"])
            fmt_scores.append(d["best_val_bleu4_fmt"])

    s_top, g_top = parse_grad_curve(Path("runs/yifan_git_base_ep1_lr24e5/train.log"))
    s_frz, g_frz = parse_grad_curve(Path("runs/yifan_git_base_ablation_frozen_vision/train.log"))

    configure_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), facecolor="#F6F8FC")
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.20, top=0.82, wspace=0.24)
    fig.suptitle("阶段 B：GIT-base 单变量消融结果与全局梯度裁剪根因诊断", fontsize=13.5, fontweight="bold", y=0.95)

    # Panel A: Bar comparison
    ax = axes[0]
    ax.set_facecolor("#FFFFFF")
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, raw_scores, width=w, color="#2358A2", alpha=0.88, label="原格式 BLEU-4")
    b2 = ax.bar(x + w / 2, fmt_scores, width=w, color="#087F73", alpha=0.90, label="首字母大写+句号 BLEU-4")
    ax.axhline(35.0026, color="#A35422", linestyle="--", linewidth=1.3, label="上游 BLIP-base A200（规范化 35.00）")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, color="#2358A2")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#087F73")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(22, 40.5)
    ax.set_ylabel("验证集 BLEU-4（500 图）")
    ax.set_title("A. GIT-base 关键单变量消融对比（同 lp=0.6）", fontweight="bold", pad=8)
    ax.legend(frameon=False, fontsize=8.3, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Gradient norm comparison (top_vision_2 vs decoder_proj)
    ax2 = axes[1]
    ax2.set_facecolor("#FFFFFF")
    ax2.plot(s_top, g_top, "-o", color="#C2410C", linewidth=2.2, markersize=6, label="解冻视觉顶2层 top_vision_2（均 ~95.5 → 35.49）")
    ax2.plot(s_frz, g_frz, "-s", color="#087F73", linewidth=2.2, markersize=6, label="冻结视觉编码器 decoder_proj（均 ~5.3 → 36.02）")
    ax2.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.3, label="全局梯度裁剪阈值 max_norm = 1.0")
    ax2.set_xlabel("优化步数（1 轮共 625 步，lr=2.4e-5）")
    ax2.set_ylabel("裁剪前全局梯度 L2 范数")
    ax2.set_ylim(0, 118)
    ax2.set_title("B. 解冻视觉层触发 ~18× 全局梯度裁剪压缩诊断", fontweight="bold", pad=8)
    ax2.legend(frameon=False, fontsize=8.5, loc="center right")
    ax2.grid(alpha=0.25)

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    out_png = out_dir / "stage_b_ablation.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
