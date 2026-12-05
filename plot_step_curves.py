"""Plot BLIP learning curves from one or two runs of validation checkpoints."""

import argparse
import csv
import json
from math import isfinite, nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


STEP_INTERVAL = 50
PANELS = [
    ("train_loss", "训练损失", "前 50 步平均值", "#2358A2"),
    ("bleu_4", "验证集 BLEU-4", "分数", "#087F73"),
    ("mean_caption_tokens", "验证集描述平均长度", "词元 / 条", "#70549B"),
    ("repeated_captions", "验证集含重复 4 词片段的描述数", "条", "#A35422"),
]


def read_curve(curve):
    with curve.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    steps = [int(row["step"]) for row in rows]
    if not steps or steps != list(range(0, STEP_INTERVAL * len(steps), STEP_INTERVAL)):
        raise ValueError(f"{curve}: expected checkpoints every {STEP_INTERVAL} steps from step 0, in order")
    metrics = {
        key: [float(row[key]) for row in rows[1 if key == "train_loss" else 0:]]
        for key, _, _, _ in PANELS
    }
    if any(not isfinite(value) for values in metrics.values() for value in values):
        raise ValueError(f"{curve}: expected a finite value for every recorded metric")
    metrics["train_loss"].insert(0, nan)
    return steps, metrics


def run_label(curve, name):
    metadata = curve.with_name("metrics.json")
    if metadata.is_file():
        with metadata.open(encoding="utf-8") as stream:
            rate = json.load(stream).get("learning_rate")
        if rate is not None:
            return f"实验 {name} · 学习率 {rate:g}"
    return f"实验 {name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "curve", nargs="?", type=Path,
        default=Path(__file__).resolve().parent / "runs/blip_steps_a/curve.csv",
        help="input CSV for the first run",
    )
    parser.add_argument(
        "--compare", type=Path,
        help="input CSV for the second run (saves learning_curves_ab.png next to it)",
    )
    args = parser.parse_args()
    curves = [args.curve, args.compare] if args.compare else [args.curve]
    series = [read_curve(curve) for curve in curves]
    peaks = [
        max(zip(steps, metrics["bleu_4"]), key=lambda checkpoint: checkpoint[1])
        for steps, metrics in series
    ]
    last_step = max(steps[-1] for steps, _ in series)
    tick_interval = STEP_INTERVAL if last_step <= 500 else 2 * STEP_INTERVAL
    # Keep the last checkpoint labeled without crowding its nearest tick.
    ticks = [*range(0, last_step - tick_interval // 2, tick_interval), last_step]

    plt.rcParams.update({
        "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
        "font.size": 11,
        "text.color": "#18263C",
        "axes.labelcolor": "#35455E",
        "xtick.color": "#35455E",
        "ytick.color": "#35455E",
    })
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, facecolor="#F6F8FC")
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.12, top=0.73 if args.compare else 0.79,
                        wspace=0.27, hspace=0.40)
    if args.compare:
        title = "BLIP 微调的学习率对比"
        peak_text = "   ·   ".join(
            f"{name} 第 {step} 步（{score:.4f}）" for name, (step, score) in zip("AB", peaks)
        )
        subtitle = f"验证集 BLEU-4 峰值   ·   {peak_text}"
    else:
        title = "BLIP 微调的学习曲线"
        best_step, best_bleu = peaks[0]
        subtitle = f"每 50 步评估一次。虚线标记验证集 BLEU-4 最高的第 {best_step} 步（{best_bleu:.4f}）。"
    fig.text(0.10, 0.92, title, size=26, weight="bold")
    fig.text(0.10, 0.865, subtitle, size=12, color="#35455E")
    fig.supxlabel("参数更新步数", y=0.047, size=12, color="#35455E")

    for ax, (key, title, unit, panel_color) in zip(axes.flat, PANELS):
        ax.set_title(title, loc="left", weight="bold", pad=11)
        ax.set_ylabel(unit)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEE5EF", linewidth=0.8)
        if not args.compare:
            ax.axvline(peaks[0][0], color="#68798D", linestyle=(0, (4, 4)), linewidth=1.1)
        styles = (("#2358A2", "o", "-", 5.8), ("#A54828", "D", "--", 4.2)) if args.compare else (
            (panel_color, "o", "-", 5.2),
        )
        for index, ((steps, metrics), peak, style) in enumerate(zip(series, peaks, styles)):
            color, marker, line, size = style
            ax.plot(steps, metrics[key], color=color, linewidth=2.3, linestyle=line, marker=marker,
                    markersize=size, markeredgecolor="white", markeredgewidth=0.8)
            if key == "bleu_4":
                if args.compare:
                    # Nest the peak markers if both runs reach the same maximum at the same step.
                    ax.scatter(*peak, s=(170, 76)[index], marker=marker, facecolor="none",
                               edgecolor=color, linewidth=1.4, zorder=4)
                else:
                    ax.scatter(*peak, s=88, facecolor=color, edgecolor="white", linewidth=1.6, zorder=4)
        ax.set_xticks(ticks)
        ax.set_xlim(-15, last_step + 15)
        ax.margins(y=0.15)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=key == "repeated_captions"))
        if key == "repeated_captions":
            values = [value for _, metrics in series for value in metrics[key]]
            low = min(values)
            high = max(low + 1, max(values))
            padding = (high - low) * 0.12
            ax.set_ylim(low - padding, high + padding)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#C5D1DF")
        ax.tick_params(length=0, pad=6)

    if args.compare:
        labels = [run_label(curve, name) for curve, name in zip(curves, "AB")]
        fig.legend(axes[0, 0].lines, labels, loc="upper left", bbox_to_anchor=(0.10, 0.83),
                   ncol=2, frameon=False, handlelength=3.1, columnspacing=2.6, borderaxespad=0)
        output = args.compare.with_name("learning_curves_ab.png")
    else:
        output = args.curve.with_name("learning_curves.png")
    fig.savefig(output, dpi=220)
    print(output.resolve())


if __name__ == "__main__":
    main()
