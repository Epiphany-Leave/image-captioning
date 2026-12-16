"""Generate Stage C summary visualization: full 3-generation progression + multi-model MBR analysis."""

import csv
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from blip_baseline import read_inputs
from eval_mbr_ensemble import eval_system
from fixed_caption import ARCHIVE


def configure_cjk_font():
    preferred = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "Noto Sans CJK SC"]
    avail = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [name for name in preferred if name in avail]
    if chosen:
        plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def load_val_preds(csv_path: Path, expected_ids: list[str]) -> list[str]:
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_id = {r["image_id"]: r["caption"] for r in rows}
    return [by_id[i] for i in expected_ids]


def main():
    configure_cjk_font()

    m_y5 = json.loads(Path("runs/yifan_stage_c_final_mbr/metrics.json").read_text(encoding="utf-8"))
    m_y2 = json.loads(Path("runs/yifan_mbr_blip_git/metrics.json").read_text(encoding="utf-8"))
    m_y3 = json.loads(Path("runs/yifan_sat_lstm/metrics.json").read_text(encoding="utf-8"))
    m_y1a = json.loads(Path("runs/yifan_git_base_zeroshot/metrics.json").read_text(encoding="utf-8"))

    m_fixed = json.loads(Path("runs/fixed_caption/metrics.json").read_text(encoding="utf-8"))
    expected_sig = m_y5["bleu_signature"]
    with ZipFile(ARCHIVE) as archive:
        val_ids, val_refs, _ = read_inputs(archive)
    ev_fixed = eval_system([m_fixed["fixed_caption"]] * len(val_ids), val_refs, expected_sig)
    ev_blip0 = eval_system(load_val_preds(Path("runs/blip_base/validation_predictions.csv"), val_ids), val_refs, expected_sig)
    fixed_raw = ev_fixed["raw"]["bleu_4"]
    fixed_fmt = ev_fixed["capitalized_and_period"]["bleu_4"]
    blip0_raw = ev_blip0["raw"]["bleu_4"]
    blip0_fmt = ev_blip0["capitalized_and_period"]["bleu_4"]

    r = m_y5["results"]
    stages = [
        ("常数基线\n(Fixed)", fixed_raw, fixed_fmt, "#94A3B8"),
        ("Show, Attend\n& Tell (LSTM)", m_y3["best_val_bleu4_raw"], m_y3["best_val_bleu4_fmt"], "#F59E0B"),
        ("BLIP-base\nZero-shot", blip0_raw, blip0_fmt, "#60A5FA"),
        ("GIT-base\nZero-shot", m_y1a["raw"]["bleu_4"], m_y1a["capitalized_and_period"]["bleu_4"], "#38BDF8"),
        ("BLIP-base\nA200 (队友)", r["single_blip_a200"]["raw"]["bleu_4"], r["single_blip_a200"]["capitalized_and_period"]["bleu_4"], "#3B82F6"),
        ("GIT-base\n冻结视觉 Y4c", r["single_git_y4c"]["raw"]["bleu_4"], r["single_git_y4c"]["capitalized_and_period"]["bleu_4"], "#10B981"),
        ("GIT-base\n微调最佳 Y1b", r["single_git_y1b"]["raw"]["bleu_4"], r["single_git_y1b"]["capitalized_and_period"]["bleu_4"], "#059669"),
        ("双模型 MBR\n(BLIP+Y1b)", m_y2["results"]["mbr_nested_5fold_cv"]["raw"]["bleu_4"], m_y2["results"]["mbr_nested_5fold_cv"]["capitalized_and_period"]["bleu_4"], "#8B5CF6"),
        ("三模型均权 MBR\n(BLIP+Y1b+Y4c)", r["nested_cv_all"]["raw"]["bleu_4"], r["nested_cv_all"]["capitalized_and_period"]["bleu_4"], "#DC2626"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # --- Panel A: Full 3-generation progression (horizontal bars for crisp readability) ---
    y_pos = np.arange(len(stages))
    labels = [s[0] for s in stages]
    raw_vals = [s[1] for s in stages]
    fmt_vals = [s[2] for s in stages]
    colors = [s[3] for s in stages]

    h = 0.38
    bars_fmt = ax1.barh(y_pos + h / 2, fmt_vals, height=h, color=colors, edgecolor="#1E293B", linewidth=0.7, label="统一格式 (首字母大写+句号)")
    bars_raw = ax1.barh(y_pos - h / 2, raw_vals, height=h, color=colors, alpha=0.38, edgecolor="#475569", linewidth=0.6, hatch="///", label="原始输出 (Raw)")

    for i, (rv, fv) in enumerate(zip(raw_vals, fmt_vals)):
        weight = "bold" if i == len(stages) - 1 else "normal"
        col = "#991B1B" if i == len(stages) - 1 else "#0F172A"
        ax1.text(fv + 0.45, y_pos[i] + h / 2, f"{fv:.2f}", va="center", ha="left", fontsize=9.2, fontweight=weight, color=col)
        ax1.text(rv + 0.45, y_pos[i] - h / 2, f"{rv:.2f}", va="center", ha="left", fontsize=8.0, color="#475569")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.0)
    ax1.set_xlim(0, 44.5)
    ax1.set_xlabel("验证集 BLEU-4 (500 图, 5 参考句, sacrebleu)", fontsize=10.2)
    ax1.set_title("(a) 三代模型演进与融合全链路对比", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", fontsize=8.8, framealpha=0.92)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel B: Stage C MBR Weight & Model Count Trade-off ---
    mbr_items = [
        ("BLIP-A200\n(单模型)", r["single_blip_a200"]["capitalized_and_period"]["bleu_4"], "#94A3B8", ""),
        ("GIT-Y1b\n(最强单模)", r["single_git_y1b"]["capitalized_and_period"]["bleu_4"], "#64748B", ""),
        ("3m 20/50/30\n(偏重Y1b)", r["3m_20_50_30"]["capitalized_and_period"]["bleu_4"], "#38BDF8", "BLIP=4"),
        ("3m 30/45/25\n(略偏Y1b)", r["3m_30_45_25"]["capitalized_and_period"]["bleu_4"], "#0EA5E9", "BLIP=27"),
        ("3m 35/40/25\n(较均衡)", r["3m_35_40_25"]["capitalized_and_period"]["bleu_4"], "#0284C7", "BLIP=68"),
        ("3m 均权\n1/3:1/3:1/3", r["3m_equal"]["capitalized_and_period"]["bleu_4"], "#DC2626", "BLIP=102\n5/5折全选"),
        ("4m 均权\n(+弱Y4b1b)", r["4m_equal"]["capitalized_and_period"]["bleu_4"], "#F97316", "BLIP=59\n被稀释"),
        ("4m 30/35/20/15\n(四模加权)", r["4m_30_35_20_15"]["capitalized_and_period"]["bleu_4"], "#FB923C", "BLIP=38"),
    ]
    x2 = np.arange(len(mbr_items))
    vals2 = [m[1] for m in mbr_items]
    cols2 = [m[2] for m in mbr_items]
    notes2 = [m[3] for m in mbr_items]

    ax2.bar(x2, vals2, width=0.62, color=cols2, edgecolor="#1E293B", linewidth=0.75)
    ax2.axhline(r["single_git_y1b"]["capitalized_and_period"]["bleu_4"], color="#059669", linestyle="--", linewidth=1.1, alpha=0.8, label="最强单模型 GIT-Y1b (36.64)")
    ax2.axhline(m_y2["results"]["mbr_nested_5fold_cv"]["capitalized_and_period"]["bleu_4"], color="#7C3AED", linestyle=":", linewidth=1.2, alpha=0.85, label="双模型 MBR (36.92)")

    for i, (v, note) in enumerate(zip(vals2, notes2)):
        w = "bold" if i == 5 else "normal"
        c = "#991B1B" if i == 5 else "#0F172A"
        ax2.text(
            x2[i], v + 0.10, f"{v:.2f}", ha="center", va="bottom",
            fontsize=8.6, fontweight=w, color=c,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82),
        )
        if note:
            txt_col = "white" if i in (4, 5) else "#0F172A"
            ax2.text(x2[i], 34.25, note, ha="center", va="bottom", fontsize=7.0, fontweight="bold" if i == 5 else "normal", color=txt_col)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([m[0] for m in mbr_items], fontsize=7.8, rotation=24, ha="right")
    ax2.set_ylim(34.0, 39.55)
    ax2.set_ylabel("统一格式 BLEU-4", fontsize=10.2)
    ax2.set_title("(b) Stage C 轻量多模型 MBR 权重与模型数消融", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", fontsize=8.2, framealpha=0.94)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Callout box for paired bootstrap significance
    b_git = m_y5["paired_bootstrap_10000_fmt"]["nested_all_vs_git_y1b_fmt"]
    b_blip = m_y5["paired_bootstrap_10000_fmt"]["nested_all_vs_blip_a200_fmt"]
    callout = (
        f"嵌套 5 折 CV 显著性 (10,000 次配对自助法):\n"
        f"• vs GIT-Y1b:  {b_git['delta_bleu_4']:+.2f}  CI=[{b_git['paired_95_interval'][0]:+.2f}, {b_git['paired_95_interval'][1]:+.2f}]  P={b_git['prob_a_better_than_b']:.3f}\n"
        f"• vs BLIP-A200: {b_blip['delta_bleu_4']:+.2f}  CI=[{b_blip['paired_95_interval'][0]:+.2f}, {b_blip['paired_95_interval'][1]:+.2f}]  P={b_blip['prob_a_better_than_b']:.3f}"
    )
    ax2.text(
        0.985, 0.975, callout,
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FEF2F2", edgecolor="#DC2626", alpha=0.94),
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18, wspace=0.22)
    out_path = Path("runs/yifan_stage_c_final_mbr/project_progression_and_mbr.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
