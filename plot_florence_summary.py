"""Generate publication-quality summary chart for Florence-2 single-model optimization (F0-F6)."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def configure_cjk_font():
    preferred = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "Noto Sans CJK SC"]
    avail = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [name for name in preferred if name in avail]
    if chosen:
        plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def load_json(p: str) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    configure_cjk_font()

    m_base = load_json("runs/florence_last2_seed42/metrics.json")
    m_z0 = load_json("runs/florence_last2_seed42/zero_shot_metrics.json")
    m_f1a = load_json("runs/yifan_florence_f1a_baseline_mps/metrics.json")
    m_f1b = load_json("runs/yifan_florence_f1b_decode_sweep/metrics.json")
    m_f4d = load_json("runs/yifan_florence_f4d_last2_random1/metrics.json")
    m_f5b = load_json("runs/yifan_florence_f5b_rloo_last2/metrics.json")
    m_s43_mle = load_json("runs/yifan_florence_f6_mle_seed43/metrics.json")
    m_s44_mle = load_json("runs/yifan_florence_f6_mle_seed44/metrics.json")
    m_s43_rl = load_json("runs/yifan_florence_f6_rloo_seed43/metrics.json")
    m_s44_rl = load_json("runs/yifan_florence_f6_rloo_seed44/metrics.json")

    def sweep_score(m, nb, lp):
        for r in m["sweep"]:
            if r["num_beams"] == nb and abs(r["length_penalty"] - lp) < 1e-6:
                return r["fmt_bleu4"]
        raise KeyError((nb, lp))

    mle_310 = [m_f1a["validation"]["formatted"]["bleu4"], sweep_score(m_s43_mle, 3, 1.0), sweep_score(m_s44_mle, 3, 1.0)]
    mle_308 = [m_f1b["validation"]["formatted"]["bleu4"], sweep_score(m_s43_mle, 3, 0.8), sweep_score(m_s44_mle, 3, 0.8)]
    rl_310 = [sweep_score(m_f5b, 3, 1.0), sweep_score(m_s43_rl, 3, 1.0), sweep_score(m_s44_rl, 3, 1.0)]
    rl_308 = [m_f5b["validation"]["formatted"]["bleu4"], m_s43_rl["validation"]["formatted"]["bleu4"], m_s44_rl["validation"]["formatted"]["bleu4"]]
    rl_dir = [
        m_f5b["direct_verification"]["direct_fmt_bleu4"],
        m_s43_rl["direct_verification"]["direct_fmt_bleu4"],
        m_s44_rl["direct_verification"]["direct_fmt_bleu4"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # --- Panel (a): Florence-2 Single-Model Optimization Progression (with 3-seed error bars) ---
    items = [
        ("Florence-2\n零样本", m_z0["formatted"]["bleu4"], 0.0, "#94A3B8", ""),
        ("主仓基线\nBF16 (3:1.0)", m_base["formatted"]["bleu4"], 0.0, "#64748B", "seed 42"),
        ("单标注对照\nrandom1 (F4d)", sweep_score(m_f4d, 3, 1.0), 0.0, "#38BDF8", "125 步"),
        ("纯 FP32 MLE\n(3:1.0, 3 种子)", float(np.mean(mle_310)), float(np.std(mle_310)), "#3B82F6", "s42: 40.20\ns43: 39.74\ns44: 40.33"),
        ("+ 收紧解码\n(3:0.8, 3 种子)", float(np.mean(mle_308)), float(np.std(mle_308)), "#2563EB", "s42: 40.58\ns43: 39.92\ns44: 40.23"),
        ("+ RLOO 强化对齐\n(3:1.0, 3 种子)", float(np.mean(rl_310)), float(np.std(rl_310)), "#F97316", "s42: 40.81\ns43: 40.06\ns44: 40.77"),
        ("最终单模型\nRLOO + 3:0.8\n(3 种子均值)", float(np.mean(rl_308)), float(np.std(rl_308)), "#DC2626", f"s42: 41.09\ns43: 40.23\ns44: 41.04\n直推 {np.mean(rl_dir):.2f}"),
    ]

    x = np.arange(len(items))
    means = [it[1] for it in items]
    stds = [it[2] for it in items]
    cols = [it[3] for it in items]

    bars = ax1.bar(x, means, width=0.60, color=cols, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    for i, (m_val, s_val, note) in enumerate(zip(means, stds, [it[4] for it in items])):
        if s_val > 0:
            ax1.errorbar(x[i], m_val, yerr=s_val, fmt="none", ecolor="#0F172A", elinewidth=1.4, capsize=4, zorder=4)
            lbl = f"{m_val:.2f}\n±{s_val:.2f}"
            y_txt = m_val + s_val + 0.14
        else:
            lbl = f"{m_val:.2f}"
            y_txt = m_val + 0.14
        ax1.text(
            x[i], y_txt, lbl, ha="center", va="bottom",
            fontsize=8.6, fontweight="bold" if i == len(items) - 1 else "normal",
            color="#991B1B" if i == len(items) - 1 else "#0F172A",
        )
        if note:
            txt_c = "white" if i >= 3 else "#0F172A"
            ax1.text(x[i], 30.4, note, ha="center", va="bottom", fontsize=6.9, color=txt_c, fontweight="bold" if i == len(items) - 1 else "normal", zorder=5)

    ax1.axhline(m_base["formatted"]["bleu4"], color="#475569", linestyle="--", linewidth=1.1, alpha=0.8, label="主仓 Florence 基线 (39.46)")
    ax1.axhline(38.0274, color="#7C3AED", linestyle=":", linewidth=1.2, alpha=0.85, label="前期三模型融合 Y5 (38.03, 601M)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([it[0] for it in items], fontsize=8.3)
    ax1.set_ylim(30.0, 42.6)
    ax1.set_ylabel("固定验证集 BLEU-4 (500 图, 5 参考句)", fontsize=10.2)
    ax1.set_title("(a) Florence-2-base-ft 单模型系统优化路径（仅更新末 2 层 8.17% 参数）", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.94)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel (b): F5a Greedy-SCST Collapse vs F5b Zero-Mean RLOO/GRPO Monotonic Climb ---
    def load_curve(p):
        with Path(p).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        return [int(r["step"]) for r in rows], [float(r["val_bleu4_fmt"]) for r in rows]

    s_a, b_a = load_curve("runs/yifan_florence_f5a_scst_last2/curve.csv")
    s_b, b_b = load_curve("runs/yifan_florence_f5b_rloo_last2/curve.csv")

    ax2.plot(s_a, b_a, "o--", color="#64748B", linewidth=2.0, markersize=6, label="F5a: 经典贪心基线 SCST (负优势致 KL 飙至 5.22)")
    ax2.plot(s_b, b_b, "s-", color="#DC2626", linewidth=2.4, markersize=6.5, label="F5b: 零均值 RLOO / GRPO (KL 稳锁 0.013)")
    ax2.scatter([125], [m_f5b["validation"]["formatted"]["bleu4"]], color="#B91C1C", marker="*", s=180, zorder=6, label="F5b + 优化解码 3:0.8 (41.09, 0 重复/0 截断)")

    for sx, sy in zip(s_a, b_a):
        off = -1.15 if sy < 30 else 0.45
        ax2.text(sx, sy + off, f"{sy:.2f}", ha="center", va="bottom", fontsize=7.8, color="#475569")
    for sx, sy in zip(s_b, b_b):
        if sx == 0:
            continue
        if sx == 120:
            continue  # avoid colliding with step 125 endpoint right next to it
        if sx == 125:
            ax2.text(sx + 6, sy - 1.15, f"3:1.0 终值 {sy:.2f}", ha="left", va="top", fontsize=7.8, fontweight="bold", color="#991B1B")
        else:
            ax2.text(sx, sy + 0.50, f"{sy:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#991B1B")
    ax2.annotate(
        "最优 3:0.8: 41.09 (直推 40.97)\nvs 主仓基线 +1.64 (P=0.9985)",
        xy=(125, m_f5b["validation"]["formatted"]["bleu4"]),
        xytext=(146, 41.45),
        fontsize=8.0, fontweight="bold", color="#991B1B",
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#DC2626", alpha=0.95),
    )

    ax2.axhline(m_base["formatted"]["bleu4"], color="#94A3B8", linestyle=":", linewidth=1.1)
    ax2.set_xlim(-12, 265)
    ax2.set_ylim(25.0, 43.2)
    ax2.set_xlabel("强化学习更新步数 (batch=16, 仅用训练集参考计算奖励)", fontsize=10.0)
    ax2.set_ylabel("验证集 BLEU-4 (3:1.0 过程曲线)", fontsize=10.2)
    ax2.set_title("(b) 序列级强化对齐机理对照：F5a 熵坍缩 vs F5b 稳步攀升", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.94)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = Path("runs/yifan_florence_final_submission/learning_curves_florence_summary.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
