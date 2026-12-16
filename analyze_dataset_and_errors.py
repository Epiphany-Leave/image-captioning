"""Dataset EDA and A200 error diagnosis on the fixed split (CPU-only)."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sacrebleu.metrics import BLEU

from blip_baseline import BASELINE, read_inputs
from fixed_caption import ARCHIVE, ROOT, read_table
from validate_output_format import format_caption

OUT = Path("runs/yifan_eda_diagnosis")
BLIP_BASE_VAL = Path("runs/blip_base/validation_predictions.csv")
A200_SELECTIONS = Path("runs/blip_rerank_a200/selections.csv")
A200_DEDUP_VAL = Path("runs/blip_clip_completion/validation_comparison.csv")
A200_TEST_SUB = Path("runs/blip_rerank_a200_no_repeat3/test_adjacent_merged/submission.csv")


def read_col(path: Path, col: str):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return [row["image_id"] for row in rows], [row[col] for row in rows]


def normalize_caption(text: str) -> str:
    text = text.strip()
    return text[:-2] + "." if text.endswith(" .") else text


def inspect_images(image_dir: Path, image_ids: list[str]):
    widths, heights, ratios = [], [], []
    modes = Counter()
    hashes = {}
    corrupt = []
    for image_id in image_ids:
        path = image_dir / image_id
        try:
            raw_bytes = path.read_bytes()
            hashes[image_id] = hashlib.md5(raw_bytes).hexdigest()
            with Image.open(path) as im:
                im.load()
                w, h = im.size
                widths.append(w)
                heights.append(h)
                ratios.append(w / h)
                modes[im.mode] += 1
        except Exception as exc:
            corrupt.append((image_id, str(exc)))
    return {
        "count": len(image_ids),
        "corrupt_count": len(corrupt),
        "corrupt_examples": corrupt[:5],
        "modes": dict(modes),
        "width_min_med_max": [int(np.min(widths)), int(np.median(widths)), int(np.max(widths))],
        "height_min_med_max": [int(np.min(heights)), int(np.median(heights)), int(np.max(heights))],
        "ratio_min_med_max": [round(float(np.min(ratios)), 3), round(float(np.median(ratios)), 3), round(float(np.max(ratios)), 3)],
        "landscape_pct": round(100.0 * sum(w > h for w, h in zip(widths, heights)) / len(widths), 2),
        "portrait_pct": round(100.0 * sum(h > w for w, h in zip(widths, heights)) / len(widths), 2),
        "square_pct": round(100.0 * sum(w == h for w, h in zip(widths, heights)) / len(widths), 2),
    }, widths, heights, ratios, hashes


def caption_style_stats(raw_captions: list[str]):
    n = len(raw_captions)
    starts_upper = sum(1 for c in raw_captions if c and c[0].isupper())
    starts_lower = sum(1 for c in raw_captions if c and c[0].islower())
    ends_space_dot = sum(1 for c in raw_captions if c.endswith(" ."))
    ends_dot_tight = sum(1 for c in raw_captions if c.endswith(".") and not c.endswith(" ."))
    ends_other_punct = sum(1 for c in raw_captions if c and c[-1] in "!?;,")
    ends_no_punct = sum(1 for c in raw_captions if c and c[-1].isalnum())

    norm_caps = [normalize_caption(c) for c in raw_captions]
    word_lens = [len(re.findall(r"[A-Za-z0-9']+", c)) for c in norm_caps]
    tok = BLEU(tokenize="13a").tokenizer
    tok_lens = [len(tok(c).split()) for c in norm_caps]

    return {
        "total_captions": n,
        "starts_upper_pct": round(100.0 * starts_upper / n, 2),
        "starts_lower_pct": round(100.0 * starts_lower / n, 2),
        "ends_space_period_pct": round(100.0 * ends_space_dot / n, 2),
        "ends_tight_period_pct": round(100.0 * ends_dot_tight / n, 2),
        "ends_other_punct_pct": round(100.0 * ends_other_punct / n, 2),
        "ends_no_punct_pct": round(100.0 * ends_no_punct / n, 2),
        "word_len_mean": round(float(np.mean(word_lens)), 2),
        "word_len_std": round(float(np.std(word_lens)), 2),
        "word_len_quantiles_p10_p50_p90_max": [
            int(np.percentile(word_lens, 10)),
            int(np.percentile(word_lens, 50)),
            int(np.percentile(word_lens, 90)),
            int(np.max(word_lens)),
        ],
        "bleu13a_tok_len_mean": round(float(np.mean(tok_lens)), 2),
        "bleu13a_tok_len_median": float(np.median(tok_lens)),
    }, word_lens, tok_lens


def detect_suspicious_truncations(image_ids, captions, train_word_counts, train_last_word_counts):
    """Flag final words that look like WordPiece mid-word truncations using train-only vocab."""
    flagged = []
    # Also check rare final words that are prefixes of frequent longer training words
    common_words = [w for w, c in train_word_counts.items() if c >= 10]
    for image_id, cap in zip(image_ids, captions, strict=True):
        words = re.findall(r"[a-zA-Z]+", cap.lower())
        if not words:
            continue
        last = words[-1]
        count_all = train_word_counts.get(last, 0)
        count_last = train_last_word_counts.get(last, 0)
        prefix_matches = sorted(
            [(w, train_word_counts[w]) for w in common_words if len(w) > len(last) and w.startswith(last)],
            key=lambda kv: -kv[1],
        )[:3]
        reason = None
        if count_all == 0:
            reason = "oov_final_word"
        elif count_all <= 3 and prefix_matches and len(last) >= 3:
            reason = "rare_prefix_final_word"
        elif last in {"cell", "skate", "surf", "snow", "foot", "base", "basket", "volley", "motor", "life", "swim", "back"} and count_last == 0:
            reason = "dangling_compound_prefix"
        if reason:
            flagged.append({
                "image_id": image_id,
                "caption": cap,
                "final_word": last,
                "train_word_count": count_all,
                "train_final_word_count": count_last,
                "prefix_candidates": [f"{w}({c})" for w, c in prefix_matches],
                "reason": reason,
            })
    return flagged


def configure_fonts():
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = [
        "PingFang SC", "Hiragino Sans GB", "Heiti TC", "Songti SC",
        "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans",
    ]
    chosen = [name for name in candidates if name in available] or ["DejaVu Sans"]
    plt.rcParams.update({
        "font.family": chosen,
        "axes.unicode_minus": False,
        "font.size": 10.5,
        "text.color": "#18263C",
        "axes.labelcolor": "#35455E",
        "xtick.color": "#35455E",
        "ytick.color": "#35455E",
    })


def plot_eda_overview(out_path: Path, train_ratios, test_ratios, train_tok_lens, base_tok_lens, dedup_tok_lens, dedup_fmt_tok_lens, train_style, top_bigrams):
    configure_fonts()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8), facecolor="#F6F8FC")
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.09, top=0.88, wspace=0.26, hspace=0.36)
    fig.suptitle("Flickr8k 数据集分布与标注风格探查（训练集 2,000 图 / 10,000 条标注）", fontsize=14, fontweight="bold", y=0.96)

    # Panel A: Aspect ratio distribution
    ax = axes[0, 0]
    ax.set_facecolor("#FFFFFF")
    bins = np.linspace(0.5, 2.2, 28)
    ax.hist(train_ratios, bins=bins, density=True, alpha=0.65, color="#2358A2", label="标注集 (2,500)")
    ax.hist(test_ratios, bins=bins, density=True, alpha=0.55, color="#D97706", histtype="step", linewidth=2.0, label="测试集 (500)")
    ax.axvline(1.0, color="#64748B", linestyle="--", linewidth=1.1, label="正方形 (1:1)")
    ax.set_title("A. 图像宽高比分布（训练 vs 测试一致）", fontweight="bold", pad=8)
    ax.set_xlabel("宽高比（宽 / 高）")
    ax.set_ylabel("密度")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Token length distributions
    ax = axes[0, 1]
    ax.set_facecolor("#FFFFFF")
    lbins = np.arange(2.5, 28.5, 1.0)
    ax.hist(train_tok_lens, bins=lbins, density=True, alpha=0.45, color="#64748B", label=f"人工参考 (均值 {np.mean(train_tok_lens):.1f})")
    ax.hist(base_tok_lens, bins=lbins, density=True, histtype="step", linewidth=2.0, color="#A35422", label=f"BLIP 零样本 (均值 {np.mean(base_tok_lens):.1f})")
    ax.hist(dedup_tok_lens, bins=lbins, density=True, histtype="step", linewidth=2.2, color="#2358A2", label=f"A200 去重原格式 (均值 {np.mean(dedup_tok_lens):.1f})")
    ax.hist(dedup_fmt_tok_lens, bins=lbins, density=True, histtype="step", linewidth=2.0, linestyle="--", color="#087F73", label=f"A200 加句号 (均值 {np.mean(dedup_fmt_tok_lens):.1f})")
    ax.set_title("B. 句长分布对比（sacrebleu 13a 词元数）", fontweight="bold", pad=8)
    ax.set_xlabel("词元数 / 句")
    ax.set_ylabel("密度")
    ax.legend(frameon=False, fontsize=8.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Reference format composition
    ax = axes[1, 0]
    ax.set_facecolor("#FFFFFF")
    labels = ["首字母大写", "句末含句号\n(含 ' .')", "句末无标点", "首字母小写"]
    vals = [
        train_style["starts_upper_pct"],
        round(train_style["ends_space_period_pct"] + train_style["ends_tight_period_pct"], 2),
        train_style["ends_no_punct_pct"],
        train_style["starts_lower_pct"],
    ]
    colors = ["#2358A2", "#087F73", "#A35422", "#70549B"]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_title("C. 训练集人工标注格式特征（解释 +7.5 格式分来源）", fontweight="bold", pad=8)
    ax.set_ylabel("占比 (%)")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Top opening bigrams
    ax = axes[1, 1]
    ax.set_facecolor("#FFFFFF")
    bgs = [bg for bg, _ in reversed(top_bigrams[:10])]
    cnts = [c for _, c in reversed(top_bigrams[:10])]
    ax.barh(bgs, cnts, color="#2358A2", alpha=0.85, height=0.65)
    for i, c in enumerate(cnts):
        ax.text(c + 15, i, f"{c} ({100.0 * c / train_style['total_captions']:.1f}%)", va="center", fontsize=8.8)
    ax.set_xlim(0, max(cnts) * 1.28)
    ax.set_title("D. 训练集最高频前 10 开头双词结构", fontweight="bold", pad=8)
    ax.set_xlabel("出现次数（共 10,000 条训练标注）")
    ax.grid(axis="x", alpha=0.25)

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_error_diagnosis(out_path: Path, stage_rows, human_loo_4ref, base_sbleu, dedup_raw_sbleu, dedup_fmt_sbleu):
    configure_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), facecolor="#F6F8FC")
    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.14, top=0.83, wspace=0.26)
    fig.suptitle("验证集（500 图）n-gram 拆解与逐图 BLEU 诊断", fontsize=14, fontweight="bold", y=0.95)

    # Panel A: n-gram precision & BP progression
    ax = axes[0]
    ax.set_facecolor("#FFFFFF")
    metrics_labels = ["1-gram", "2-gram", "3-gram", "4-gram", "BP×100", "BLEU-4"]
    x = np.arange(len(metrics_labels))
    width = 0.20
    palette = ["#A35422", "#2358A2", "#087F73", "#70549B"]
    selected = [
        ("BLIP 零样本 (原)", stage_rows["blip_base_raw"]),
        ("A200 去重 (原)", stage_rows["a200_dedup_raw"]),
        ("A200 去重 (格式)", stage_rows["a200_dedup_fmt"]),
        ("人工参考(4 ref 留一)", human_loo_4ref),
    ]
    for idx, (label, row) in enumerate(selected):
        vals = [*row["precisions"], row["bp"] * 100.0, row["bleu_4"]]
        offset = (idx - 1.5) * width
        ax.bar(x + offset, vals, width=width, label=label, color=palette[idx], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.set_ylim(0, 126)
    ax.set_ylabel("分数 / 精确率 (%)")
    ax.set_title("A. 1~4-gram 精确率、简短惩罚与人工上界对照", fontweight="bold", pad=8)
    ax.legend(frameon=False, fontsize=8.4, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.99))
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Per-image sentence BLEU distribution
    ax = axes[1]
    ax.set_facecolor("#FFFFFF")
    bins = np.linspace(0, 100, 21)
    ax.hist(base_sbleu, bins=bins, alpha=0.35, color="#A35422", label=f"BLIP 零样本 (中位 {np.median(base_sbleu):.1f})")
    ax.hist(dedup_raw_sbleu, bins=bins, alpha=0.45, color="#2358A2", label=f"A200 去重原格式 (中位 {np.median(dedup_raw_sbleu):.1f})")
    ax.hist(dedup_fmt_sbleu, bins=bins, histtype="step", linewidth=2.2, color="#087F73", label=f"A200 去重格式化 (中位 {np.median(dedup_fmt_sbleu):.1f})")
    ax.set_title("B. 验证集 500 张图逐图 Sentence-BLEU 分布", fontweight="bold", pad=8)
    ax.set_xlabel("单图 Sentence-BLEU（smooth=exp）")
    ax.set_ylabel("图像数量")
    ax.legend(frameon=False, fontsize=8.8)
    ax.grid(axis="y", alpha=0.25)

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists; choose a new --out directory.")

    with ZipFile(ARCHIVE) as archive:
        val_ids, val_ref_streams, test_ids = read_inputs(archive)
        all_caption_rows = read_table(archive, "data/captions.txt", ["image", "caption"])

    # Load split to separate train_ids and val_ids cleanly
    with (BASELINE / "split.csv").open(encoding="utf-8", newline="") as stream:
        split_rows = list(csv.DictReader(stream))
    train_ids = [r["image_id"] for r in split_rows if r["split"] == "train"]
    train_set = set(train_ids)
    val_set = set(val_ids)

    raw_train_caps, raw_val_caps = [], []
    train_caps_by_img = defaultdict(list)
    val_caps_by_img = defaultdict(list)
    for img, cap in all_caption_rows:
        if img in train_set:
            raw_train_caps.append(cap.strip())
            train_caps_by_img[img].append(normalize_caption(cap))
        elif img in val_set:
            raw_val_caps.append(cap.strip())
            val_caps_by_img[img].append(normalize_caption(cap))

    # 1. Image integrity & duplicate MD5 check
    data_img_dir = Path("data") / ROOT / "data/images"
    test_img_dir = Path("data") / ROOT / "test/images"
    labeled_stats, _, _, labeled_ratios, labeled_hashes = inspect_images(data_img_dir, train_ids + val_ids)
    test_stats, _, _, test_ratios, test_hashes = inspect_images(test_img_dir, test_ids)

    hash_to_imgs = defaultdict(list)
    for img in train_ids:
        hash_to_imgs[labeled_hashes[img]].append(("train", img))
    for img in val_ids:
        hash_to_imgs[labeled_hashes[img]].append(("val", img))
    for img in test_ids:
        hash_to_imgs[test_hashes[img]].append(("test", img))
    exact_dup_groups = [grp for grp in hash_to_imgs.values() if len(grp) > 1]

    # 2. Caption style & vocabulary (train-only for vocab)
    train_style, _, train_tok_lens = caption_style_stats(raw_train_caps)
    val_style, _, _ = caption_style_stats(raw_val_caps)

    train_word_counts = Counter()
    train_last_word_counts = Counter()
    opening_bigrams = Counter()
    for cap in [normalize_caption(c) for c in raw_train_caps]:
        words = re.findall(r"[a-zA-Z]+", cap.lower())
        train_word_counts.update(words)
        if words:
            train_last_word_counts[words[-1]] += 1
        if len(words) >= 2:
            opening_bigrams[f"{words[0]} {words[1]}"] += 1

    # 3. BLEU evaluation & human leave-one-out 4-ref agreement benchmark
    bleu = BLEU(tokenize="13a", smooth_method="exp")
    expected_sig = json.loads(Path("runs/blip_base/metrics.json").read_text(encoding="utf-8"))["bleu_signature"]

    def score_corpus(hyps, refs):
        res = bleu.corpus_score(hyps, refs)
        return {
            "bleu_4": round(res.score, 4),
            "bp": round(res.bp, 4),
            "precisions": [round(p, 2) for p in res.precisions],
            "mean_tokens": round(res.sys_len / len(hyps), 3),
            "ref_mean_tokens": round(res.ref_len / len(hyps), 3),
        }

    # Read saved predictions
    base_ids, base_preds = read_col(BLIP_BASE_VAL, "caption")
    sel_ids, a200_def_preds = read_col(A200_SELECTIONS, "default")
    dedup_ids, a200_dedup_preds = read_col(A200_DEDUP_VAL, "before")
    test_sub_ids, a200_test_preds = read_col(A200_TEST_SUB, "caption")
    assert base_ids == val_ids == sel_ids == dedup_ids

    a200_dedup_fmt = [format_caption(c, True, True) for c in a200_dedup_preds]
    base_fmt = [format_caption(c, True, True) for c in base_preds]

    stage_rows = {
        "blip_base_raw": score_corpus(base_preds, val_ref_streams),
        "blip_base_fmt": score_corpus(base_fmt, val_ref_streams),
        "a200_default_raw": score_corpus(a200_def_preds, val_ref_streams),
        "a200_dedup_raw": score_corpus(a200_dedup_preds, val_ref_streams),
        "a200_dedup_fmt": score_corpus(a200_dedup_fmt, val_ref_streams),
    }
    actual_sig = str(bleu.get_signature())
    if actual_sig != expected_sig:
        raise ValueError(f"BLEU signature mismatch: {actual_sig} vs {expected_sig}")

    # Leave-one-out human agreement (4 references)
    loo_scores = []
    for k in range(5):
        hyp_k = list(val_ref_streams[k])
        refs_4 = [val_ref_streams[j] for j in range(5) if j != k]
        loo_scores.append(score_corpus(hyp_k, refs_4))
    human_loo_4ref = {
        "bleu_4": round(float(np.mean([s["bleu_4"] for s in loo_scores])), 4),
        "bp": round(float(np.mean([s["bp"] for s in loo_scores])), 4),
        "precisions": [round(float(np.mean([s["precisions"][i] for s in loo_scores])), 2) for i in range(4)],
        "mean_tokens": round(float(np.mean([s["mean_tokens"] for s in loo_scores])), 3),
        "note": "Average of 5 leave-one-out human reference streams scored against the remaining 4 references (slightly stricter than 5-ref scoring).",
    }

    # 4. Per-image token length & sentence BLEU diagnostics
    tok = bleu.tokenizer
    base_tok_lens = [len(tok(c).split()) for c in base_preds]
    dedup_tok_lens = [len(tok(c).split()) for c in a200_dedup_preds]
    dedup_fmt_tok_lens = [len(tok(c).split()) for c in a200_dedup_fmt]

    sent_bleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=True)
    per_img_rows = []
    shorter_than_min_ref = 0
    longer_than_max_ref = 0
    for idx, img in enumerate(val_ids):
        refs = val_caps_by_img[img]
        ref_lens = [len(tok(r).split()) for r in refs]
        sb_base = sent_bleu.sentence_score(base_preds[idx], refs).score
        sb_raw = sent_bleu.sentence_score(a200_dedup_preds[idx], refs).score
        sb_fmt = sent_bleu.sentence_score(a200_dedup_fmt[idx], refs).score
        if dedup_fmt_tok_lens[idx] < min(ref_lens):
            shorter_than_min_ref += 1
        elif dedup_fmt_tok_lens[idx] > max(ref_lens):
            longer_than_max_ref += 1
        per_img_rows.append({
            "image_id": img,
            "blip_base": base_preds[idx],
            "a200_dedup_raw": a200_dedup_preds[idx],
            "a200_dedup_fmt": a200_dedup_fmt[idx],
            "pred_tok_len_fmt": dedup_fmt_tok_lens[idx],
            "ref_min_tok_len": min(ref_lens),
            "ref_med_tok_len": float(np.median(ref_lens)),
            "ref_max_tok_len": max(ref_lens),
            "sbleu_base_raw": round(sb_base, 2),
            "sbleu_a200_raw": round(sb_raw, 2),
            "sbleu_a200_fmt": round(sb_fmt, 2),
            "ref_0": refs[0],
            "ref_1": refs[1],
        })

    # 5. Suspicious truncation detection (train-only vocab)
    val_trunc = detect_suspicious_truncations(val_ids, a200_dedup_preds, train_word_counts, train_last_word_counts)
    test_trunc = detect_suspicious_truncations(test_sub_ids, a200_test_preds, train_word_counts, train_last_word_counts)

    # Sort worst & best by formatted sentence BLEU (isolating visual/semantic errors from format noise)
    sorted_by_fmt = sorted(per_img_rows, key=lambda r: r["sbleu_a200_fmt"])
    worst_15 = sorted_by_fmt[:15]
    best_5 = sorted_by_fmt[-5:][::-1]

    args.out.mkdir(parents=True)
    with (args.out / "val_error_breakdown.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_img_rows[0]))
        writer.writeheader()
        writer.writerows(per_img_rows)

    summary = {
        "bleu_signature": actual_sig,
        "images": {
            "labeled_2500": labeled_stats,
            "test_500": test_stats,
            "exact_md5_duplicate_groups": exact_dup_groups,
        },
        "caption_style": {
            "train_10000": train_style,
            "val_2500": val_style,
            "train_vocab_size": len(train_word_counts),
            "train_top15_opening_bigrams": opening_bigrams.most_common(15),
        },
        "stage_corpus_bleu": stage_rows,
        "human_leave_one_out_4ref": human_loo_4ref,
        "a200_length_vs_refs_500val": {
            "shorter_than_shortest_ref_count": shorter_than_min_ref,
            "within_ref_range_count": len(val_ids) - shorter_than_min_ref - longer_than_max_ref,
            "longer_than_longest_ref_count": longer_than_max_ref,
            "sbleu_fmt_below_15_count": sum(1 for r in per_img_rows if r["sbleu_a200_fmt"] < 15.0),
            "sbleu_fmt_above_50_count": sum(1 for r in per_img_rows if r["sbleu_a200_fmt"] >= 50.0),
        },
        "suspicious_truncations": {
            "val_500_count": len(val_trunc),
            "val_500_examples": val_trunc,
            "test_500_count": len(test_trunc),
            "test_500_examples": test_trunc,
        },
        "worst_15_val_by_formatted_sbleu": worst_15,
        "best_5_val_by_formatted_sbleu": best_5,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    plot_eda_overview(
        args.out / "eda_dataset_overview.png",
        labeled_ratios,
        test_ratios,
        train_tok_lens,
        base_tok_lens,
        dedup_tok_lens,
        dedup_fmt_tok_lens,
        train_style,
        opening_bigrams.most_common(15),
    )
    plot_error_diagnosis(
        args.out / "a200_error_diagnosis.png",
        stage_rows,
        human_loo_4ref,
        [r["sbleu_base_raw"] for r in per_img_rows],
        [r["sbleu_a200_raw"] for r in per_img_rows],
        [r["sbleu_a200_fmt"] for r in per_img_rows],
    )
    print(f"EDA & error diagnosis saved to {args.out.resolve()}")
    print(f"Exact MD5 duplicate image groups: {len(exact_dup_groups)}")
    print(f"Train vocab size: {len(train_word_counts)}, train mean tokens: {train_style['bleu13a_tok_len_mean']}")
    print(f"Human LOO (4-ref) BLEU-4: {human_loo_4ref['bleu_4']} | A200 dedup fmt: {stage_rows['a200_dedup_fmt']['bleu_4']} | raw: {stage_rows['a200_dedup_raw']['bleu_4']}")
    print(f"A200 shorter than shortest ref: {shorter_than_min_ref}/500 | val truncations: {len(val_trunc)} | test truncations: {len(test_trunc)}")


if __name__ == "__main__":
    main()
