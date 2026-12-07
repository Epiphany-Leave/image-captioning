"""CPU-only baseline diagnosis for Florence-2-base-ft (validation errors, training dynamics, and test audit)."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sacrebleu.metrics import BLEU

from blip_baseline import BASELINE, read_inputs
from fixed_caption import ARCHIVE, read_table
from validate_output_format import format_caption

FLORENCE_RUN = Path("runs/florence_last2_seed42")
OUT = Path("runs/yifan_florence_diagnosis")


def has_repeated_word_trigram(text: str) -> bool:
    words = text.lower().split()
    if len(words) < 6:
        return False
    seen = set()
    for i in range(len(words) - 2):
        tri = (words[i], words[i + 1], words[i + 2])
        if tri in seen:
            return True
        seen.add(tri)
    return False


def has_adjacent_repeat(text: str) -> bool:
    words = re.findall(r"[a-zA-Z]+", text.lower())
    return any(a == b for a, b in zip(words, words[1:]))


def detect_prefix_truncations(ids: list[str], caps: list[str], train_words: Counter, train_last: Counter):
    flagged = []
    for img_id, cap in zip(ids, caps, strict=True):
        words = re.findall(r"[a-zA-Z]+", cap.lower())
        if not words:
            continue
        last = words[-1]
        if len(last) >= 3 and train_words[last] <= 2 and train_last[last] == 0:
            cands = [
                f"{w}({c})"
                for w, c in train_words.most_common()
                if w.startswith(last) and len(w) > len(last) and c >= 10
            ][:5]
            if cands:
                flagged.append({
                    "image_id": img_id,
                    "caption": cap,
                    "final_word": last,
                    "train_word_count": train_words[last],
                    "prefix_candidates": cands,
                })
    return flagged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--florence-dir", type=Path, default=FLORENCE_RUN)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists; choose a new --out directory.")

    expected_sig = json.loads((args.florence_dir / "metrics.json").read_text(encoding="utf-8"))["signature"]
    with ZipFile(ARCHIVE) as archive:
        val_ids, val_refs, test_ids = read_inputs(archive)
        all_rows = read_table(archive, "data/captions.txt", ["image", "caption"])

    # Train-only vocabulary & capitalization statistics (strictly 2,000 train images)
    with (BASELINE / "split.csv").open(encoding="utf-8", newline="") as f:
        train_set = {r["image_id"] for r in csv.DictReader(f) if r["split"] == "train"}

    train_words_lower = Counter()
    train_last_lower = Counter()
    train_mid_caps = Counter()
    train_mid_lower = Counter()
    for img, cap in all_rows:
        if img not in train_set:
            continue
        toks = re.findall(r"[A-Za-z]+", cap)
        lows = [t.lower() for t in toks]
        train_words_lower.update(lows)
        if lows:
            train_last_lower[lows[-1]] += 1
        for t in toks[1:]:
            if t[0].isupper() and t.lower() != "i":
                train_mid_caps[t] += 1
            else:
                train_mid_lower[t.lower()] += 1

    # Load Florence validation and test predictions
    with (args.florence_dir / "validation_predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        val_rows = list(csv.DictReader(f))
    assert [r["image_id"] for r in val_rows] == val_ids
    val_raw = [r["caption_raw"] for r in val_rows]
    val_fmt = [r["caption_formatted"] for r in val_rows]

    with (args.florence_dir / "submission.csv").open(encoding="utf-8-sig", newline="") as f:
        test_rows = list(csv.DictReader(f))
    assert [r["image_id"] for r in test_rows] == test_ids
    test_caps = [r["caption"] for r in test_rows]

    # Exact BLEU verification
    bleu = BLEU(tokenize="13a", smooth_method="exp", references=val_refs)
    z_raw = bleu.corpus_score(val_raw, None)
    z_fmt = bleu.corpus_score(val_fmt, None)
    assert str(bleu.get_signature()) == expected_sig

    # Check mid-sentence capitalized tokens in Florence outputs vs train reference frequency
    val_mid_caps = Counter()
    test_mid_caps = Counter()
    for cap in val_fmt:
        for t in re.findall(r"[A-Za-z]+", cap)[1:]:
            if t[0].isupper() and t.lower() != "i":
                val_mid_caps[t] += 1
    for cap in test_caps:
        for t in re.findall(r"[A-Za-z]+", cap)[1:]:
            if t[0].isupper() and t.lower() != "i":
                test_mid_caps[t] += 1

    mid_cap_audit = []
    for tok, cnt in val_mid_caps.most_common(20):
        mid_cap_audit.append({
            "token": tok,
            "val_count": cnt,
            "test_count": test_mid_caps[tok],
            "train_mid_cap_count": train_mid_caps[tok],
            "train_mid_lower_count": train_mid_lower[tok.lower()],
        })

    # Sentence-level diagnostics & length comparison against 5 references
    sbleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=True)
    ref_list = [[val_refs[r][i] for r in range(5)] for i in range(len(val_ids))]
    per_img = []
    shorter_than_min = 0
    longer_than_max = 0
    len_ratios = []
    for i, (img_id, cap, refs) in enumerate(zip(val_ids, val_fmt, ref_list, strict=True)):
        sc = sbleu.sentence_score(cap, refs).score
        c_len = len(cap.split())
        r_lens = [len(r.split()) for r in refs]
        if c_len < min(r_lens):
            shorter_than_min += 1
        if c_len > max(r_lens):
            longer_than_max += 1
        len_ratios.append(c_len / (sum(r_lens) / len(r_lens)))
        per_img.append({
            "image_id": img_id,
            "caption": cap,
            "sentence_bleu": round(sc, 2),
            "pred_words": c_len,
            "ref_min_words": min(r_lens),
            "ref_mean_words": round(sum(r_lens) / len(r_lens), 2),
            "ref_max_words": max(r_lens),
            "ref_0": refs[0],
            "ref_1": refs[1],
            "ref_2": refs[2],
        })

    per_img_sorted = sorted(per_img, key=lambda x: x["sentence_bleu"])
    sbleu_arr = np.array([x["sentence_bleu"] for x in per_img])

    # Training dynamics summary from training.csv
    with (args.florence_dir / "training.csv").open(encoding="utf-8", newline="") as f:
        tr_rows = list(csv.DictReader(f))
    tr_losses = [float(r["loss"]) for r in tr_rows]
    tr_grads = [float(r["grad_norm"]) for r in tr_rows]
    windows = []
    for start in range(0, len(tr_losses), 125):
        end = min(len(tr_losses), start + 125)
        windows.append({
            "steps": f"{start + 1}-{end}",
            "mean_loss": round(float(np.mean(tr_losses[start:end])), 4),
            "mean_grad": round(float(np.mean(tr_grads[start:end])), 4),
            "max_grad": round(float(np.max(tr_grads[start:end])), 4),
        })

    # Length bucket BLEU (check whether Florence loses more on short or long captions)
    buckets = {"<=7w": [], "8-10w": [], "11-13w": [], ">=14w": []}
    for x in per_img:
        w = x["pred_words"]
        if w <= 7:
            buckets["<=7w"].append(x["sentence_bleu"])
        elif w <= 10:
            buckets["8-10w"].append(x["sentence_bleu"])
        elif w <= 13:
            buckets["11-13w"].append(x["sentence_bleu"])
        else:
            buckets[">=14w"].append(x["sentence_bleu"])
    bucket_summary = {
        k: {"count": len(v), "mean_sbleu": round(float(np.mean(v)), 2) if v else None}
        for k, v in buckets.items()
    }

    val_truncs = detect_prefix_truncations(val_ids, val_fmt, train_words_lower, train_last_lower)
    test_truncs = detect_prefix_truncations(test_ids, test_caps, train_words_lower, train_last_lower)

    report = {
        "signature": expected_sig,
        "verified_val_bleu4": {
            "raw": round(z_raw.score, 4),
            "formatted": round(z_fmt.score, 4),
            "bp": round(z_fmt.bp, 4),
            "mean_tokens": round(z_fmt.sys_len / len(val_ids), 3),
            "precisions": [round(p, 2) for p in z_fmt.precisions],
        },
        "quality_audit": {
            "val_repeated_trigrams": sum(has_repeated_word_trigram(c) for c in val_fmt),
            "val_adjacent_repeats": sum(has_adjacent_repeat(c) for c in val_fmt),
            "val_prefix_truncations": len(val_truncs),
            "val_truncation_examples": val_truncs,
            "test_repeated_trigrams": sum(has_repeated_word_trigram(c) for c in test_caps),
            "test_adjacent_repeats": sum(has_adjacent_repeat(c) for c in test_caps),
            "test_prefix_truncations": len(test_truncs),
            "test_truncation_examples": test_truncs,
            "val_raw_vs_fmt_diff_count": sum(a != b for a, b in zip(val_raw, val_fmt)),
        },
        "length_diagnostics": {
            "shorter_than_min_ref": shorter_than_min,
            "longer_than_max_ref": longer_than_max,
            "mean_pred_to_ref_word_ratio": round(float(np.mean(len_ratios)), 4),
            "length_buckets": bucket_summary,
        },
        "sentence_bleu_percentiles": {
            "p10": round(float(np.percentile(sbleu_arr, 10)), 2),
            "p25": round(float(np.percentile(sbleu_arr, 25)), 2),
            "p50": round(float(np.percentile(sbleu_arr, 50)), 2),
            "p75": round(float(np.percentile(sbleu_arr, 75)), 2),
            "p90": round(float(np.percentile(sbleu_arr, 90)), 2),
            "mean": round(float(np.mean(sbleu_arr)), 2),
        },
        "mid_sentence_capitalization_audit": mid_cap_audit,
        "training_windows_125steps": windows,
        "worst_20_val": per_img_sorted[:20],
        "best_5_val": per_img_sorted[-5:][::-1],
    }

    args.out.mkdir(parents=True)
    (args.out / "diagnosis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (args.out / "val_per_image.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_img_sorted[0].keys()))
        w.writeheader()
        w.writerows(per_img_sorted)

    print("=== Florence-2 Baseline Diagnosis (500 Val + 500 Test) ===")
    print(f"Verified BLEU-4: raw={z_raw.score:.4f}, fmt={z_fmt.score:.4f}, BP={z_fmt.bp:.4f}, mean_tok={z_fmt.sys_len/len(val_ids):.3f}")
    print("Quality audit:", json.dumps(report["quality_audit"], ensure_ascii=False))
    print("Length diagnostics:", json.dumps(report["length_diagnostics"], ensure_ascii=False))
    print("Sentence BLEU percentiles:", report["sentence_bleu_percentiles"])
    print("Mid-sentence caps (top 10):", json.dumps(mid_cap_audit[:10], ensure_ascii=False))
    print("Training 125-step windows:", json.dumps(windows, ensure_ascii=False))
    print("\nWorst 10 validation captions:")
    for x in per_img_sorted[:10]:
        print(f"  [{x['image_id']}] sBLEU={x['sentence_bleu']:5.2f} ({x['pred_words']}w vs ref {x['ref_min_words']}-{x['ref_max_words']}w)")
        print(f"    Pred: {x['caption']}")
        print(f"    Ref0: {x['ref_0']}")


if __name__ == "__main__":
    main()
