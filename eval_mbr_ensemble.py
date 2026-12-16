"""Cross-architecture MBR Decoding ensemble (BLIP-base A200 + GIT-base) & GIT residual error analysis (CPU-only)."""

import argparse
import csv
import json
import random
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sacrebleu.metrics import BLEU

from blip_baseline import COLUMNS, read_inputs, write_predictions
from fixed_caption import ARCHIVE
from validate_output_format import format_caption

OUT = Path("runs/yifan_mbr_blip_git")
BLIP_VAL_CANDS = Path("runs/blip_rerank_a200/candidates.csv")
BLIP_VAL_DEDUP = Path("runs/blip_clip_completion/validation_comparison.csv")
BLIP_TEST_CANDS = Path("runs/blip_rerank_a200/test/candidates.csv")
BLIP_TEST_DEDUP = Path("runs/blip_rerank_a200_no_repeat3/test_adjacent_merged/submission.csv")
GIT_VAL_CANDS = Path("runs/yifan_git_base_all5_ep2/val_candidates.json")
GIT_TEST_CANDS = Path("runs/yifan_git_base_all5_ep2/test_candidates.json")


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


def norm_for_mbr(text: str) -> str:
    """Normalize punctuation/case purely for fair cross-family consensus comparison."""
    s = text.strip().lower()
    s = re.sub(r"\s*'\s*s\b", "'s", s)
    s = re.sub(r"[.!?]+$", "", s).strip()
    return " ".join(s.split())


def load_blip_candidates(cands_csv: Path, dedup_csv: Path, dedup_col: str, expected_ids: list[str]):
    with cands_csv.open(encoding="utf-8-sig", newline="") as f:
        cand_rows = list(csv.DictReader(f))
    with dedup_csv.open(encoding="utf-8-sig", newline="") as f:
        dedup_rows = list(csv.DictReader(f))
    if [r["image_id"] for r in cand_rows] != expected_ids or [r["image_id"] for r in dedup_rows] != expected_ids:
        raise ValueError("BLIP candidate image IDs do not match expected split order.")

    out = []
    for cr, dr in zip(cand_rows, dedup_rows, strict=True):
        # Put dedupped primary prediction first, then other decoding modes
        raw_list = [dr[dedup_col], cr["default"], cr["greedy"], cr["beam3_lp1"]]
        clean_list = []
        seen = set()
        for c in raw_list:
            c_clean = " ".join(c.split())
            if not c_clean or has_repeated_word_trigram(c_clean):
                continue
            key = norm_for_mbr(c_clean)
            if key not in seen:
                seen.add(key)
                clean_list.append(c_clean)
        if not clean_list:
            clean_list = [" ".join(dr[dedup_col].split())]
        out.append(clean_list)
    return out


def load_git_candidates(cands_json: Path, expected_ids: list[str]):
    data = json.loads(cands_json.read_text(encoding="utf-8"))
    out = []
    for img_id in expected_ids:
        raw_list = data[img_id]
        clean_list = []
        seen = set()
        for c in raw_list:
            c_clean = " ".join(c.split())
            if not c_clean:
                continue
            key = norm_for_mbr(c_clean)
            if key not in seen:
                seen.add(key)
                clean_list.append(c_clean)
        if not clean_list:
            clean_list = [" ".join(raw_list[0].split())]
        out.append(clean_list)
    return out


def build_rank_weights(n: int, decay: float = 0.75) -> list[float]:
    raw = [decay ** i for i in range(n)]
    s = sum(raw)
    return [x / s for x in raw]


def mbr_select_all(blip_cands, git_cands, w_git: float, *, rank_decay: float = 0.75, candidate_pool: str = "both"):
    """Select one caption per image maximizing weighted expected pairwise sentence-BLEU."""
    w_blip = 1.0 - w_git
    sbleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=True)
    selected_raw = []
    selected_sources = []

    for b_list, g_list in zip(blip_cands, git_cands, strict=True):
        # Build pseudo-reference distribution (normalized lowercase without period for fair cross-family vote)
        bw = build_rank_weights(len(b_list), decay=rank_decay)
        gw = build_rank_weights(len(g_list), decay=rank_decay)
        pseudo_refs = []
        for c, wt in zip(b_list, bw):
            pseudo_refs.append((norm_for_mbr(c), w_blip * wt))
        for c, wt in zip(g_list, gw):
            pseudo_refs.append((norm_for_mbr(c), w_git * wt))

        # Candidate hypotheses to choose among
        hyps = []
        if candidate_pool in ("both", "git_only"):
            for idx, c in enumerate(g_list):
                hyps.append((c, norm_for_mbr(c), f"git_rank{idx + 1}"))
        if candidate_pool in ("both", "blip_only"):
            for idx, c in enumerate(b_list):
                hyps.append((c, norm_for_mbr(c), f"blip_rank{idx + 1}"))

        # Deduplicate identical normalized hypotheses (prefer GIT surface form when identical since GIT has period)
        uniq_hyps = []
        seen_h = set()
        for orig, norm_h, src in hyps:
            if norm_h not in seen_h:
                seen_h.add(norm_h)
                uniq_hyps.append((orig, norm_h, src))

        best_score = -1.0
        best_orig = uniq_hyps[0][0]
        best_src = uniq_hyps[0][2]
        for orig, norm_h, src in uniq_hyps:
            expected_bleu = 0.0
            for ref_norm, ref_wt in pseudo_refs:
                if norm_h == ref_norm:
                    sim = 100.0
                else:
                    sim = sbleu.sentence_score(norm_h, [ref_norm]).score
                expected_bleu += ref_wt * sim
            if expected_bleu > best_score:
                best_score = expected_bleu
                best_orig = orig
                best_src = src

        selected_raw.append(best_orig)
        selected_sources.append(best_src)

    return selected_raw, selected_sources


def eval_system(captions: list[str], references, expected_sig: str):
    bleu = BLEU(tokenize="13a", smooth_method="exp")
    raw_res = bleu.corpus_score(captions, references)
    sig = str(bleu.get_signature())
    if sig != expected_sig:
        raise ValueError(f"BLEU signature mismatch: {sig}")
    fmt_caps = [format_caption(c, True, True) for c in captions]
    fmt_res = bleu.corpus_score(fmt_caps, references)
    return {
        "raw": {
            "bleu_4": round(raw_res.score, 4),
            "bp": round(raw_res.bp, 4),
            "mean_tokens": round(raw_res.sys_len / len(captions), 3),
            "precisions": [round(p, 2) for p in raw_res.precisions],
            "repeated_trigrams": sum(has_repeated_word_trigram(c) for c in captions),
        },
        "capitalized_and_period": {
            "bleu_4": round(fmt_res.score, 4),
            "bp": round(fmt_res.bp, 4),
            "mean_tokens": round(fmt_res.sys_len / len(captions), 3),
            "precisions": [round(p, 2) for p in fmt_res.precisions],
        },
    }


def paired_bootstrap_ci(hyp_a: list[str], hyp_b: list[str], references, n_draws: int = 10000, seed: int = 42):
    """Fast paired bootstrap CI on corpus BLEU-4 using precomputed per-sentence n-gram stats."""
    bleu = BLEU(tokenize="13a", smooth_method="exp")
    n = len(hyp_a)
    # Precompute sufficient statistics per sentence using sacrebleu internal extract_stats
    # (exact corpus BLEU-4 from summed stats -> 10,000 draws takes ~0.3s!)
    ref_list_per_img = [[references[r][i] for r in range(len(references))] for i in range(n)]
    stats_a = np.array([bleu._extract_corpus_statistics([hyp_a[i]], [[r] for r in ref_list_per_img[i]])[0] for i in range(n)], dtype=np.float64)
    stats_b = np.array([bleu._extract_corpus_statistics([hyp_b[i]], [[r] for r in ref_list_per_img[i]])[0] for i in range(n)], dtype=np.float64)

    def bleu_from_stats(arr_sum):
        return bleu._compute_score_from_stats(arr_sum.tolist()).score

    obs_a = bleu_from_stats(stats_a.sum(axis=0))
    obs_b = bleu_from_stats(stats_b.sum(axis=0))
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_draws, n))
    # Vectorized sums over draws
    sums_a = stats_a[idx].sum(axis=1)
    sums_b = stats_b[idx].sum(axis=1)
    diffs = np.empty(n_draws, dtype=np.float64)
    for d in range(n_draws):
        diffs[d] = bleu_from_stats(sums_a[d]) - bleu_from_stats(sums_b[d])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_gt_zero = float(np.mean(diffs > 0.0))
    return {
        "delta_bleu_4": round(float(obs_diff), 4),
        "paired_95_interval": [round(float(lo), 4), round(float(hi), 4)],
        "prob_a_better_than_b": round(p_gt_zero, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists; choose a new --out directory.")

    expected_sig = json.loads(Path("runs/blip_base/metrics.json").read_text(encoding="utf-8"))["bleu_signature"]
    with ZipFile(ARCHIVE) as archive:
        val_ids, val_refs, test_ids = read_inputs(archive)

    blip_val = load_blip_candidates(BLIP_VAL_CANDS, BLIP_VAL_DEDUP, "before", val_ids)
    git_val = load_git_candidates(GIT_VAL_CANDS, val_ids)
    blip_test = load_blip_candidates(BLIP_TEST_CANDS, BLIP_TEST_DEDUP, "caption", test_ids)
    git_test = load_git_candidates(GIT_TEST_CANDS, test_ids)

    blip_top1_val = [c[0] for c in blip_val]
    git_top1_val = [c[0] for c in git_val]

    # Single-model baselines
    results = {
        "single_blip_a200_dedup": eval_system(blip_top1_val, val_refs, expected_sig),
        "single_git_base_top1": eval_system(git_top1_val, val_refs, expected_sig),
    }

    # Zero-tuning MBR configs (both architectures, plus within-GIT MBR ablation)
    grid_configs = [
        ("mbr_git_only_self", 1.0, "git_only"),
        ("mbr_equal_50_50", 0.50, "both"),
        ("mbr_prior_60_40", 0.60, "both"),
        ("mbr_prior_65_35", 0.65, "both"),
        ("mbr_prior_70_30", 0.70, "both"),
        ("mbr_prior_75_25", 0.75, "both"),
    ]
    all_selections = {}
    all_sources = {}
    for name, w_git, pool in grid_configs:
        sel, srcs = mbr_select_all(blip_val, git_val, w_git=w_git, candidate_pool=pool)
        all_selections[name] = sel
        all_sources[name] = srcs
        ev = eval_system(sel, val_refs, expected_sig)
        n_from_git = sum(1 for s in srcs if s.startswith("git_"))
        n_from_blip = sum(1 for s in srcs if s.startswith("blip_"))
        ev["picked_from_git"] = n_from_git
        ev["picked_from_blip"] = n_from_blip
        results[name] = ev

    # Strictly nested 5-fold CV over the 500 val images to select w_git without val leakage
    rng = random.Random(42)
    order = list(range(len(val_ids)))
    rng.shuffle(order)
    folds = [order[k * 100 : (k + 1) * 100] for k in range(5)]
    weight_candidates = ["mbr_equal_50_50", "mbr_prior_60_40", "mbr_prior_65_35", "mbr_prior_70_30", "mbr_prior_75_25"]
    bleu_scorer = BLEU(tokenize="13a", smooth_method="exp")

    nested_preds = [""] * len(val_ids)
    nested_chosen_configs = []
    for k in range(5):
        val_idx = set(folds[k])
        train_idx = [i for i in range(len(val_ids)) if i not in val_idx]
        train_refs = [[val_refs[r][i] for i in train_idx] for r in range(5)]
        best_cfg = None
        best_sc = -1.0
        for cfg in weight_candidates:
            sub_hyps = [format_caption(all_selections[cfg][i], True, True) for i in train_idx]
            sc = bleu_scorer.corpus_score(sub_hyps, train_refs).score
            if sc > best_sc:
                best_sc = sc
                best_cfg = cfg
        nested_chosen_configs.append(best_cfg)
        for i in folds[k]:
            nested_preds[i] = all_selections[best_cfg][i]

    results["mbr_nested_5fold_cv"] = eval_system(nested_preds, val_refs, expected_sig)
    results["mbr_nested_5fold_cv"]["chosen_config_per_fold"] = nested_chosen_configs

    # Reference-assisted DIAGNOSTIC oracle upper bounds (strictly labeled diagnostic only)
    sbleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=True)
    ref_list_per_img = [[val_refs[r][i] for r in range(5)] for i in range(len(val_ids))]
    oracle_git, oracle_both = [], []
    git_beats_blip, blip_beats_git, ties = 0, 0, 0
    git_err_rows = []
    for i, img_id in enumerate(val_ids):
        refs = ref_list_per_img[i]
        # Top-1 head-to-head comparison (formatted)
        sc_g = sbleu.sentence_score(format_caption(git_top1_val[i], True, True), refs).score
        sc_b = sbleu.sentence_score(format_caption(blip_top1_val[i], True, True), refs).score
        if sc_g > sc_b + 1e-6:
            git_beats_blip += 1
        elif sc_b > sc_g + 1e-6:
            blip_beats_git += 1
        else:
            ties += 1
        git_err_rows.append({
            "image_id": img_id,
            "git_fmt": format_caption(git_top1_val[i], True, True),
            "blip_fmt": format_caption(blip_top1_val[i], True, True),
            "mbr_65_35_fmt": format_caption(all_selections["mbr_prior_65_35"][i], True, True),
            "mbr_source": all_sources["mbr_prior_65_35"][i],
            "sbleu_git_fmt": round(sc_g, 2),
            "sbleu_blip_fmt": round(sc_b, 2),
            "diff_git_minus_blip": round(sc_g - sc_b, 2),
            "ref_0": refs[0],
            "ref_1": refs[1],
        })
        best_g = max(git_val[i], key=lambda c: sbleu.sentence_score(format_caption(c, True, True), refs).score)
        best_all = max(git_val[i] + blip_val[i], key=lambda c: sbleu.sentence_score(format_caption(c, True, True), refs).score)
        oracle_git.append(best_g)
        oracle_both.append(best_all)

    oracle_stats = {
        "diagnostic_only_note": "Reference-assisted upper bounds for complementarity diagnosis only; never used for selection.",
        "git_top4_oracle_fmt_bleu4": eval_system(oracle_git, val_refs, expected_sig)["capitalized_and_period"]["bleu_4"],
        "blip_plus_git_oracle_fmt_bleu4": eval_system(oracle_both, val_refs, expected_sig)["capitalized_and_period"]["bleu_4"],
        "head_to_head_top1_formatted": {
            "git_wins": git_beats_blip,
            "blip_wins": blip_beats_git,
            "ties": ties,
        },
    }

    # Paired bootstrap CIs (formatted, fair common comparison)
    git_fmt_val = [format_caption(c, True, True) for c in git_top1_val]
    blip_fmt_val = [format_caption(c, True, True) for c in blip_top1_val]
    eq_fmt_val = [format_caption(c, True, True) for c in all_selections["mbr_equal_50_50"]]
    p65_fmt_val = [format_caption(c, True, True) for c in all_selections["mbr_prior_65_35"]]
    nested_fmt_val = [format_caption(c, True, True) for c in nested_preds]

    bootstraps = {
        "git_vs_blip_fmt": paired_bootstrap_ci(git_fmt_val, blip_fmt_val, val_refs),
        "mbr_50_50_vs_git_fmt": paired_bootstrap_ci(eq_fmt_val, git_fmt_val, val_refs),
        "mbr_65_35_vs_git_fmt": paired_bootstrap_ci(p65_fmt_val, git_fmt_val, val_refs),
        "mbr_nested_vs_git_fmt": paired_bootstrap_ci(nested_fmt_val, git_fmt_val, val_refs),
        "mbr_nested_vs_blip_fmt": paired_bootstrap_ci(nested_fmt_val, blip_fmt_val, val_refs),
    }

    # Also check apostrophe spacing frequency in GIT val/test
    git_apos_val = sum(1 for c in git_top1_val if " ' " in c)
    git_apos_test = sum(1 for c in [x[0] for x in git_test] if " ' " in c)

    # Generate test set predictions using majority-voted nested config
    from collections import Counter
    chosen_test_cfg = Counter(nested_chosen_configs).most_common(1)[0][0]
    chosen_w_git = dict((n, w) for n, w, _ in grid_configs)[chosen_test_cfg]
    test_mbr_raw, test_mbr_srcs = mbr_select_all(blip_test, git_test, w_git=chosen_w_git, candidate_pool="both")

    args.out.mkdir(parents=True)
    write_predictions(args.out / "val_mbr_nested_raw.csv", val_ids, nested_preds)
    write_predictions(args.out / "val_mbr_nested_formatted.csv", val_ids, nested_fmt_val)
    write_predictions(args.out / "submission_mbr_raw.csv", test_ids, test_mbr_raw)
    write_predictions(args.out / "submission_mbr_formatted.csv", test_ids, [format_caption(c, True, True) for c in test_mbr_raw])

    with (args.out / "git_vs_blip_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(git_err_rows[0]))
        w.writeheader()
        w.writerows(git_err_rows)

    worst_12_git = sorted(git_err_rows, key=lambda r: r["sbleu_git_fmt"])[:12]
    biggest_blip_rescues = sorted(git_err_rows, key=lambda r: r["diff_git_minus_blip"])[:10]

    report = {
        "bleu_signature": expected_sig,
        "results": results,
        "paired_bootstrap_10000_fmt": bootstraps,
        "complementarity_diagnostics": oracle_stats,
        "git_apostrophe_space_count": {"val_500": git_apos_val, "test_500": git_apos_test},
        "test_mbr_config": {
            "selected_by_nested_cv_majority": chosen_test_cfg,
            "w_git": chosen_w_git,
            "test_picked_from_git": sum(1 for s in test_mbr_srcs if s.startswith("git_")),
            "test_picked_from_blip": sum(1 for s in test_mbr_srcs if s.startswith("blip_")),
        },
        "worst_12_git_val": worst_12_git,
        "top_10_blip_rescues_over_git": biggest_blip_rescues,
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== Cross-Architecture MBR Results (500 Val Images) ===")
    for k, v in results.items():
        extra = f" | git={v['picked_from_git']}, blip={v['picked_from_blip']}" if "picked_from_git" in v else ""
        print(f"  {k:24s}: raw={v['raw']['bleu_4']:7.4f} | fmt={v['capitalized_and_period']['bleu_4']:7.4f} (BP={v['capitalized_and_period']['bp']:.4f}){extra}")
    print("\n=== Paired Bootstrap (10,000 draws, formatted BLEU-4) ===")
    for k, v in bootstraps.items():
        print(f"  {k:26s}: delta={v['delta_bleu_4']:+.4f}, 95% CI={v['paired_95_interval']}, P(>0)={v['prob_a_better_than_b']:.3f}")
    print("\n=== Complementarity Diagnostics (reference-assisted upper bound) ===")
    print(json.dumps(oracle_stats, indent=2))
    print(f"GIT apostrophe-space count: val={git_apos_val}/500, test={git_apos_test}/500")


if __name__ == "__main__":
    main()
