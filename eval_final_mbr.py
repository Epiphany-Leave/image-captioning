"""Stage C: Multi-model lightweight MBR consensus fusion (BLIP-base A200 + GIT-base variants, CPU-only)."""

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sacrebleu.metrics import BLEU

from analyze_dataset_and_errors import detect_suspicious_truncations, normalize_caption
from blip_baseline import BASELINE, COLUMNS, read_inputs, write_predictions
from eval_mbr_ensemble import (
    BLIP_TEST_CANDS,
    BLIP_TEST_DEDUP,
    BLIP_VAL_CANDS,
    BLIP_VAL_DEDUP,
    build_rank_weights,
    eval_system,
    has_repeated_word_trigram,
    load_blip_candidates,
    load_git_candidates,
    norm_for_mbr,
    paired_bootstrap_ci,
)
from fixed_caption import ARCHIVE, read_table
from validate_output_format import format_caption

OUT = Path("runs/yifan_stage_c_final_mbr")
GIT_Y1B_VAL = Path("runs/yifan_git_base_all5_ep2/val_candidates.json")
GIT_Y1B_TEST = Path("runs/yifan_git_base_all5_ep2/test_candidates.json")
GIT_Y4C_VAL = Path("runs/yifan_git_base_frozen_vision_lr1e5/val_candidates.json")
GIT_Y4C_TEST = Path("runs/yifan_git_base_frozen_vision_lr1e5/test_candidates.json")
GIT_Y4B1B_VAL = Path("runs/yifan_git_base_ep1_lr24e5/val_candidates.json")
GIT_Y4B1B_TEST = Path("runs/yifan_git_base_ep1_lr24e5/test_candidates.json")


def mbr_multi_model(model_cands_dict: dict[str, list[list[str]]], weights: dict[str, float], *, rank_decay: float = 0.75):
    """Reference-free weighted MBR across an arbitrary dictionary of models."""
    sbleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=True)
    model_names = [m for m, w in weights.items() if w > 0]
    w_sum = sum(weights[m] for m in model_names)
    norm_w = {m: weights[m] / w_sum for m in model_names}
    n_imgs = len(next(iter(model_cands_dict.values())))

    selected_raw, selected_src = [], []
    for i in range(n_imgs):
        pseudo_refs = []
        hyps = []
        # Order models by descending weight so ties prefer higher-weight clean surface forms (with period)
        ordered = sorted(model_names, key=lambda m: (-norm_w[m], m))
        for m in ordered:
            c_list = model_cands_dict[m][i]
            rw = build_rank_weights(len(c_list), decay=rank_decay)
            for idx, (c, wt) in enumerate(zip(c_list, rw)):
                nc = norm_for_mbr(c)
                pseudo_refs.append((nc, norm_w[m] * wt))
                hyps.append((c, nc, f"{m}_r{idx + 1}"))

        uniq_hyps = []
        seen = set()
        for orig, nc, src in hyps:
            if nc not in seen:
                seen.add(nc)
                uniq_hyps.append((orig, nc, src))

        best_score = -1.0
        best_orig, best_src = uniq_hyps[0][0], uniq_hyps[0][2]
        for orig, nc, src in uniq_hyps:
            expected = 0.0
            for ref_nc, ref_wt in pseudo_refs:
                sim = 100.0 if nc == ref_nc else sbleu.sentence_score(nc, [ref_nc]).score
                expected += ref_wt * sim
            if expected > best_score:
                best_score = expected
                best_orig = orig
                best_src = src
        selected_raw.append(best_orig)
        selected_src.append(best_src)
    return selected_raw, selected_src


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists; choose a new --out directory.")

    expected_sig = json.loads(Path("runs/blip_base/metrics.json").read_text(encoding="utf-8"))["bleu_signature"]
    with ZipFile(ARCHIVE) as archive:
        val_ids, val_refs, test_ids = read_inputs(archive)
        all_rows = read_table(archive, "data/captions.txt", ["image", "caption"])

    # Train-only vocab for truncation audit on final outputs
    with (BASELINE / "split.csv").open(encoding="utf-8", newline="") as f:
        train_set = {r["image_id"] for r in csv.DictReader(f) if r["split"] == "train"}
    tw, tlast = Counter(), Counter()
    for img, cap in all_rows:
        if img in train_set:
            words = re.findall(r"[a-zA-Z]+", normalize_caption(cap).lower())
            tw.update(words)
            if words:
                tlast[words[-1]] += 1

    val_models = {
        "blip_a200": load_blip_candidates(BLIP_VAL_CANDS, BLIP_VAL_DEDUP, "before", val_ids),
        "git_y1b": load_git_candidates(GIT_Y1B_VAL, val_ids),
        "git_y4c": load_git_candidates(GIT_Y4C_VAL, val_ids),
        "git_y4b1b": load_git_candidates(GIT_Y4B1B_VAL, val_ids),
    }
    test_models = {
        "blip_a200": load_blip_candidates(BLIP_TEST_CANDS, BLIP_TEST_DEDUP, "caption", test_ids),
        "git_y1b": load_git_candidates(GIT_Y1B_TEST, test_ids),
        "git_y4c": load_git_candidates(GIT_Y4C_TEST, test_ids),
        "git_y4b1b": load_git_candidates(GIT_Y4B1B_TEST, test_ids),
    }

    # Candidate ensemble weight grid (clean, small simplex over 3-model and 4-model lightweight ensembles)
    configs = {
        "3m_equal": {"blip_a200": 1/3, "git_y1b": 1/3, "git_y4c": 1/3},
        "3m_25_45_30": {"blip_a200": 0.25, "git_y1b": 0.45, "git_y4c": 0.30},
        "3m_30_45_25": {"blip_a200": 0.30, "git_y1b": 0.45, "git_y4c": 0.25},
        "3m_20_50_30": {"blip_a200": 0.20, "git_y1b": 0.50, "git_y4c": 0.30},
        "3m_35_40_25": {"blip_a200": 0.35, "git_y1b": 0.40, "git_y4c": 0.25},
        "4m_equal": {"blip_a200": 0.25, "git_y1b": 0.25, "git_y4c": 0.25, "git_y4b1b": 0.25},
        "4m_25_35_25_15": {"blip_a200": 0.25, "git_y1b": 0.35, "git_y4c": 0.25, "git_y4b1b": 0.15},
        "4m_30_35_20_15": {"blip_a200": 0.30, "git_y1b": 0.35, "git_y4c": 0.20, "git_y4b1b": 0.15},
        "4m_20_40_25_15": {"blip_a200": 0.20, "git_y1b": 0.40, "git_y4c": 0.25, "git_y4b1b": 0.15},
    }

    results = {}
    for m in ("blip_a200", "git_y1b", "git_y4c", "git_y4b1b"):
        top1 = [c[0] for c in val_models[m]]
        results[f"single_{m}"] = eval_system(top1, val_refs, expected_sig)

    selections, sources = {}, {}
    for name, w in configs.items():
        sel, src = mbr_multi_model(val_models, w)
        selections[name] = sel
        sources[name] = src
        ev = eval_system(sel, val_refs, expected_sig)
        src_counts = Counter(s.rsplit("_r", 1)[0] for s in src)
        ev["source_counts"] = dict(src_counts)
        ev["weights"] = {k: round(v, 4) for k, v in w.items()}
        results[name] = ev

    # Strictly nested 5-fold CV across 3-model configs AND across all (3m+4m) configs
    rng = random.Random(42)
    order = list(range(len(val_ids)))
    rng.shuffle(order)
    folds = [order[k * 100 : (k + 1) * 100] for k in range(5)]
    bleu = BLEU(tokenize="13a", smooth_method="exp")

    def run_nested(cand_names: list[str]):
        oof = [""] * len(val_ids)
        chosen = []
        for k in range(5):
            val_idx = set(folds[k])
            tr_idx = [i for i in range(len(val_ids)) if i not in val_idx]
            tr_refs = [[val_refs[r][i] for i in tr_idx] for r in range(5)]
            best_c, best_s = None, -1.0
            for c in cand_names:
                hyps = [format_caption(selections[c][i], True, True) for i in tr_idx]
                sc = bleu.corpus_score(hyps, tr_refs).score
                if sc > best_s:
                    best_s = sc
                    best_c = c
            chosen.append(best_c)
            for i in folds[k]:
                oof[i] = selections[best_c][i]
        ev = eval_system(oof, val_refs, expected_sig)
        ev["chosen_per_fold"] = chosen
        return oof, chosen, ev

    oof_3m, chosen_3m, ev_3m = run_nested([k for k in configs if k.startswith("3m_")])
    oof_all, chosen_all, ev_all = run_nested(list(configs.keys()))
    results["nested_cv_3m"] = ev_3m
    results["nested_cv_all"] = ev_all

    # Reference-assisted diagnostic oracle (strictly labeled diagnostic only)
    sbleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=True)
    ref_list = [[val_refs[r][i] for r in range(5)] for i in range(len(val_ids))]
    oracle_3m, oracle_4m = [], []
    for i in range(len(val_ids)):
        pool3 = val_models["blip_a200"][i] + val_models["git_y1b"][i] + val_models["git_y4c"][i]
        pool4 = pool3 + val_models["git_y4b1b"][i]
        oracle_3m.append(max(pool3, key=lambda c: sbleu.sentence_score(format_caption(c, True, True), ref_list[i]).score))
        oracle_4m.append(max(pool4, key=lambda c: sbleu.sentence_score(format_caption(c, True, True), ref_list[i]).score))

    # Paired bootstrap CIs (formatted)
    blip_fmt = [format_caption(c[0], True, True) for c in val_models["blip_a200"]]
    y1b_fmt = [format_caption(c[0], True, True) for c in val_models["git_y1b"]]
    oof_3m_fmt = [format_caption(c, True, True) for c in oof_3m]
    oof_all_fmt = [format_caption(c, True, True) for c in oof_all]

    bootstraps = {
        "nested_3m_vs_git_y1b_fmt": paired_bootstrap_ci(oof_3m_fmt, y1b_fmt, val_refs),
        "nested_3m_vs_blip_a200_fmt": paired_bootstrap_ci(oof_3m_fmt, blip_fmt, val_refs),
        "nested_all_vs_git_y1b_fmt": paired_bootstrap_ci(oof_all_fmt, y1b_fmt, val_refs),
        "nested_all_vs_blip_a200_fmt": paired_bootstrap_ci(oof_all_fmt, blip_fmt, val_refs),
    }

    # Pick final test config via nested_cv_all majority vote
    final_cfg = Counter(chosen_all).most_common(1)[0][0]
    test_raw, test_src = mbr_multi_model(test_models, configs[final_cfg])
    test_fmt = [format_caption(c, True, True) for c in test_raw]

    # Strict submission audit
    val_truncs = [x for x in detect_suspicious_truncations(val_ids, oof_all, tw, tlast) if x["prefix_candidates"]]
    test_truncs = [x for x in detect_suspicious_truncations(test_ids, test_raw, tw, tlast) if x["prefix_candidates"]]
    test_rep3 = sum(has_repeated_word_trigram(c) for c in test_raw)
    assert len(test_raw) == 500 and all(c.strip() for c in test_raw)

    args.out.mkdir(parents=True)
    write_predictions(args.out / "val_nested_final_raw.csv", val_ids, oof_all)
    write_predictions(args.out / "val_nested_final_formatted.csv", val_ids, oof_all_fmt)
    write_predictions(args.out / "submission_final_raw.csv", test_ids, test_raw)
    write_predictions(args.out / "submission_final_formatted.csv", test_ids, test_fmt)

    report = {
        "bleu_signature": expected_sig,
        "results": results,
        "paired_bootstrap_10000_fmt": bootstraps,
        "diagnostic_oracle_upper_bounds": {
            "note": "Reference-assisted diagnostic only; never used for selection.",
            "oracle_3m_fmt_bleu4": eval_system(oracle_3m, val_refs, expected_sig)["capitalized_and_period"]["bleu_4"],
            "oracle_4m_fmt_bleu4": eval_system(oracle_4m, val_refs, expected_sig)["capitalized_and_period"]["bleu_4"],
        },
        "final_test_submission": {
            "selected_config_by_nested_cv": final_cfg,
            "weights": {k: round(v, 4) for k, v in configs[final_cfg].items()},
            "test_source_counts": dict(Counter(s.rsplit("_r", 1)[0] for s in test_src)),
            "test_rows": len(test_raw),
            "test_repeated_trigrams": test_rep3,
            "val_prefix_truncations": len(val_truncs),
            "test_prefix_truncations": len(test_truncs),
            "test_truncation_examples": test_truncs,
        },
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== Stage C: Multi-Model Lightweight MBR Fusion (500 Val Images) ===")
    for k, v in results.items():
        extra = f" | src={v['source_counts']}" if "source_counts" in v else (f" | folds={v['chosen_per_fold']}" if "chosen_per_fold" in v else "")
        print(f"  {k:20s}: raw={v['raw']['bleu_4']:7.4f} | fmt={v['capitalized_and_period']['bleu_4']:7.4f} (BP={v['capitalized_and_period']['bp']:.4f}){extra}")
    print("\n=== Paired Bootstrap (10,000 draws, formatted BLEU-4) ===")
    for k, v in bootstraps.items():
        print(f"  {k:28s}: delta={v['delta_bleu_4']:+.4f}, 95% CI={v['paired_95_interval']}, P(>0)={v['prob_a_better_than_b']:.3f}")
    print(f"\nFinal test config: {final_cfg} | test_rep3={test_rep3} | val_trunc={len(val_truncs)} | test_trunc={len(test_truncs)}")
    print("Diagnostic oracle (fmt):", report["diagnostic_oracle_upper_bounds"])


if __name__ == "__main__":
    main()
