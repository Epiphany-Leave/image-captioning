"""Compare the two saved BLIP learning curves with an image-paired bootstrap."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sacrebleu.metrics import BLEU

from blip_baseline import read_inputs
from step_validation import has_repeated_fourgram

STEPS = tuple(range(0, 501, 50))
ARCHIVE = Path("data/buaa-ml-2026-fall-team3-ic.zip")
A = Path("runs/blip_steps_a")
B = Path("runs/blip_steps_b")
BOOTSTRAP_SEED = 42
DRAWS = 10_000


def score_from_stats(stats):
    return BLEU.compute_bleu(
        correct=stats[2:6], total=stats[6:10],
        sys_len=int(stats[0]), ref_len=int(stats[1]), smooth_method="exp",
    ).score


def read_run(directory, ids, bleu, steps=STEPS):
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if metrics["bleu_signature"] != str(bleu.get_signature()):
        raise ValueError(f"{directory} used a different BLEU configuration.")
    with (directory / "curve.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    if [int(row["step"]) for row in rows] != list(steps):
        raise ValueError(f"{directory} must have all {len(steps)} checkpoints in order.")

    columns = [f"caption_step_{step}" for step in steps]
    with (directory / "validation_comparison.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["image_id", *columns]:
            raise ValueError(f"{directory} must have one caption column per checkpoint.")
        predictions = list(reader)
    if [row["image_id"] for row in predictions] != ids:
        raise ValueError(f"{directory} IDs differ from the original ordered validation IDs.")
    if any(None in row or not all(row.values()) for row in predictions):
        raise ValueError(f"{directory} contains missing or extra captions.")

    captions_by_step = []
    stats_by_step = []
    snapshots = []
    for row, column in zip(rows, columns, strict=True):
        captions = [item[column] for item in predictions]
        score = bleu.corpus_score(captions, None)
        repeated = sum(map(has_repeated_fourgram, captions))
        stats = np.asarray(bleu._extract_corpus_statistics(captions, None))
        if (
            not isclose(score.score, float(row["bleu_4"]), abs_tol=1e-10, rel_tol=0)
            or not isclose(score.score, score_from_stats(stats.sum(axis=0)), abs_tol=1e-10, rel_tol=0)
            or score.sys_len / len(ids) != float(row["mean_caption_tokens"])
            or repeated != int(row["repeated_captions"])
        ):
            raise ValueError(f"{directory} caption statistics fail to reproduce step {row['step']}.")
        captions_by_step.append(captions)
        stats_by_step.append(stats)
        snapshots.append({
            "step": int(row["step"]),
            "bleu_4": score.score,
            "train_loss": float(row["train_loss"]) if row["train_loss"] else None,
            "mean_caption_tokens": score.sys_len / len(ids),
            "repeated_captions": repeated,
        })
    best = max(snapshots, key=lambda row: row["bleu_4"])
    if metrics["best_step"] != best["step"] or metrics["best_bleu_4"] != best["bleu_4"]:
        raise ValueError(f"{directory} saved best checkpoint differs from the recomputed curve.")
    return metrics, snapshots, stats_by_step, captions_by_step


def bootstrap_scores(stats_by_step, weights):
    # Each column block holds clipped n-gram counts and lengths for the same checkpoint.
    stats = np.concatenate(stats_by_step, axis=1)
    totals = (weights @ stats).reshape(len(weights), len(stats_by_step), 10)
    scores = np.fromiter(
        (score_from_stats(row) for row in totals.reshape(-1, 10)), dtype=float,
        count=len(weights) * len(stats_by_step),
    )
    return scores.reshape(len(weights), len(stats_by_step))


def intervals(gap, samples, simultaneous_radius):
    return {
        "fixed_checkpoint_percentile_95_interval": np.quantile(samples, [0.025, 0.975]).tolist(),
        "simultaneous_95_interval": [gap - simultaneous_radius, gap + simultaneous_radius],
    }


def comparison(a, b, samples, simultaneous_radius):
    gap = b["bleu_4"] - a["bleu_4"]
    return {
        "a": a,
        "b": b,
        "delta_b_minus_a": gap,
        **intervals(gap, samples, simultaneous_radius),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-run", type=Path, default=B)
    parser.add_argument("--b-last-step", type=int, choices=(500, 750), default=500)
    args = parser.parse_args()
    steps_b = tuple(range(0, args.b_last_step + 1, 50))
    extended = args.b_last_step == 750

    with ZipFile(ARCHIVE) as archive:
        ids, references, _ = read_inputs(archive)
    bleu = BLEU(tokenize="13a", smooth_method="exp", references=references)
    meta_a, rows_a, stats_a, captions_a = read_run(A, ids, bleu)
    meta_b, rows_b, stats_b, captions_b = read_run(args.b_run, ids, bleu, steps_b)
    ignored = {"learning_rate", "best_step", "best_bleu_4", "epochs"}
    if {k: v for k, v in meta_a.items() if k not in ignored} != {
        k: v for k, v in meta_b.items() if k not in ignored
    } or meta_a["learning_rate"] == meta_b["learning_rate"]:
        raise ValueError("Experiment metadata must match apart from learning rate, epochs and peak results.")
    if (meta_a["epochs"], meta_b["epochs"]) != (2, 3 if extended else 2):
        raise ValueError("The number of epochs must match the requested checkpoint schedule.")
    if captions_a[0] != captions_b[0]:
        raise ValueError("Step-0 captions differ between experiments.")
    if extended:
        _, original_rows, _, original_captions = read_run(B, ids, bleu)
        if original_rows != rows_b[:len(STEPS)] or original_captions != captions_b[:len(STEPS)]:
            raise ValueError("The extended B run differs from the original B run through step 500.")

    observed_a = np.array([row["bleu_4"] for row in rows_a])
    observed_b = np.array([row["bleu_4"] for row in rows_b])
    peak_a, peak_b = int(observed_a.argmax()), int(observed_b.argmax())

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=DRAWS).astype(float)
    boot_a = bootstrap_scores(stats_a, weights)
    boot_b = bootstrap_scores(stats_b, weights)

    # The largest absolute centered error across all step pairs also bounds the max-score gap.
    error_a, error_b = boot_a - observed_a, boot_b - observed_b
    max_pair_error = np.maximum(
        error_b.max(axis=1) - error_a.min(axis=1),
        error_a.max(axis=1) - error_b.min(axis=1),
    )
    radius = float(np.quantile(max_pair_error, 0.95))
    winners_a, winners_b = boot_a.argmax(axis=1), boot_b.argmax(axis=1)

    result = {
        "validation_images": len(ids),
        "identical_step_0_captions": len(captions_a[0]),
        "step_0_bleu_4": observed_a[0],
        "bleu_signature": str(bleu.get_signature()),
        "learning_rates": {"a": meta_a["learning_rate"], "b": meta_b["learning_rate"]},
        "training_seed": meta_a["seed"],
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": DRAWS,
        "peak_comparison": comparison(
            rows_a[peak_a], rows_b[peak_b], boot_b[:, peak_b] - boot_a[:, peak_a], radius,
        ),
        "peak_step_difference_b_minus_a": steps_b[peak_b] - STEPS[peak_a],
        "same_step_comparisons": [
            comparison(rows_a[i], rows_b[i], boot_b[:, i] - boot_a[:, i], radius)
            for i in sorted({peak_a, peak_b}) if i < len(STEPS)
        ],
        "bootstrap_peak_timing_fractions": {
            "b_earlier": float(np.mean(winners_b < winners_a)),
            "same_step": float(np.mean(winners_b == winners_a)),
            "b_later": float(np.mean(winners_b > winners_a)),
        },
        "interpretation": [
            "Each draw resamples 500 image IDs with replacement and scores each checkpoint against the same five references per image.",
            "Fixed-checkpoint percentile intervals treat the selected steps as fixed and do not adjust for selecting peaks on this split.",
            "Simultaneous intervals use the 95th percentile of the maximum absolute centered error across every A/B step pair.",
            "Peak-timing fractions describe reselection stability on this split. Exact ties use the earliest saved step.",
            "Intervals cover validation-image sampling variation for these training runs. Training-seed variation and test performance are unmeasured.",
        ],
    }
    if extended:
        endpoints = [steps_b.index(STEPS[-1]), len(steps_b) - 1]
        # Bound the paired errors for any selected B peak against either endpoint.
        endpoint_errors = error_b[:, :, None] - error_b[:, None, endpoints]
        endpoint_radius = float(np.quantile(np.abs(endpoint_errors).max(axis=(1, 2)), 0.95))
        result["b_peak_vs_checkpoints"] = []
        for i in endpoints:
            gap = float(observed_b[peak_b] - observed_b[i])
            result["b_peak_vs_checkpoints"].append({
                "checkpoint": rows_b[i],
                "b_peak": rows_b[peak_b],
                "delta_peak_minus_checkpoint": gap,
                **intervals(gap, boot_b[:, peak_b] - boot_b[:, i], 0.0 if i == peak_b else endpoint_radius),
            })
        result["b_bootstrap_peak_fractions_by_step"] = dict(zip(
            steps_b, (np.bincount(winners_b, minlength=len(steps_b)) / DRAWS).tolist(), strict=True,
        ))
        result["b_original_prefix_match"] = {
            "through_step": STEPS[-1], "checkpoint_rows": len(STEPS),
            "captions": len(ids) * len(STEPS),
        }
        result["interpretation"].append(
            "B's checkpoint comparisons use a separate simultaneous interval across every B step versus 500 and 750. "
            "The difference is exactly zero when both sides are the same checkpoint."
        )
    output = args.b_run / "peak_comparison.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
