"""Re-score and compare the fixed A200 and B500 checkpoints across training seeds."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sacrebleu.metrics import BLEU

from analyze_lr_peaks import A, ARCHIVE, B, BOOTSTRAP_SEED, DRAWS, STEPS, bootstrap_scores, read_run
from blip_baseline import read_inputs

REPEAT = Path("runs/blip_seed43")
CHECKPOINTS = {"a": (200, 1e-5), "b": (500, 5e-6)}
TOLERANCE = 1.0


def evaluate_endpoint(directory, label, seed, ids, bleu):
    endpoint, learning_rate = CHECKPOINTS[label]
    steps = STEPS if seed == 42 else (endpoint,)
    metrics, rows, stats, _ = read_run(directory, ids, bleu, steps)
    expected_epochs = 2 if seed == 42 else endpoint / 250
    expected_fixed_step = None if seed == 42 else endpoint
    if (
        metrics["seed"] != seed or metrics["learning_rate"] != learning_rate
        or metrics["epochs"] != expected_epochs or metrics["best_step"] != endpoint
        or metrics.get("fixed_step") != expected_fixed_step
        or metrics["validation_images"] != len(ids)
        or not (directory / f"step_{endpoint}" / "decoder_last2.pt").is_file()
    ):
        raise ValueError(f"{directory} differs from the expected seed, run configuration or checkpoint.")

    varying = {"seed", "learning_rate", "epochs", "fixed_step", "best_step", "best_bleu_4"}
    settings = {key: value for key, value in metrics.items() if key not in varying}
    index = steps.index(endpoint)
    snapshot = {
        "run": str(directory),
        "learning_rate": learning_rate,
        **rows[index],
    }
    return settings, snapshot, stats[index]


def compare_seed(seed, runs, ids, bleu, weights):
    settings_a, a, stats_a = evaluate_endpoint(runs[0], "a", seed, ids, bleu)
    settings_b, b, stats_b = evaluate_endpoint(runs[1], "b", seed, ids, bleu)
    if settings_a != settings_b:
        raise ValueError(f"Seed {seed} uses different shared configuration for A and B.")

    scores = bootstrap_scores([stats_a, stats_b], weights)
    lower, upper = np.quantile(scores[:, 0] - scores[:, 1], [0.025, 0.975]).tolist()
    gap = a["bleu_4"] - b["bleu_4"]
    return settings_a, {
        "training_seed": seed,
        "a": a,
        "b": b,
        "delta_a_minus_b": gap,
        "fixed_checkpoint_percentile_95_interval": [lower, upper],
        "point_estimate_within_tolerance": abs(gap) <= TOLERANCE,
        "interval_within_tolerance": -TOLERANCE <= lower <= upper <= TOLERANCE,
    }


def main():
    with ZipFile(ARCHIVE) as archive:
        ids, references, _ = read_inputs(archive)
    bleu = BLEU(tokenize="13a", smooth_method="exp", references=references)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=DRAWS).astype(float)
    original_settings, original = compare_seed(42, (A, B), ids, bleu, weights)
    repeat_settings, repeat = compare_seed(43, (REPEAT / "a", REPEAT / "b"), ids, bleu, weights)
    if original_settings != repeat_settings:
        raise ValueError("Shared configuration differs between seeds.")

    gaps = [original["delta_a_minus_b"], repeat["delta_a_minus_b"]]
    result = {
        "shared_run_settings": original_settings,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": DRAWS,
        "descriptive_tolerance_bleu_points": TOLERANCE,
        "comparisons": [original, repeat],
        "descriptive_mean_delta_a_minus_b": sum(gaps) / len(gaps),
        "descriptive_delta_change_seed_43_minus_seed_42": gaps[1] - gaps[0],
        "interpretation": [
            "Each bootstrap draw resamples the 500 validation images with replacement. "
            "Both checkpoints use the same draw and five references per image.",
            "The intervals describe image-sampling uncertainty conditional on the saved "
            "checkpoints. The seed 42 endpoints were selected on this same split.",
            "Seed 43 evaluates the previously selected endpoints on the same split.",
            "The tolerance describes proximity on this BLEU scale. Two seeds provide "
            "a limited check of training-seed sensitivity.",
        ],
    }
    output = REPEAT / "comparison.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

