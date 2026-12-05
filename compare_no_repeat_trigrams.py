"""Compare generation-time trigram blocking with the existing A200 caption selector."""

import csv
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sacrebleu.metrics import BLEU

from analyze_lr_peaks import bootstrap_scores
from blip_baseline import read_inputs
from evaluate_reranking import RUN as ORIGINAL, SOURCES, dedup_source, read_csv, repeats_trigram
from finetune_blip import ZIP

RUN = Path("runs/blip_rerank_a200_no_repeat3")
METHODS = ("current", "blocked", "fallback_only")


def main():
    control = json.loads((ORIGINAL / "pool_metadata.json").read_text(encoding="utf-8"))
    config = json.loads((RUN / "pool_metadata.json").read_text(encoding="utf-8"))
    keys = ("revision", "seed", "step", "checkpoint", "validation_split", "sources", "batch_size",
            "do_sample", "min_new_tokens", "max_new_tokens", "generation_dtype")
    if any(config[key] != control[key] for key in keys) or config["no_repeat_ngram_size"] != 3:
        raise ValueError("Generation settings differ beyond the requested trigram constraint.")
    with ZipFile(ZIP) as archive:
        ids, refs, _ = read_inputs(archive)
    old_pool = read_csv(ORIGINAL / "candidates.csv")
    new_pool = read_csv(RUN / "candidates.csv")
    history = read_csv(ORIGINAL / "selections.csv")
    for rows in (old_pool, new_pool, history):
        if [r["image_id"] for r in rows] != ids:
            raise ValueError("Validation image IDs or order changed.")

    # Determine every choice before scoring. Fallback uses only the text of the old selection.
    paired = []
    for old, new, previous in zip(old_pool, new_pool, history, strict=True):
        if any(not row[source].strip() for row in (old, new) for source in SOURCES):
            raise ValueError(f"Missing candidate for {old['image_id']}.")
        before, after = dedup_source(old), dedup_source(new)
        current, blocked = old[before], new[after]
        if (before, current) != (previous["dedup_source"], previous["dedup"]):
            raise ValueError(f"Original selection changed for {old['image_id']}.")
        needs_fallback = repeats_trigram(current)
        paired.append({
            "image_id": old["image_id"], "current": current, "blocked": blocked,
            "fallback_only": blocked if needs_fallback else current,
            "old_source": before, "new_source": after, "old_repeats": needs_fallback,
            "new_repeats": repeats_trigram(blocked),
        })

    bleu = BLEU(tokenize="13a", smooth_method="exp", references=refs)
    statistics = []
    methods = {}
    for method in METHODS:
        captions = [r[method] for r in paired]
        score = bleu.corpus_score(captions, None)
        methods[method] = {
            "bleu_4": score.score,
            "word_trigram_repeat_captions": sum(map(repeats_trigram, captions)),
            "changed_from_current": sum(r[method] != r["current"] for r in paired),
        }
        statistics.append(np.asarray(bleu._extract_corpus_statistics(captions, None)))

    original = json.loads((ORIGINAL / "metrics.json").read_text(encoding="utf-8"))["raw"]
    expected = original["scores"]["dedup"]
    if (str(bleu.get_signature()) != original["signature"]
            or not isclose(methods["current"]["bleu_4"], expected["bleu_4"], abs_tol=1e-10, rel_tol=0)
            or methods["current"]["word_trigram_repeat_captions"] != expected["repeated_trigrams"]):
        raise ValueError("Original raw BLEU configuration, score or repetition count did not reproduce.")

    n, draws = len(ids), 10_000
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    bootstrap = bootstrap_scores(statistics, weights)
    for j in range(1, len(METHODS)):
        result = methods[METHODS[j]]
        result["delta_vs_current"] = result["bleu_4"] - methods["current"]["bleu_4"]
        deltas = bootstrap[:, j] - bootstrap[:, 0]
        result["paired_95_interval"] = np.quantile(deltas, [0.025, 0.975]).tolist()

    metrics = {
        "validation_images": n, "bleu_signature": str(bleu.get_signature()),
        "repeat_definition": "A whitespace-delimited word trigram occurs twice within one caption.",
        "methods": methods,
        "changed_among_originally_clean": sum(not r["old_repeats"] and r["current"] != r["blocked"] for r in paired),
        "cleaned_among_originally_repeated": sum(r["old_repeats"] and not r["new_repeats"] for r in paired),
        "new_word_trigram_repeats_by_source": {
            s: sum(repeats_trigram(r[s]) for r in new_pool) for s in SOURCES
        },
        "paired_bootstrap_draws": draws, "bootstrap_seed": 42,
    }
    with (RUN / "validation_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    (RUN / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
