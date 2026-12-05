"""Compare three selectors on one cached caption pool. References enter only in evaluation."""

import csv
import json
from math import isclose, isfinite
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sacrebleu.metrics import BLEU

from analyze_lr_peaks import bootstrap_scores
from blip_baseline import read_inputs
from finetune_blip import ZIP

RUN = Path("runs/blip_rerank_a200")
SOURCES = ("default", "greedy", "beam3_lp1")
METHODS = ("default", "dedup", "visual")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def repeats_trigram(text):
    words = text.split()
    phrases = list(zip(words, words[1:], words[2:]))
    return len(set(phrases)) < len(phrases)


def dedup_source(texts):
    return next((name for name in SOURCES if not repeats_trigram(texts[name])), "default")


def sentence_style(text):
    return text[0].upper() + text[1:] + ("" if text.endswith((".", "!", "?")) else ".")


def select_captions(candidates, visual_scores):
    selections = []
    for row, visual in zip(candidates, visual_scores, strict=True):
        if row["image_id"] != visual["image_id"]:
            raise ValueError("Image scores are not in candidate image order.")
        texts = {name: row[name] for name in SOURCES}
        if not all(text.strip() for text in texts.values()):
            raise ValueError(f"Empty candidate for {row['image_id']}")
        dedup = dedup_source(texts)
        scores = {name: float(visual[f"score_{name}"]) for name in SOURCES}
        if not all(map(isfinite, scores.values())):
            raise ValueError("Nonfinite image score.")
        chosen = max(SOURCES, key=scores.get)
        if chosen != visual["selected_source"]:
            raise ValueError("Visual selection does not reproduce from the saved scores.")
        selections.append({
            "image_id": row["image_id"], "default": texts["default"], "dedup": texts[dedup],
            "visual": texts[chosen], "dedup_source": dedup, "visual_source": chosen,
        })
    return selections


def evaluate(selections, references, weights, formatted):
    bleu = BLEU(tokenize="13a", smooth_method="exp", references=references)
    scores = {}
    stats = []
    for method in METHODS:
        captions = [r[method] for r in selections]
        if formatted:
            captions = [sentence_style(text) for text in captions]
        result = bleu.corpus_score(captions, None)
        scores[method] = {
            "bleu_4": result.score, "brevity_penalty": result.bp,
            "ngram_precisions": result.precisions, "mean_tokens": result.sys_len / len(captions),
            "changed_vs_default": sum(r[method] != r["default"] for r in selections),
            "repeated_trigrams": sum(repeats_trigram(r[method]) for r in selections),
        }
        stats.append(np.asarray(bleu._extract_corpus_statistics(captions, None)))

    bootstrap = bootstrap_scores(stats, weights)
    comparisons = {}
    for first, second in (("dedup", "default"), ("visual", "default"), ("visual", "dedup")):
        diffs = bootstrap[:, METHODS.index(first)] - bootstrap[:, METHODS.index(second)]
        comparisons[f"{first}_minus_{second}"] = {
            "delta_bleu_4": scores[first]["bleu_4"] - scores[second]["bleu_4"],
            "paired_95_interval": np.quantile(diffs, [0.025, 0.975]).tolist(),
        }
    return {"scores": scores, "comparisons": comparisons, "signature": str(bleu.get_signature())}


def main():
    candidates = read_csv(RUN / "candidates.csv")
    visual_scores = read_csv(RUN / "image_scores.csv")
    selections = select_captions(candidates, visual_scores)
    with ZipFile(ZIP) as archive:
        ids, references, _ = read_inputs(archive)
    if [r["image_id"] for r in selections] != ids:
        raise ValueError("Selections differ from the original validation split.")

    draws = 10000
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=draws).astype(float)
    raw = evaluate(selections, references, weights, formatted=False)
    formatted = evaluate(selections, references, weights, formatted=True)
    baseline = json.loads(Path("runs/blip_steps_a/metrics.json").read_text(encoding="utf-8"))
    if not isclose(raw["scores"]["default"]["bleu_4"], baseline["best_bleu_4"]) or raw["signature"] != baseline["bleu_signature"]:
        raise ValueError("Default raw captions must reproduce the original step-200 score and signature.")

    # Reference-assisted diagnostic: measures what alternative sentences already exist in the pool.
    sentence_bleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=True)
    diagnostic = []
    for i, row in enumerate(candidates):
        refs = [stream[i] for stream in references]
        options = list(dict.fromkeys(row[k] for k in SOURCES))
        diagnostic.append(max(options, key=lambda t: sentence_bleu.sentence_score(t, refs).score))
    corpus = BLEU(tokenize="13a", smooth_method="exp")
    wrong_image = [row[scores["wrong_image_source"]]
                   for row, scores in zip(candidates, visual_scores, strict=True)]
    results = {
        "unrelated_image_control": {
            "raw_bleu_4": corpus.corpus_score(wrong_image, references).score,
            "changed_text_vs_true_image": sum(t != row["visual"] for t, row in zip(wrong_image, selections, strict=True)),
        },
        "validation_images": len(ids), "bootstrap_draws": draws, "bootstrap_seed": 42,
        "unique_candidates_per_image": {
            str(n): sum(len({row[k] for k in SOURCES}) == n for row in candidates) for n in (1, 2, 3)
        },
        "raw": raw, "capitalized_and_punctuated": formatted,
        "reference_assisted_diagnostic_raw_bleu_4": corpus.corpus_score(diagnostic, references).score,
    }
    with (RUN / "selections.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selections[0]))
        writer.writeheader()
        writer.writerows(selections)
    (RUN / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
