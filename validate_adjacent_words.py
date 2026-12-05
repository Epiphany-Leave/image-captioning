"""Score adjacent-word collapse on the saved A200 fallback validation captions."""

import json
from itertools import groupby
from math import isclose
from zipfile import ZipFile

from sacrebleu.metrics import BLEU

from blip_baseline import read_inputs
from compare_no_repeat_trigrams import RUN
from evaluate_reranking import read_csv
from finetune_blip import ZIP


def collapse_adjacent_words(text):
    return " ".join(word for word, _ in groupby(text.split()))


def main():
    with ZipFile(ZIP) as archive:
        ids, references, _ = read_inputs(archive)
    rows = read_csv(RUN / "validation_comparison.csv")
    if [row["image_id"] for row in rows] != ids:
        raise ValueError("Stored selections do not match the original validation split.")

    before = [row["fallback_only"] for row in rows]
    after = [collapse_adjacent_words(caption) for caption in before]
    changes = [
        {"image_id": image_id, "before": old, "after": new}
        for image_id, old, new in zip(ids, before, after, strict=True) if old != new
    ]
    bleu = BLEU(tokenize="13a", smooth_method="exp", references=references)
    scores = {}
    for name, captions in (("before", before), ("after", after)):
        score = bleu.corpus_score(captions, None)
        scores[name] = {
            "bleu_4": score.score, "tokens": score.sys_len, "effective_reference_tokens": score.ref_len,
            "brevity_penalty": score.bp, "matched_ngrams": score.counts, "total_ngrams": score.totals,
            "captions_with_adjacent_repeats": sum(
                any(a == b for a, b in zip(words, words[1:])) for words in map(str.split, captions)
            ),
        }
    previous = json.loads((RUN / "metrics.json").read_text(encoding="utf-8"))
    expected = previous["methods"]["fallback_only"]["bleu_4"]
    if (not isclose(scores["before"]["bleu_4"], expected, rel_tol=0, abs_tol=1e-10)
            or str(bleu.get_signature()) != previous["bleu_signature"]):
        raise ValueError("The control must reproduce both the fallback-only BLEU and its signature.")
    result = {
        "validation_images": len(rows), "baseline_column": "fallback_only",
        "bleu_signature": str(bleu.get_signature()), "scores": scores,
        "delta_bleu_4": scores["after"]["bleu_4"] - scores["before"]["bleu_4"], "changes": changes,
    }
    report = json.dumps(result, indent=2)
    (RUN / "adjacent_word_validation.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
