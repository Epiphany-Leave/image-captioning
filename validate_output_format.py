"""Compare capitalization and punctuation on saved validation captions."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile

from sacrebleu.metrics import BLEU

from blip_baseline import BASELINE, read_inputs
from evaluate_reranking import RUN as RERANK, read_csv
from finetune_blip import ZIP

COMPLETION = Path("runs/blip_clip_completion")
OUT = Path("runs/output_format_comparison")
FORMATS = (
    ("raw", False, False),
    ("capitalized", True, False),
    ("period", False, True),
    ("capitalized_and_period", True, True),
)


def format_caption(text, capitalize, period):
    if not text.strip():
        return text
    if capitalize:
        text = text[0].upper() + text[1:]
    if period and not text.endswith((".", "!", "?")):
        text += "."
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new --out directory.")

    assert [format_caption("a DOG", cap, dot) for _, cap, dot in FORMATS] == [
        "a DOG", "A DOG", "a DOG.", "A DOG.",
    ]
    assert all(format_caption(text, True, True) == text for text in ("", "  ", "A dog.", "A dog!", "A dog?"))

    with ZipFile(ZIP) as archive:
        ids, references, _ = read_inputs(archive)
    rerank_metrics = json.loads((RERANK / "metrics.json").read_text(encoding="utf-8"))
    clip_metrics = json.loads((COMPLETION / "metrics.json").read_text(encoding="utf-8"))
    sources = {
        "a200_default": (RERANK / "selections.csv", "default"),
        "dedup_and_collapse": (COMPLETION / "validation_comparison.csv", "before"),
        "clip_completion": (COMPLETION / "validation_comparison.csv", "after"),
    }
    expected = {
        ("a200_default", "raw"): rerank_metrics["raw"]["scores"]["default"]["bleu_4"],
        ("a200_default", "capitalized_and_period"): (
            rerank_metrics["capitalized_and_punctuated"]["scores"]["default"]["bleu_4"]
        ),
        ("dedup_and_collapse", "raw"): clip_metrics["before_bleu_4"],
        ("clip_completion", "raw"): clip_metrics["after_bleu_4"],
    }
    bleu = BLEU(tokenize="13a", smooth_method="exp", references=references)
    signature = str(bleu.get_signature())
    if not (signature == rerank_metrics["raw"]["signature"]
            == rerank_metrics["capitalized_and_punctuated"]["signature"]
            == clip_metrics["bleu_signature"]):
        raise ValueError("BLEU signature differs from a saved experiment.")

    scores = []
    for system, (path, column) in sources.items():
        rows = read_csv(path)
        if [row.get("image_id") for row in rows] != ids:
            raise ValueError(f"{path} does not match the saved validation image order.")
        raw = [row.get(column) for row in rows]
        if any(not text or not text.strip() for text in raw):
            raise ValueError(f"{path} has missing or empty captions in {column}.")
        for name, capitalize, period in FORMATS:
            captions = [format_caption(text, capitalize, period) for text in raw]
            result = bleu.corpus_score(captions, None)
            target = expected.get((system, name))
            if target is not None and not isclose(result.score, target, rel_tol=0, abs_tol=1e-10):
                raise ValueError(f"{system}/{name}: expected BLEU {target}, got {result.score}.")
            scores.append({
                "system": system,
                "format": name,
                "bleu_4": result.score,
                "brevity_penalty": result.bp,
                "tokens": result.sys_len,
                "mean_tokens": result.sys_len / len(ids),
                "effective_reference_tokens": result.ref_len,
                "changed_captions": sum(text != original for text, original in zip(captions, raw, strict=True)),
            })

    report = {
        "validation_split": str(BASELINE / "split.csv"),
        "validation_images": len(ids),
        "bleu_signature": signature,
        "sources": {system: {"path": str(path), "column": column} for system, (path, column) in sources.items()},
        "scores": scores,
    }
    args.out.mkdir(parents=True)
    with (args.out / "metrics.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    with (args.out / "metrics.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    print(f"Scored {len(scores)} combinations on {len(ids)} validation images. Results in {args.out}.")


if __name__ == "__main__":
    main()
