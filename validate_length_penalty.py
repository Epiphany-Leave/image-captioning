"""Measure the effect of beam-search length normalization on the saved validation split."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile

from sacrebleu.metrics import BLEU

from blip_baseline import MAX_NEW_TOKENS, MODEL, generate_captions, read_inputs
from finetune_blip import ZIP
from validate_blip_beams import BATCH_SIZE, CHECKPOINT, load_finetuned_model

BEAM_RUN = Path("runs/blip_beam_compare")
PENALTIES = (1.0, 0.0, 0.5, 1.5, 2.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/blip_length_penalty"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new --out directory.")

    prior = json.loads((BEAM_RUN / "metrics.json").read_text(encoding="utf-8"))
    target_score = prior["scores_by_num_beams"]["3"]["bleu_4"]
    model, processor, training = load_finetuned_model()
    bleu = BLEU(tokenize="13a", smooth_method="exp")
    predictions = {}
    results = []
    with ZipFile(ZIP) as archive:
        val_ids, references, _ = read_inputs(archive)
        for penalty in PENALTIES:
            print(f"Validation: length_penalty={penalty}", flush=True)
            captions = generate_captions(
                archive, "data/images", val_ids, model, processor, BATCH_SIZE,
                num_beams=3, length_penalty=penalty,
            )
            score = bleu.corpus_score(captions, references)
            signature = str(bleu.get_signature())
            if signature != prior["bleu_signature"]:
                raise ValueError(f"BLEU configuration changed: {signature}")
            if penalty == 1.0 and not isclose(score.score, target_score, abs_tol=1e-5):
                raise ValueError(f"Expected baseline {target_score:.4f}, got {score.score:.4f}")

            predictions[penalty] = captions
            row = {
                "length_penalty": penalty,
                "bleu_4": score.score,
                "delta_bleu_4": score.score - target_score,
                "mean_caption_tokens": score.sys_len / len(val_ids),
                "brevity_penalty": score.bp,
                "ngram_precisions": score.precisions,
                "changed_captions": sum(
                    text != base for text, base in zip(captions, predictions[1.0], strict=True)
                ),
            }
            results.append(row)
            print(f"BLEU-4={score.score:.4f}, mean tokens={row['mean_caption_tokens']:.2f}, BP={score.bp:.4f}", flush=True)

    metrics = {
        "model": MODEL,
        "revision": training["revision"],
        "checkpoint": str(CHECKPOINT),
        "num_beams": 3,
        "batch_size": BATCH_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "validation_images": len(val_ids),
        "bleu_signature": signature,
        "results": results,
    }
    args.out.mkdir(parents=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (args.out / "validation_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", *(f"caption_lp_{p}" for p in PENALTIES)])
        writer.writerows(zip(val_ids, *predictions.values(), strict=True))
    print(f"Results: {args.out.resolve()}")


if __name__ == "__main__":
    main()
