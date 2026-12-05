"""Compare greedy and three-beam decoding on the saved BLIP last-two checkpoint."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile

import torch
from sacrebleu.metrics import BLEU
from transformers import BlipForConditionalGeneration, BlipProcessor

from blip_baseline import MAX_NEW_TOKENS, MODEL, generate_captions, read_inputs
from finetune_blip import ZIP

CHECKPOINT_RUN = Path("runs/blip_last2")
CHECKPOINT = CHECKPOINT_RUN / "decoder_last2.pt"
BATCH_SIZE = 2


def load_finetuned_model(*, checkpoint_run=CHECKPOINT_RUN, checkpoint=CHECKPOINT):
    # Rebuild the original model before applying the saved decoder weights.
    previous = json.loads((checkpoint_run / "metrics.json").read_text(encoding="utf-8"))
    revision = previous["revision"]
    processor = BlipProcessor.from_pretrained(MODEL, revision=revision, local_files_only=True)
    model = BlipForConditionalGeneration.from_pretrained(
        MODEL, revision=revision, local_files_only=True, torch_dtype=torch.float32
    )
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    last_two = model.text_decoder.bert.encoder.layer[-2:]
    print(f"Decoder checkpoint: {last_two.load_state_dict(state_dict, strict=True)}", flush=True)
    model.eval().half().to("cuda")
    return model, processor, previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/blip_beam_compare"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new --out directory.")
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use the WSL gigaworld-policy environment.")

    model, processor, previous = load_finetuned_model()

    bleu = BLEU(tokenize="13a", smooth_method="exp")
    scores = {}
    predictions = {}
    with ZipFile(ZIP) as archive:
        val_ids, references, _ = read_inputs(archive)
        for num_beams in (1, 3):
            print(f"Validation with num_beams={num_beams}", flush=True)
            torch.cuda.reset_peak_memory_stats()
            captions = generate_captions(
                archive, "data/images", val_ids, model, processor, BATCH_SIZE, num_beams=num_beams
            )
            score = bleu.corpus_score(captions, references)
            signature = str(bleu.get_signature())
            if signature != previous["bleu_signature"]:
                raise ValueError(f"BLEU signature changed: {signature}")
            if num_beams == 1 and not isclose(score.score, previous["local_bleu_4"], rel_tol=0, abs_tol=1e-4):
                raise ValueError(
                    f"Greedy BLEU-4 was {score.score:.4f}, expected {previous['local_bleu_4']:.4f}."
                )

            predictions[num_beams] = captions
            scores[num_beams] = {
                "bleu_4": score.score,
                "mean_caption_tokens": score.sys_len / len(val_ids),
                "ngram_precisions": score.precisions,
                "brevity_penalty": score.bp,
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            }
            print(f"BLEU-4 (num_beams={num_beams}): {score.score:.4f}", flush=True)

    paired = list(zip(val_ids, predictions[1], predictions[3], strict=True))
    metrics = {
        "model": MODEL,
        "revision": previous["revision"],
        "checkpoint": str(CHECKPOINT),
        "validation_images": len(val_ids),
        "bleu_signature": signature,
        "batch_size": BATCH_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "scores_by_num_beams": scores,
        "beam_3_minus_beam_1_bleu_4": scores[3]["bleu_4"] - scores[1]["bleu_4"],
        "changed_captions": sum(greedy != beam for _, greedy, beam in paired),
    }
    args.out.mkdir(parents=True)
    with (args.out / "validation_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "caption_beam_1", "caption_beam_3"])
        writer.writerows(paired)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Results: {args.out.resolve()}")


if __name__ == "__main__":
    main()
