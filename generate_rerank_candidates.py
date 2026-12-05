"""Generate the fixed BLIP A200 candidate pool on the saved validation split."""

import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import torch
import transformers

from blip_baseline import BASELINE, MAX_NEW_TOKENS, MODEL, generate_captions
from finetune_blip import ZIP
from validate_blip_beams import BATCH_SIZE, load_finetuned_model

CHECKPOINT_RUN = Path("runs/blip_steps_a")
CHECKPOINT = CHECKPOINT_RUN / "step_200" / "decoder_last2.pt"
OUT = Path("runs/blip_rerank_a200")
SOURCES = {
    "default": {"num_beams": 3, "length_penalty": 0.0},
    "greedy": {"num_beams": 1, "length_penalty": 1.0},
    "beam3_lp1": {"num_beams": 3, "length_penalty": 1.0},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-repeat-ngram-size", type=int, choices=(3,))
    no_repeat_ngram_size = parser.parse_args().no_repeat_ngram_size

    out = OUT.with_name(f"{OUT.name}_no_repeat3") if no_repeat_ngram_size else OUT
    candidates_path = out / "candidates.csv"
    metadata_path = out / "pool_metadata.json"
    if candidates_path.exists() or metadata_path.exists():
        raise FileExistsError(f"Candidate pool output already exists in {out}.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use the WSL gigaworld-policy environment.")

    split_path = BASELINE / "split.csv"
    history_path = CHECKPOINT_RUN / "validation_comparison.csv"
    history_column = "caption_step_200"
    with split_path.open(encoding="utf-8", newline="") as stream:
        val_ids = [row["image_id"] for row in csv.DictReader(stream) if row["split"] == "validation"]
    with history_path.open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    if len(val_ids) != 500 or len(set(val_ids)) != 500 or val_ids != [row["image_id"] for row in history]:
        raise ValueError("Expected 500 unique validation image IDs in the historical A200 order.")

    model, processor, previous = load_finetuned_model(checkpoint_run=CHECKPOINT_RUN, checkpoint=CHECKPOINT)
    expected_settings = {
        "model": MODEL,
        "seed": 42,
        "validation_images": len(val_ids),
        "max_new_tokens": MAX_NEW_TOKENS,
        **SOURCES["default"],
    }
    if any(previous[key] != value for key, value in expected_settings.items()):
        raise ValueError("The saved run differs from the seed-42 A200 generation settings.")

    if no_repeat_ngram_size:
        transformers.set_seed(previous["seed"])

    predictions = {}
    default_matches = 0
    with ZipFile(ZIP) as archive:
        for name, settings in SOURCES.items():
            if no_repeat_ngram_size:
                settings = {**settings, "no_repeat_ngram_size": no_repeat_ngram_size}
            print(f"Generating {name}: {settings}", flush=True)
            captions = generate_captions(
                archive, "data/images", val_ids, model, processor, BATCH_SIZE, **settings
            )
            if name == "default":
                default_matches = sum(
                    caption == row[history_column] for caption, row in zip(captions, history, strict=True)
                )
                if no_repeat_ngram_size is None and default_matches != len(val_ids):
                    raise ValueError(f"A200 default captions matched {default_matches}/{len(val_ids)}.")
                print(f"A200 default captions matched {default_matches}/{len(val_ids)}.", flush=True)
            predictions[name] = captions

    fields = ["image_id", *SOURCES]
    rows = list(zip(val_ids, *predictions.values(), strict=True))
    distinct = Counter(len(set(row[1:])) for row in rows)
    metadata = {
        "model": MODEL,
        "revision": previous["revision"],
        "seed": previous["seed"],
        "step": 200,
        "checkpoint": str(CHECKPOINT),
        "training_metrics": str(CHECKPOINT_RUN / "metrics.json"),
        "archive": str(ZIP),
        "image_directory": "data/images",
        "validation_split": str(split_path),
        "validation_images": len(val_ids),
        "historical_captions": str(history_path),
        "historical_caption_field": history_column,
        "historical_id_order_matches": True,
        "default_exact_matches": default_matches,
        "generation_dtype": str(model.dtype),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "batch_size": BATCH_SIZE,
        "do_sample": False,
        "min_new_tokens": 1,
        "max_new_tokens": MAX_NEW_TOKENS,
        "sources": SOURCES,
        "csv_fields": fields,
        "distinct_captions_per_image": {count: distinct[count] for count in range(1, len(SOURCES) + 1)},
        "pairwise_differences": {
            f"{left}_vs_{right}": sum(a != b for a, b in zip(predictions[left], predictions[right], strict=True))
            for left, right in combinations(SOURCES, 2)
        },
    }
    if no_repeat_ngram_size:
        metadata["no_repeat_ngram_size"] = no_repeat_ngram_size
        metadata["verified_no_repeated_token_ngrams"] = True
    out.mkdir(parents=True, exist_ok=True)
    with candidates_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)
    with metadata_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
