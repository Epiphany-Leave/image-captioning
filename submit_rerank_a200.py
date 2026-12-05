"""Generate the seed-42 A200 test pool and submit its deduplicated captions."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from transformers import set_seed

from blip_baseline import COLUMNS, generate_captions, write_predictions
from evaluate_reranking import dedup_source, repeats_trigram
from finetune_blip import ZIP
from fixed_caption import jpg_names, read_table
from generate_rerank_candidates import CHECKPOINT, CHECKPOINT_RUN, OUT, SOURCES
from validate_blip_beams import BATCH_SIZE, load_finetuned_model

TEST_OUT = OUT / "test"


def main():
    if TEST_OUT.exists():
        raise FileExistsError(f"Existing output preserved: {TEST_OUT}")
    set_seed(42)
    model, processor, previous = load_finetuned_model(checkpoint_run=CHECKPOINT_RUN, checkpoint=CHECKPOINT)
    if previous["seed"] != 42:
        raise ValueError("Expected seed-42 weights.")

    with ZipFile(ZIP) as archive:
        test_ids = [row[0] for row in read_table(archive, "sample_submission.csv", COLUMNS)]
        if len(test_ids) != 500 or len(set(test_ids)) != 500 or set(test_ids) != jpg_names(archive, "test/images"):
            raise ValueError("Sample must list every test image exactly once.")
        predictions = {}
        for name, settings in SOURCES.items():
            print(f"Generating {name} on {len(test_ids)} test images: {settings}", flush=True)
            predictions[name] = generate_captions(
                archive, "test/images", test_ids, model, processor, BATCH_SIZE, **settings
            )

    chosen = []
    changes = []
    with TemporaryDirectory(dir=OUT) as temp:
        stage = Path(temp) / "test"
        stage.mkdir()
        with (stage / "candidates.csv").open("w", encoding="utf-8", newline="") as stream:
            pool = csv.DictWriter(stream, fieldnames=["image_id", *SOURCES])
            pool.writeheader()
            for i, image_id in enumerate(test_ids):
                options = {name: captions[i] for name, captions in predictions.items()}
                pool.writerow({"image_id": image_id, **options})
                source = dedup_source(options)
                caption = options[source]
                chosen.append(caption)
                if caption != options["default"]:
                    changes.append((image_id, source, options["default"], caption))
        with (stage / "changed_captions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_id", "selected_source", "default", "selected_caption"])
            writer.writerows(changes)
        submission = stage / "submission.csv"
        write_predictions(submission, test_ids, chosen)
        with submission.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader) != COLUMNS or list(reader) != [[i, c] for i, c in zip(test_ids, chosen, strict=True)]:
                raise ValueError("Saved columns, ordered sample IDs or captions do not match.")
        if any(not caption.strip() for caption in chosen):
            raise ValueError("Empty submission caption.")
        stage.rename(TEST_OUT)

    print(f"Changed {len(changes)}/{len(chosen)} default captions.")
    print(f"Repeated trigrams: {sum(map(repeats_trigram, predictions['default']))} before, "
          f"{sum(map(repeats_trigram, chosen))} after.")
    print(f"Verified submission: {(TEST_OUT / 'submission.csv').resolve()}")


if __name__ == "__main__":
    main()
