"""Regenerate only the test captions that still repeat a word trigram after reranking."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from transformers import set_seed

from blip_baseline import COLUMNS, generate_captions, write_predictions
from evaluate_reranking import dedup_source, read_csv, repeats_trigram
from finetune_blip import ZIP
from fixed_caption import read_table
from generate_rerank_candidates import CHECKPOINT, CHECKPOINT_RUN, SOURCES
from submit_rerank_a200 import TEST_OUT
from validate_blip_beams import BATCH_SIZE, load_finetuned_model

OUT = Path("runs/blip_rerank_a200_no_repeat3/test_fallback")


def main():
    if OUT.exists():
        raise FileExistsError(f"Existing submission preserved: {OUT}")
    previous = read_csv(TEST_OUT / "submission.csv")
    with ZipFile(ZIP) as archive:
        ids = [row[0] for row in read_table(archive, "sample_submission.csv", COLUMNS)]
        if len(set(ids)) != 500 or len(ids) != 500 or [row["image_id"] for row in previous] != ids:
            raise ValueError("Previous submission must match all official sample IDs in order.")
        targets = [r["image_id"] for r in previous if repeats_trigram(r["caption"])]
        if len(targets) != 3:
            raise ValueError(f"Expected three remaining test captions, found {len(targets)}.")

        set_seed(42)
        model, processor, settings = load_finetuned_model(checkpoint_run=CHECKPOINT_RUN, checkpoint=CHECKPOINT)
        if settings["seed"] != 42:
            raise ValueError("Expected the seed-42 A200 checkpoint.")
        pools = {image_id: {} for image_id in targets}
        for name, decoding in SOURCES.items():
            print(f"{name}: {decoding}, no_repeat_ngram_size=3", flush=True)
            captions = generate_captions(
                archive, "test/images", targets, model, processor, BATCH_SIZE,
                **decoding, no_repeat_ngram_size=3,
            )
            for image_id, caption in zip(targets, captions, strict=True):
                pools[image_id][name] = caption

    selected = []
    changes = []
    for row in previous:
        image_id, caption = row["image_id"], row["caption"]
        if image_id in pools:
            candidates = pools[image_id]
            source = dedup_source(candidates)
            changes.append([image_id, caption, candidates[source], source])
            caption = candidates[source]
        selected.append(caption)

    with TemporaryDirectory(dir=OUT.parent) as temp:
        stage = Path(temp) / OUT.name
        stage.mkdir()
        with (stage / "candidates.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image_id", *SOURCES])
            writer.writeheader()
            writer.writerows({"image_id": image_id, **pool} for image_id, pool in pools.items())
        with (stage / "changed_captions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "before", "after", "selected_source"])
            writer.writerows(changes)
        submission = stage / "submission.csv"
        write_predictions(submission, ids, selected)
        with submission.open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f, strict=True)
            if next(reader) != COLUMNS or list(reader) != [[i, c] for i, c in zip(ids, selected, strict=True)]:
                raise ValueError("Submission does not match official columns, ID order or selected text.")
        if any(not caption.strip() for caption in selected):
            raise ValueError("Empty caption in submission.")
        stage.rename(OUT)
    print(f"Test captions with a repeated word trigram: {len(targets)} before, "
          f"{sum(map(repeats_trigram, selected))} after.")
    for image_id, before, after, source in changes:
        print(f"{image_id} ({source})\n  Before: {before}\n  After:  {after}")
    print((OUT / "submission.csv").resolve())


if __name__ == "__main__":
    main()
