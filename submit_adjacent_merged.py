"""Collapse adjacent repeated words in the A200 fallback test submission."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from blip_baseline import COLUMNS, write_predictions
from finetune_blip import ZIP
from fixed_caption import jpg_names, read_table
from validate_adjacent_words import collapse_adjacent_words

RUN = Path("runs/blip_rerank_a200_no_repeat3")
SOURCE = RUN / "test_fallback" / "submission.csv"
OUT = RUN / "test_adjacent_merged"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new --out directory.")

    with ZipFile(ZIP) as archive:
        ids = [row[0] for row in read_table(archive, "sample_submission.csv", COLUMNS)]
        if len(ids) != 500 or len(set(ids)) != 500 or set(ids) != jpg_names(archive, "test/images"):
            raise ValueError("The official sample must list all 500 test images exactly once.")

    with SOURCE.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != COLUMNS:
            raise ValueError(f"{SOURCE}: expected columns {COLUMNS}.")
        rows = list(reader)
    if any(len(row) != 2 or not row[1].strip() for row in rows):
        raise ValueError(f"{SOURCE}: expected one non-empty caption per row.")
    if [image_id for image_id, _ in rows] != ids:
        raise ValueError(f"{SOURCE}: expected all test IDs in official sample order.")

    captions = [collapse_adjacent_words(caption) for _, caption in rows]
    for words in map(str.split, captions):
        if any(left == right for left, right in zip(words, words[1:])):
            raise ValueError("Adjacent repeated words remain in the merged captions.")
    changes = [
        (image_id, before, after)
        for (image_id, before), after in zip(rows, captions, strict=True)
        if before != after
    ]
    metrics = {
        "source_submission": str(SOURCE),
        "submission_rows": len(ids),
        "changed_captions": len(changes),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / args.out.name
        stage.mkdir()
        write_predictions(stage / "submission.csv", ids, captions)
        with (stage / "changed_captions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_id", "before", "after"])
            writer.writerows(changes)
        (stage / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.out)

    print(f"Merged adjacent repeated words in {len(changes)}/{len(ids)} captions.")
    print(f"Submission: {(args.out / 'submission.csv').resolve()}")


if __name__ == "__main__":
    main()
