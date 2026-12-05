"""Fixed-caption baseline for the image-caption dataset."""

import argparse
import csv
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from sacrebleu.metrics import BLEU

ARCHIVE = Path("data/image_captioning.zip")
ROOT = "flickr8k_dataset"
SEED = 42


def read_table(archive, name, columns):
    with archive.open(f"{ROOT}/{name}") as source:
        with io.TextIOWrapper(source, encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader)
            rows = list(reader)
    if header != columns or any(len(row) != len(columns) for row in rows):
        raise ValueError(f"{name}: expected columns {columns}")
    return rows


def jpg_names(archive, folder):
    directory = PurePosixPath(ROOT, folder)
    return {
        path.name
        for name in archive.namelist()
        if (path := PurePosixPath(name)).parent == directory and path.suffix == ".jpg"
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/fixed_caption"))
    args = parser.parse_args()

    captions = defaultdict(list)
    with ZipFile(args.archive) as archive:
        for image, caption in read_table(archive, "data/captions.txt", ["image", "caption"]):
            caption = caption.strip()
            if caption.endswith(" ."):
                caption = caption[:-2] + "."
            captions[image].append(caption)
        columns = ["image_id", "caption"]
        test_ids = [image for image, _ in read_table(archive, "sample_submission.csv", columns)]
        train_images = jpg_names(archive, "data/images")
        test_images = jpg_names(archive, "test/images")

    if len(captions) != 2500 or captions.keys() != train_images:
        raise ValueError("The 2,500 annotated IDs must match the training JPGs.")
    if any(len(refs) != 5 or not all(refs) for refs in captions.values()):
        raise ValueError("Expected five non-empty captions per training image.")
    if len(test_ids) != 500 or len(set(test_ids)) != 500 or set(test_ids) != test_images:
        raise ValueError("The 500 unique sample IDs must match the test JPGs.")
    if train_images & test_images:
        raise ValueError("Training and test image IDs overlap.")

    # Split images with all five captions attached to their original image.
    image_ids = sorted(captions)
    random.Random(SEED).shuffle(image_ids)
    train_ids, val_ids = image_ids[500:], image_ids[:500]

    # Select the most frequent whole sentence in training; break ties alphabetically.
    counts = Counter(caption for image in train_ids for caption in captions[image])
    fixed_caption = min(counts, key=lambda caption: (-counts[caption], caption))

    # SacreBLEU expects five reference streams, each ordered like the predictions.
    reference_streams = list(zip(*(captions[image] for image in val_ids)))
    bleu = BLEU(tokenize="13a", smooth_method="exp")
    score = bleu.corpus_score([fixed_caption] * len(val_ids), reference_streams)
    metrics = {
        "seed": SEED,
        "train_images": len(train_ids),
        "validation_images": len(val_ids),
        "fixed_caption": fixed_caption,
        "training_occurrences": counts[fixed_caption],
        "local_bleu_4": score.score,
        "bleu_signature": str(bleu.get_signature()),
        "submission_rows": len(test_ids),
    }

    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "split.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "split"])
        writer.writerows((image, "train") for image in train_ids)
        writer.writerows((image, "validation") for image in val_ids)
    with (args.out / "submission.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows((image, fixed_caption) for image in test_ids)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"Submission: {(args.out / 'submission.csv').resolve()}")


if __name__ == "__main__":
    main()

