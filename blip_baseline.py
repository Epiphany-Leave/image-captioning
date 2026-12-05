"""Run BLIP-base on the saved Team 3 validation split and official test images."""

import argparse
import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image
from sacrebleu.metrics import BLEU
from transformers import BlipForConditionalGeneration, BlipProcessor

from fixed_caption import ROOT, jpg_names, read_table

MODEL = "Salesforce/blip-image-captioning-base"
BASELINE = Path("runs/fixed_caption")
COLUMNS = ["image_id", "caption"]
MAX_NEW_TOKENS = 32


def read_inputs(archive):
    with (BASELINE / "split.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader) != ["image_id", "split"]:
            raise ValueError("Unexpected header in fixed_caption/split.csv.")
        rows = list(reader)

    train_ids = [image for image, split in rows if split == "train"]
    val_ids = [image for image, split in rows if split == "validation"]
    if len(rows) != 2500 or len(train_ids) != 2000 or len(val_ids) != 500:
        raise ValueError("The saved split must contain 2,000 training and 500 validation IDs.")
    split_ids = set(train_ids + val_ids)
    if len(split_ids) != 2500 or split_ids != jpg_names(archive, "data/images"):
        raise ValueError("The split has duplicate or unmatched training image IDs.")

    references = defaultdict(list)
    validation_ids = set(val_ids)
    for image, caption in read_table(archive, "data/captions.txt", ["image", "caption"]):
        if image in validation_ids:
            caption = caption.strip()
            # Match the fixed-caption baseline's punctuation handling.
            references[image].append(caption[:-2] + "." if caption.endswith(" .") else caption)
    if any(len(references[image]) != 5 or not all(references[image]) for image in val_ids):
        raise ValueError("Each validation image must have five non-empty references.")
    reference_streams = list(zip(*(references[image] for image in val_ids)))

    test_ids = [image for image, _ in read_table(archive, "sample_submission.csv", COLUMNS)]
    test_set = set(test_ids)
    if len(test_ids) != 500 or len(test_set) != 500 or test_set != jpg_names(archive, "test/images"):
        raise ValueError("The official 500 sample IDs must match the test images.")
    if split_ids & test_set:
        raise ValueError("The labelled and test image IDs overlap.")
    return val_ids, reference_streams, test_ids


@torch.inference_mode()
def generate_captions(
    archive, directory, ids, model, processor, batch_size,
    *, num_beams=1, length_penalty=1.0, no_repeat_ngram_size=None,
):
    generation_options = {}
    if no_repeat_ngram_size is not None:
        generation_options["no_repeat_ngram_size"] = no_repeat_ngram_size
    captions = []
    for offset in range(0, len(ids), batch_size):
        batch = ids[offset : offset + batch_size]
        images = []
        for image_id in batch:
            with archive.open(f"{ROOT}/{directory}/{image_id}") as stream:
                with Image.open(stream) as image:
                    images.append(image.convert("RGB"))

        pixels = processor(images=images, return_tensors="pt")["pixel_values"]
        pixels = pixels.to(device=model.device, dtype=model.dtype)
        tokens = model.generate(pixel_values=pixels, do_sample=False, num_beams=num_beams,
                                min_new_tokens=1, max_new_tokens=MAX_NEW_TOKENS,
                                length_penalty=length_penalty, **generation_options)
        if no_repeat_ngram_size:
            tokens = tokens.tolist()
            eos_token_id = model.config.text_config.sep_token_id
            for image_id, sequence in zip(batch, tokens, strict=True):
                # Batched beam output may repeat EOS after the caption ends.
                end = sequence.index(eos_token_id) if eos_token_id in sequence else len(sequence)
                ngrams = [
                    tuple(sequence[start : start + no_repeat_ngram_size])
                    for start in range(end - no_repeat_ngram_size + 1)
                ]
                if len(ngrams) != len(set(ngrams)):
                    raise RuntimeError(f"Repeated decoder token n-gram for {image_id}.")
        decoded = [" ".join(text.split()) for text in processor.batch_decode(tokens, skip_special_tokens=True)]
        if len(decoded) != len(batch) or not all(decoded):
            raise RuntimeError(f"Missing or empty output for image batch starting at {batch[0]}.")
        captions.extend(decoded)
        if (offset // batch_size + 1) % 25 == 0 or len(captions) == len(ids):
            print(f"{directory}: {len(captions)}/{len(ids)}", flush=True)
    return captions


def write_predictions(path, ids, captions):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        writer.writerows(zip(ids, captions, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("runs/blip_base"))
    parser.add_argument("--preview", action="store_true", help="Print captions for eight validation images.")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if not args.preview and args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new --out directory.")
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use the WSL gigaworld-policy environment.")

    baseline = json.loads((BASELINE / "metrics.json").read_text(encoding="utf-8"))
    with ZipFile(args.archive) as archive:
        val_ids, references, test_ids = read_inputs(archive)
        bleu = BLEU(tokenize="13a", smooth_method="exp")
        fixed_score = bleu.corpus_score([baseline["fixed_caption"]] * len(val_ids), references).score
        signature = str(bleu.get_signature())
        if signature != baseline["bleu_signature"] or not isclose(fixed_score, baseline["local_bleu_4"]):
            raise ValueError("The saved split and BLEU configuration must reproduce the fixed-caption score.")

        print(f"Loading {MODEL} on {torch.cuda.get_device_name(0)} (FP16)", flush=True)
        torch.cuda.reset_peak_memory_stats()
        processor = BlipProcessor.from_pretrained(MODEL)
        model = BlipForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
        if args.preview:
            ids = val_ids[:8]
            for image, caption in zip(ids, generate_captions(archive, "data/images", ids, model, processor, args.batch_size), strict=True):
                print(f"{image}\t{caption}")
            print(f"Peak PyTorch allocated memory: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MiB")
            return

        validation = generate_captions(archive, "data/images", val_ids, model, processor, args.batch_size)
        score = bleu.corpus_score(validation, references).score
        print(f"Local BLEU-4: {score:.4f} (fixed caption {fixed_score:.4f})", flush=True)
        test = generate_captions(archive, "test/images", test_ids, model, processor, args.batch_size)

    metrics = {
        "model": MODEL,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "validation_images": len(val_ids),
        "fixed_caption_bleu_4": fixed_score,
        "local_bleu_4": score,
        "delta_bleu_4": score - fixed_score,
        "bleu_signature": signature,
        "batch_size": args.batch_size,
        "num_beams": 1,
        "max_new_tokens": MAX_NEW_TOKENS,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "submission_rows": len(test_ids),
    }
    args.out.mkdir(parents=True)
    write_predictions(args.out / "validation_predictions.csv", val_ids, validation)
    write_predictions(args.out / "submission.csv", test_ids, test)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Submission: {(args.out / 'submission.csv').resolve()}")


if __name__ == "__main__":
    main()

