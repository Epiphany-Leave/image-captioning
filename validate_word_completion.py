"""Validate rare repeated-word prefix completion with the fixed BLIP A200 model."""

import csv
import json
import re
from collections import Counter
from itertools import groupby
from math import isclose, isfinite
from pathlib import Path
from zipfile import ZipFile

import torch
from sacrebleu.metrics import BLEU
from transformers import set_seed

from blip_baseline import BASELINE, MODEL, read_inputs
from compare_no_repeat_trigrams import RUN
from evaluate_reranking import read_csv
from finetune_blip import ZIP
from fixed_caption import read_table
from generate_rerank_candidates import CHECKPOINT, CHECKPOINT_RUN
from score_rerank_images import embed_images, text_mean_logp
from validate_adjacent_words import collapse_adjacent_words
from validate_blip_beams import load_finetuned_model

OUT = Path("runs/blip_word_completion")
SPLIT = BASELINE / "split.csv"
SOURCE = RUN / "validation_comparison.csv"
WORD = re.compile(r"[a-z]+")
MIN_DOCUMENT_FREQUENCY = 3
MIN_WORD_LENGTH = 3
TEXT_BATCH_SIZE = 8
SEED = 42


def training_word_counts(archive, train_ids):
    counts = Counter()
    captions_per_image = Counter()
    for image_id, caption in read_table(archive, "data/captions.txt", ["image", "caption"]):
        if image_id in train_ids and caption.strip():
            counts.update(set(WORD.findall(caption.lower())))
            captions_per_image[image_id] += 1
    if captions_per_image.keys() != train_ids or set(captions_per_image.values()) != {5}:
        raise ValueError("Expected five non-empty captions for every saved training image.")
    return counts


def completion_details(row, before, counts, vocabulary, archive, model, processor):
    grouped = [(word, sum(1 for _ in run) > 1) for word, run in groupby(row["fallback_only"].split())]
    repeated = {word.lower() for word, repeats in grouped if repeats}
    suspects = {
        word: counts[word] for word in sorted(repeated)
        if len(word) >= MIN_WORD_LENGTH and WORD.fullmatch(word) and counts[word] < MIN_DOCUMENT_FREQUENCY
    }
    details = {
        "image_id": row["image_id"],
        "fallback_only": row["fallback_only"],
        "before": before,
        "suspects": suspects,
        "candidates": [],
        "after": before,
    }
    if len(suspects) != 1:
        details["reason"] = "multiple_suspect_words" if suspects else "no_eligible_suspect"
        return details

    suspect, = suspects
    candidates = [{"word": suspect, "training_document_frequency": counts[suspect], "caption": before}]
    for word in vocabulary:
        if len(word) > len(suspect) and word.startswith(suspect):
            caption = " ".join(
                word if repeats and token.lower() == suspect else token for token, repeats in grouped
            )
            candidates.append({"word": word, "training_document_frequency": counts[word], "caption": caption})

    tokenizer = processor.tokenizer
    embedding = embed_images(model, processor, archive, [row["image_id"]])
    for offset in range(0, len(candidates), TEXT_BATCH_SIZE):
        batch = candidates[offset : offset + TEXT_BATCH_SIZE]
        captions = [candidate["caption"] for candidate in batch]
        mean_scores = text_mean_logp(model, tokenizer, captions, embedding)[0].tolist()
        token_counts = tokenizer(captions, padding=True, return_tensors="pt").attention_mask.sum(dim=1).tolist()
        for candidate, mean_logp, token_count in zip(batch, mean_scores, token_counts, strict=True):
            scored_tokens = token_count - 1
            if not isfinite(mean_logp) or scored_tokens < 1:
                raise ValueError(f"Invalid token likelihood for {row['image_id']}.")
            candidate.update(scored_tokens=scored_tokens, mean_logp=mean_logp, sum_logp=mean_logp * scored_tokens)

    original = candidates[0]
    best = max(candidates, key=lambda candidate: candidate["mean_logp"])
    details["candidates"] = candidates
    if len(candidates) == 1:
        details["reason"] = "no_training_prefix_extension"
    elif best is original:
        details["reason"] = "original_best_mean_logp"
    elif best["sum_logp"] <= original["sum_logp"]:
        details["reason"] = "completion_did_not_improve_sum_logp"
    else:
        details["after"] = best["caption"]
        details["reason"] = "completion_improved_mean_and_sum_logp"
    return details


@torch.inference_mode()
def main():
    if OUT.exists():
        raise FileExistsError(f"{OUT} already exists.")

    split = read_csv(SPLIT)
    train_ids = {row["image_id"] for row in split if row["split"] == "train"}
    validation_ids = [row["image_id"] for row in split if row["split"] == "validation"]
    rows = read_csv(SOURCE)
    if (len(split) != 2500 or len(train_ids) != 2000 or len(validation_ids) != 500
            or len(set(validation_ids)) != 500 or train_ids.intersection(validation_ids)
            or [row["image_id"] for row in rows] != validation_ids):
        raise ValueError("Expected the saved 2,000 training and 500 validation IDs in the original order.")

    raw = [row["fallback_only"] for row in rows]
    before = [collapse_adjacent_words(caption) for caption in raw]
    after = before.copy()
    set_seed(SEED)
    model, processor, checkpoint_metrics = load_finetuned_model(checkpoint_run=CHECKPOINT_RUN, checkpoint=CHECKPOINT)
    if checkpoint_metrics["seed"] != SEED or checkpoint_metrics["model"] != MODEL:
        raise ValueError("Expected the original seed-42 BLIP checkpoint.")

    details = []
    with ZipFile(ZIP) as archive:
        counts = training_word_counts(archive, train_ids)
        vocabulary = sorted(word for word, count in counts.items() if count >= MIN_DOCUMENT_FREQUENCY)
        for index, row in enumerate(rows):
            if raw[index] != before[index]:
                decision = completion_details(row, before[index], counts, vocabulary, archive, model, processor)
                details.append(decision)
                after[index] = decision["after"]
        print(f"Decisions fixed for {len(details)} captions with adjacent repeats.", flush=True)

        reference_ids, references, _ = read_inputs(archive)
        if reference_ids != validation_ids:
            raise ValueError("BLEU reference order changed from the saved split.")

    bleu = BLEU(tokenize="13a", smooth_method="exp", references=references)
    scores = {
        name: bleu.corpus_score(captions, None).score
        for name, captions in (("fallback_only", raw), ("before", before), ("after", after))
    }
    signature = str(bleu.get_signature())
    control = json.loads((RUN / "adjacent_word_validation.json").read_text(encoding="utf-8"))
    if (signature != control["bleu_signature"]
            or not isclose(scores["fallback_only"], control["scores"]["before"]["bleu_4"], rel_tol=0, abs_tol=1e-10)
            or not isclose(scores["before"], control["scores"]["after"]["bleu_4"], rel_tol=0, abs_tol=1e-10)):
        raise ValueError("BLEU must reproduce the saved raw and collapsed fallback controls and exact signature.")

    metrics = {
        "model": MODEL,
        "revision": checkpoint_metrics["revision"],
        "training_seed": SEED,
        "checkpoint": str(CHECKPOINT),
        "decoder_dtype": str(model.dtype),
        "gpu": torch.cuda.get_device_name(),
        "split": str(SPLIT),
        "source": str(SOURCE),
        "training_images": len(train_ids),
        "training_captions": len(train_ids) * 5,
        "validation_images": len(validation_ids),
        "minimum_word_length": MIN_WORD_LENGTH,
        "minimum_completion_document_frequency": MIN_DOCUMENT_FREQUENCY,
        "text_batch_size": TEXT_BATCH_SIZE,
        "selection": "Choose the maximum mean log probability with the real image, with the original first on ties. "
                     "Accept it only if its summed log probability also strictly improves.",
        "baseline_reproduced": True,
        "bleu_signature": signature,
        "bleu_4": scores,
        "delta_bleu_4": scores["after"] - scores["before"],
        "changed_captions": sum(a != b for a, b in zip(before, after, strict=True)),
        "decisions": dict(Counter(decision["reason"] for decision in details)),
    }

    OUT.mkdir()
    with (OUT / "validation_comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "fallback_only", "before", "after"])
        writer.writerows(zip(validation_ids, raw, before, after, strict=True))
    for name, data in (("candidate_details.json", details), ("metrics.json", metrics)):
        with (OUT / name).open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(data, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
