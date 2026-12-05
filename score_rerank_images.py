"""Rank the fixed A step-200 captions by image-conditioned token likelihood."""

import csv
import json
import math
import random
from collections import Counter
from zipfile import ZipFile

import torch
from PIL import Image

from blip_baseline import BASELINE, MODEL
from finetune_blip import ZIP
from fixed_caption import ROOT
from generate_rerank_candidates import CHECKPOINT, CHECKPOINT_RUN, OUT, SOURCES
from validate_blip_beams import load_finetuned_model

NEGATIVE_SEED = 42
NEGATIVE_COUNT = 8
VISION_BATCH_SIZE = 4


def read_pool():
    with (BASELINE / "split.csv").open(encoding="utf-8", newline="") as stream:
        split = list(csv.DictReader(stream))
    train_ids = sorted(row["image_id"] for row in split if row["split"] == "train")
    validation_ids = [row["image_id"] for row in split if row["split"] == "validation"]
    if len(set(train_ids)) != 2000 or len(set(validation_ids)) != 500 or set(train_ids) & set(validation_ids):
        raise ValueError("Expected the saved split of 2,000 training and 500 validation IDs.")
    negative_ids = random.Random(NEGATIVE_SEED).sample(train_ids, NEGATIVE_COUNT)

    with (OUT / "candidates.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["image_id", *SOURCES]:
            raise ValueError("Unexpected candidate pool columns.")
        pool = list(reader)
    if [row["image_id"] for row in pool] != validation_ids:
        raise ValueError("Candidate pool does not match the saved validation IDs and order.")
    if any(not row[source] for row in pool for source in SOURCES):
        raise ValueError("Candidate pool contains a missing or empty caption.")
    return pool, negative_ids


def embed_images(model, processor, archive, image_ids):
    images = []
    for image_id in image_ids:
        with archive.open(f"{ROOT}/data/images/{image_id}") as stream, Image.open(stream) as image:
            images.append(image.convert("RGB"))
    pixels = processor(images=images, return_tensors="pt").pixel_values
    return model.vision_model(pixel_values=pixels.to(device=model.device, dtype=model.dtype)).last_hidden_state


def text_mean_logp(model, tokenizer, captions, embeddings):
    batch = tokenizer(captions, padding=True, return_tensors="pt")
    last_ids = batch.input_ids.gather(1, batch.attention_mask.sum(dim=1, keepdim=True) - 1)
    if not ((batch.input_ids[:, 0] == tokenizer.cls_token_id) & (last_ids[:, 0] == tokenizer.sep_token_id)).all():
        raise ValueError("Expected BLIP tokenizer sequences framed by CLS and SEP.")
    batch.input_ids[:, 0] = model.config.text_config.bos_token_id
    batch.to(model.device)

    # Pair each caption with the real embedding and every fixed negative embedding.
    image_count = len(embeddings)
    image_context = embeddings.repeat_interleave(len(captions), dim=0)
    input_ids = batch.input_ids.repeat(image_count, 1)
    attention = batch.attention_mask.repeat(image_count, 1)
    logits = model.text_decoder(
        input_ids=input_ids,
        attention_mask=attention,
        encoder_hidden_states=image_context,
        encoder_attention_mask=torch.ones(image_context.shape[:2], dtype=torch.long, device=model.device),
        use_cache=False,
        return_logits=True,
    )
    target_mask = attention[:, 1:].bool()
    token_logp = torch.log_softmax(logits, dim=-1, dtype=torch.float32).gather(
        -1, input_ids[:, 1:, None]
    ).squeeze(-1)
    mean_logp = token_logp.masked_fill(~target_mask, 0).sum(dim=-1) / target_mask.sum(dim=-1)
    return mean_logp.reshape(image_count, len(captions))


@torch.inference_mode()
def main():
    pool, negative_ids = read_pool()
    model, processor, previous = load_finetuned_model(checkpoint_run=CHECKPOINT_RUN, checkpoint=CHECKPOINT)
    score_rows = []
    sanity = None
    with ZipFile(ZIP) as archive:
        negatives = embed_images(model, processor, archive, negative_ids)
        for offset in range(0, len(pool), VISION_BATCH_SIZE):
            rows = pool[offset : offset + VISION_BATCH_SIZE]
            matched = embed_images(model, processor, archive, [row["image_id"] for row in rows])
            for row, embedding in zip(rows, matched, strict=True):
                captions = list(dict.fromkeys(row[source] for source in SOURCES))
                image_contexts = torch.cat((embedding.unsqueeze(0), negatives))
                mean_logp = text_mean_logp(model, processor.tokenizer, captions, image_contexts)
                baseline = mean_logp[1:].mean(dim=0)
                visual_scores, wrong_image_scores = (mean_logp[:2] - baseline).tolist()
                if not all(map(math.isfinite, visual_scores + wrong_image_scores)):
                    raise RuntimeError(f"Non-finite visual scores for {row['image_id']}.")
                by_caption = dict(zip(captions, visual_scores, strict=True))
                wrong_by_caption = dict(zip(captions, wrong_image_scores, strict=True))
                scores = {source: by_caption[row[source]] for source in SOURCES}
                selected = max(scores, key=scores.__getitem__)
                wrong_selected = max(SOURCES, key=lambda source: wrong_by_caption[row[source]])
                score_rows.append([row["image_id"], *scores.values(), selected, wrong_selected])
                if sanity is None:
                    real = mean_logp[0, captions.index(row["default"])].item()
                    swapped = mean_logp[1, captions.index(row["default"])].item()
                    if real == swapped:
                        raise RuntimeError("Expected different token likelihoods for the first real image swap.")
                    sanity = {
                        "image_id": row["image_id"],
                        "swapped_train_image_id": negative_ids[0],
                        "same_caption": row["default"],
                        "real_mean_logp": real,
                        "swapped_mean_logp": swapped,
                        "real_minus_swapped": real - swapped,
                    }
            if (offset // VISION_BATCH_SIZE + 1) % 25 == 0 or len(score_rows) == len(pool):
                print(f"Image scores: {len(score_rows)}/{len(pool)}", flush=True)

    with (OUT / "image_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", *(f"score_{source}" for source in SOURCES), "selected_source", "wrong_image_source"])
        writer.writerows(score_rows)
    metadata = {
        "model": MODEL,
        "revision": previous["revision"],
        "checkpoint": str(CHECKPOINT),
        "training_seed": previous["seed"],
        "image_archive": str(ZIP),
        "image_directory": "data/images",
        "split": str(BASELINE / "split.csv"),
        "candidate_pool": str(OUT / "candidates.csv"),
        "score": "Mean next-token log probability with the real image minus the mean across fixed training images",
        "negative_seed": NEGATIVE_SEED,
        "negative_image_ids": negative_ids,
        "negative_sampling": "random.Random(42).sample(sorted(train_ids), 8)",
        "vision_batch_size": VISION_BATCH_SIZE,
        "decoder_dtype": str(model.dtype),
        "log_prob_dtype": "torch.float32",
        "tokens": "Use BOS as first input. Score caption tokens and SEP. Exclude the first input and padding.",
        "tie_order": list(SOURCES),
        "validation_images": len(score_rows),
        "selected_source_counts": dict(Counter(row[-2] for row in score_rows)),
        "wrong_image_control": {
            "target_image_id": negative_ids[0],
            "baseline": "Same mean over all eight fixed training images.",
            "selected_source_counts": dict(Counter(row[-1] for row in score_rows)),
            "changed_caption_count": sum(
                pool_row[score_row[-2]] != pool_row[score_row[-1]]
                for pool_row, score_row in zip(pool, score_rows, strict=True)
            ),
        },
        "sanity_check": sanity,
    }
    (OUT / "visual_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Image-swap sanity check: {sanity}", flush=True)


if __name__ == "__main__":
    main()
