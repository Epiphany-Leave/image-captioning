"""Use frozen CLIP to rank the saved automatic word-completion candidates."""

import csv
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image
from sacrebleu.metrics import BLEU
from transformers import CLIPModel, CLIPProcessor, set_seed

from blip_baseline import BASELINE, read_inputs
from evaluate_reranking import read_csv
from finetune_blip import ZIP
from fixed_caption import ROOT
from generate_rerank_candidates import CHECKPOINT
from validate_word_completion import OUT as SOURCE

CLIP_NAME = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
OUT = Path("runs/blip_clip_completion")


@torch.inference_mode()
def main():
    if OUT.exists():
        raise FileExistsError(f"Existing experiment preserved: {OUT}")
    baseline = json.loads((SOURCE / "metrics.json").read_text(encoding="utf-8"))
    previous = read_csv(SOURCE / "validation_comparison.csv")
    pools = json.loads((SOURCE / "candidate_details.json").read_text(encoding="utf-8"))
    ids = [row["image_id"] for row in read_csv(BASELINE / "split.csv") if row["split"] == "validation"]
    if (len(ids) != 500 or len(set(ids)) != 500 or [row["image_id"] for row in previous] != ids
            or baseline["training_seed"] != 42 or baseline["checkpoint"] != str(CHECKPOINT)
            or any(row["before"] != row["after"] for row in previous)):
        raise ValueError("Expected the fixed seed-42 A200 validation baseline.")
    before = {row["image_id"]: row["before"] for row in previous}
    after = before.copy()

    set_seed(42)
    model = CLIPModel.from_pretrained(
        CLIP_NAME, revision=CLIP_REVISION, local_files_only=True, use_safetensors=False
    ).eval().requires_grad_(False).to("cuda")
    processor = CLIPProcessor.from_pretrained(
        CLIP_NAME, revision=CLIP_REVISION, local_files_only=True, use_fast=False
    )
    assert not model.training and all(not p.requires_grad for p in model.parameters())

    decisions = []
    seen = set()
    with ZipFile(ZIP) as archive:
        for pool in pools:
            image_id = pool["image_id"]
            captions = [candidate["caption"] for candidate in pool["candidates"]]
            if (image_id in seen or image_id not in before or not captions
                    or pool["before"] != before[image_id] or captions[0] != before[image_id]
                    or any(not caption.strip() for caption in captions)):
                raise ValueError("Candidate captions must include the original and match its image.")
            seen.add(image_id)
            with archive.open(f"{ROOT}/data/images/{image_id}") as stream, Image.open(stream) as image:
                pixels = image.convert("RGB")
            inputs = processor(images=pixels, text=captions, padding=True, return_tensors="pt")
            if inputs.input_ids.shape[1] > model.config.text_config.max_position_embeddings:
                raise ValueError("CLIP cannot score the entire candidate without truncation.")
            output = model(**inputs.to(model.device))
            cosine = (output.image_embeds @ output.text_embeds.T)[0]
            if not torch.isfinite(cosine).all():
                raise ValueError("Nonfinite CLIP cosine similarity.")
            if not torch.allclose(
                cosine * model.logit_scale.exp(), output.logits_per_image[0], atol=1e-4, rtol=1e-5
            ):
                raise ValueError("Cosine scores do not match CLIP image-text logits.")
            scores = cosine.tolist()
            # The original is first, so exact ties retain it.
            winner = max(range(len(captions)), key=scores.__getitem__)
            after[image_id] = captions[winner]
            decisions.append({
                "image_id": image_id, "before": before[image_id], "after": after[image_id],
                "selected_index": winner,
                "candidates": [
                    {"caption": caption, "cosine_similarity": score}
                    for caption, score in zip(captions, scores, strict=True)
                ],
                "similarity_gain_over_original": scores[winner] - scores[0],
            })
        print(f"CLIP selected captions for {len(decisions)} images.", flush=True)

        reference_ids, references, _ = read_inputs(archive)
        if reference_ids != ids:
            raise ValueError("Reference image order differs from the saved validation split.")

    bleu = BLEU(tokenize="13a", smooth_method="exp", references=references)
    old_score = bleu.corpus_score([before[i] for i in ids], None).score
    new_score = bleu.corpus_score([after[i] for i in ids], None).score
    signature = str(bleu.get_signature())
    if (signature != baseline["bleu_signature"]
            or not isclose(old_score, baseline["bleu_4"]["before"], rel_tol=0, abs_tol=1e-10)):
        raise ValueError("Control BLEU and configuration must reproduce the previous experiment.")
    changes = [
        {"image_id": image_id, "before": before[image_id], "after": after[image_id]}
        for image_id in ids if before[image_id] != after[image_id]
    ]
    metrics = {
        "clip_model": CLIP_NAME, "clip_revision": CLIP_REVISION,
        "clip_dtype": str(model.dtype), "clip_frozen": True, "seed": 42,
        "blip_checkpoint": baseline["checkpoint"], "blip_revision": baseline["revision"],
        "source_candidates": str(SOURCE / "candidate_details.json"),
        "validation_split": str(BASELINE / "split.csv"), "validation_images": len(ids),
        "clip_scored_images": len(decisions),
        "clip_scored_pairs": sum(len(d["candidates"]) for d in decisions),
        "selection": "Maximum cosine similarity between normalized image and text embeddings. Original wins ties.",
        "bleu_signature": signature,
        "before_bleu_4": old_score, "after_bleu_4": new_score,
        "delta_bleu_4": new_score - old_score, "changed_captions": len(changes),
        "changes": changes,
    }
    OUT.mkdir()
    with (OUT / "validation_comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "before", "after"])
        writer.writerows((i, before[i], after[i]) for i in ids)
    for name, data in (("metrics.json", metrics), ("candidate_scores.json", decisions)):
        with (OUT / name).open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(data, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    main()
