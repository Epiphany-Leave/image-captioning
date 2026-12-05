"""Fine-tune only the last two BLIP text decoder blocks on the saved split."""

import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image
from sacrebleu.metrics import BLEU
from transformers import BlipForConditionalGeneration, BlipProcessor

from blip_baseline import MODEL, MAX_NEW_TOKENS, generate_captions, read_inputs, write_predictions
from fixed_caption import ROOT, SEED, read_table

ZIP = Path("data/buaa-ml-2026-fall-team3-ic.zip")
MICROBATCH = 2
ACCUMULATION = 4
LEARNING_RATE = 1e-5


def fine_tune_batch(model, processor, dataset, ids, captions, rng):
    images = []
    for image_id in ids:
        with Image.open(dataset / image_id) as image:
            images.append(image.convert("RGB"))

    batch = processor(images=images, text=[rng.choice(captions[image]) for image in ids],
                      padding=True, truncation=True, max_length=MAX_NEW_TOKENS + 2,
                      return_tensors="pt").to("cuda")
    # Generation begins with BLIP's decoder BOS token, not the tokenizer's CLS.
    batch["input_ids"][:, 0] = model.config.text_config.bos_token_id
    labels = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(**batch, labels=labels).loss


def compare_epoch_checkpoints(out, model, processor, train_rows, revision, learning_rate, training_seed):
    """Score saved epochs after training so FP16 inference cannot change the training weights."""
    prior = json.loads(Path("runs/blip_length_penalty/metrics.json").read_text(encoding="utf-8"))
    baseline = next(row["bleu_4"] for row in prior["results"] if row["length_penalty"] == 0.0)
    model.eval().half()
    layers = model.text_decoder.bert.encoder.layer
    bleu = BLEU(tokenize="13a", smooth_method="exp")
    predictions = []
    with ZipFile(ZIP) as archive:
        val_ids, references, _ = read_inputs(archive)
        for row in train_rows:
            epoch = row["epoch"]
            checkpoint = out / f"epoch_{epoch}" / "decoder_last2.pt"
            weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
            layers[-2:].load_state_dict(weights, strict=True)
            print(f"Validating epoch {epoch}: beams=3, length_penalty=0.0", flush=True)
            captions = generate_captions(
                archive, "data/images", val_ids, model, processor, batch_size=2,
                num_beams=3, length_penalty=0.0,
            )
            score = bleu.corpus_score(captions, references)
            signature = str(bleu.get_signature())
            if signature != prior["bleu_signature"]:
                raise ValueError(f"BLEU configuration changed: {signature}")
            row.update({
                "bleu_4": score.score,
                "delta_vs_historical_epoch_1": score.score - baseline,
                "mean_caption_tokens": score.sys_len / len(val_ids),
                "brevity_penalty": score.bp,
                "ngram_precisions": score.precisions,
                "checkpoint": str(checkpoint),
            })
            predictions.append(captions)
            print(f"Epoch {epoch}: BLEU-4={score.score:.4f}, training loss={row['mean_loss']:.4f}", flush=True)

    best_epoch = max(train_rows, key=lambda row: row["bleu_4"])["epoch"]
    metrics = {
        "model": MODEL, "revision": revision, "seed": training_seed,
        "trainable_decoder_blocks_zero_based": [len(layers) - 2, len(layers) - 1],
        "learning_rate": learning_rate, "microbatch": MICROBATCH, "gradient_accumulation": ACCUMULATION,
        "num_beams": 3, "length_penalty": 0.0, "max_new_tokens": MAX_NEW_TOKENS,
        "validation_images": len(val_ids), "bleu_signature": signature,
        "historical_epoch_1_bleu_4": baseline, "best_epoch": best_epoch, "epochs": train_rows,
    }
    with (out / "validation_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", *(f"caption_epoch_{row['epoch']}" for row in train_rows)])
        writer.writerows(zip(val_ids, *predictions, strict=True))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Best validation epoch: {best_epoch}. Results: {out.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-seed", type=int, default=SEED, help="Training RNG only; validation IDs come from the saved split.")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("runs/blip_last2"))
    parser.add_argument("--reuse-validation", type=Path, help="Replay training and reuse matching step evaluations from this run.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-steps", action="store_true",
                      help="Evaluate and save step 0 and every 50 optimizer updates.")
    mode.add_argument("--compare-epochs", action="store_true",
                      help="Save each epoch and compare validation BLEU using three beams and length penalty zero.")
    mode.add_argument("--fixed-step", type=int, help="Stop and evaluate once at this preselected optimizer update.")
    mode.add_argument("--smoke", action="store_true", help="Verify two optimizer updates on 16 real training images.")
    args = parser.parse_args()
    if args.fixed_step is not None and args.fixed_step < 1:
        parser.error("--fixed-step must be positive.")
    step_evaluation = args.compare_steps or args.fixed_step is not None
    if args.reuse_validation and not args.compare_steps:
        parser.error('--reuse-validation requires --compare-steps.')
    if not isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive.")
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    if not args.smoke and args.out.exists():
        parser.error(f"{args.out} already exists; choose a new --out directory.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("This recipe needs the WSL CUDA environment with BF16 support.")

    torch.manual_seed(args.training_seed)
    rng = random.Random(args.training_seed)
    original_blip = json.loads(Path("runs/blip_base/metrics.json").read_text(encoding="utf-8"))
    revision = original_blip["model_revision"]
    if original_blip["model"] != MODEL or original_blip["num_beams"] != 1 or original_blip["max_new_tokens"] != MAX_NEW_TOKENS:
        raise ValueError("This experiment expects the original BLIP-base generation settings.")

    train_captions = defaultdict(list)
    with ZipFile(ZIP) as archive:
        val_ids, references, test_ids = read_inputs(archive)
        val_set = set(val_ids)
        for image, sentence in read_table(archive, "data/captions.txt", ["image", "caption"]):
            if image not in val_set:
                sentence = sentence.strip()
                train_captions[image].append(sentence[:-2] + "." if sentence.endswith(" .") else sentence)
    if len(train_captions) != 2000 or any(len(refs) != 5 or not all(refs) for refs in train_captions.values()):
        raise ValueError("Expected 2,000 training images with five captions each.")
    image_dir = ZIP.parent / ROOT / "data/images"
    if not all((image_dir / image).is_file() for image in train_captions):
        raise ValueError(f"Training images are missing from {image_dir}.")

    torch.cuda.reset_peak_memory_stats()
    processor = BlipProcessor.from_pretrained(MODEL, revision=revision, local_files_only=True)
    model = BlipForConditionalGeneration.from_pretrained(
        MODEL, revision=revision, local_files_only=True, torch_dtype=torch.float32
    ).to("cuda")
    model.requires_grad_(False).eval()
    layers = model.text_decoder.bert.encoder.layer
    last_two = layers[-2:].requires_grad_(True).train()
    params = [p for p in model.parameters() if p.requires_grad]
    assert {id(p) for p in params} == {id(p) for p in last_two.parameters()}
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in params)
    print(f"Trainable: {trainable:,}/{total:,} parameters (decoder blocks {len(layers)-2}, {len(layers)-1}, zero-based)", flush=True)

    optimizer = torch.optim.AdamW(params, lr=args.learning_rate)
    images_per_update = MICROBATCH * ACCUMULATION
    if args.smoke:
        frozen_probe = [next(model.vision_model.parameters()), next(layers[0].parameters()),
                        model.text_decoder.bert.embeddings.word_embeddings.weight,
                        model.text_decoder.get_output_embeddings().weight]
        trained_probe = [layer.output.LayerNorm.weight for layer in last_two]
        frozen_before = [p.detach().clone() for p in frozen_probe]
        trained_before = [p.detach().clone() for p in trained_probe]

    if args.compare_epochs or step_evaluation:
        args.out.mkdir(parents=True)
    if step_evaluation:
        from step_validation import StepValidation

        curve = StepValidation(args.out, ZIP, model, processor, val_ids, references, original_blip["bleu_signature"])
        if args.reuse_validation:
            curve.reuse_validation(args.reuse_validation, revision, args.learning_rate)
        if args.fixed_step is None:
            curve.record(0, None, last_two)
        global_step = 0
        interval_loss = 0.0
        interval_images = 0
    started = time.monotonic()
    train_rows = []
    updates_per_epoch = math.ceil(len(train_captions) / images_per_update)
    epochs = math.ceil(args.fixed_step / updates_per_epoch) if args.fixed_step else args.epochs
    for epoch in range(1 if args.smoke else epochs):
        ids = sorted(train_captions)
        rng.shuffle(ids)
        if args.fixed_step:
            ids = ids[:(args.fixed_step - global_step) * images_per_update]
        if args.smoke:
            ids = ids[:2 * images_per_update]
        loss_sum = 0.0
        for step, offset in enumerate(range(0, len(ids), images_per_update), start=1):
            group = ids[offset:offset + images_per_update]
            optimizer.zero_grad(set_to_none=True)
            group_loss = 0.0
            for begin in range(0, len(group), MICROBATCH):
                batch_ids = group[begin:begin + MICROBATCH]
                loss = fine_tune_batch(model, processor, image_dir, batch_ids, train_captions, rng)
                loss_value = loss.item()
                if not isfinite(loss_value):
                    raise RuntimeError("Non-finite training loss.")
                (loss * (len(batch_ids) / len(group))).backward()
                group_loss += loss_value * len(batch_ids)
            loss_sum += group_loss
            grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            if step_evaluation:
                global_step += 1
                interval_loss += group_loss
                interval_images += len(group)
                if global_step % 50 == 0 or global_step == args.fixed_step:
                    if args.fixed_step is None or global_step == args.fixed_step:
                        curve.record(global_step, interval_loss / interval_images, last_two)
                    interval_loss = 0.0
                    interval_images = 0
            if args.smoke or step % 50 == 0 or offset + len(group) == len(ids):
                print(f"Epoch {epoch+1}: step {step}, images {offset+len(group)}/{len(ids)}, "
                      f"mean loss {loss_sum/(offset+len(group)):.4f}, grad norm {grad_norm.item():.3f}", flush=True)
        train_rows.append({"epoch": epoch + 1, "images": len(ids), "mean_loss": loss_sum / len(ids)})
        if args.compare_epochs:
            epoch_dir = args.out / f"epoch_{epoch + 1}"
            epoch_dir.mkdir()
            torch.save({name: value.cpu() for name, value in last_two.state_dict().items()}, epoch_dir / "decoder_last2.pt")
    if step_evaluation:
        best = max(curve.rows, key=lambda row: row["bleu_4"])
        metrics = {
            "model": MODEL, "revision": revision, "seed": args.training_seed, "learning_rate": args.learning_rate,
            "microbatch": MICROBATCH, "gradient_accumulation": ACCUMULATION,
            "trainable_decoder_blocks_zero_based": [len(layers) - 2, len(layers) - 1],
            "trainable_parameters": trainable, "total_parameters": total, "epochs": (global_step / updates_per_epoch),
            "num_beams": 3, "length_penalty": 0.0, "max_new_tokens": MAX_NEW_TOKENS,
            "validation_images": len(val_ids), "bleu_signature": curve.signature,
            "loss_window_updates": 50, "best_step": best["step"], "best_bleu_4": best["bleu_4"],
        }
        if args.fixed_step is not None:
            metrics["fixed_step"] = args.fixed_step
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Best validation checkpoint: step {best['step']}, BLEU-4 {best['bleu_4']:.4f}", flush=True)
        return
    training_seconds = time.monotonic() - started
    training_peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    print(f"Training: {training_seconds:.1f}s, peak allocated {training_peak:.1f} MiB", flush=True)

    if args.smoke:
        assert all(p.grad is None and torch.equal(p, before) for p, before in zip(frozen_probe, frozen_before, strict=True))
        assert all(not torch.equal(p, before) for p, before in zip(trained_probe, trained_before, strict=True))
        print("Smoke passed: both target blocks updated; vision, first text block, embeddings and output head stayed unchanged.")
        return

    optimizer.zero_grad(set_to_none=True)
    del optimizer
    if args.compare_epochs:
        compare_epoch_checkpoints(args.out, model, processor, train_rows, revision, args.learning_rate, args.training_seed)
        return
    args.out.mkdir(parents=True)
    torch.save({name: value.cpu() for name, value in last_two.state_dict().items()}, args.out / "decoder_last2.pt")
    # Match the original BLIP run's FP16 greedy generation.
    model.eval().half()
    torch.cuda.reset_peak_memory_stats()
    with ZipFile(ZIP) as archive:
        validation = generate_captions(archive, "data/images", val_ids, model, processor, batch_size=2)
        bleu = BLEU(tokenize="13a", smooth_method="exp")
        score = bleu.corpus_score(validation, references).score
        signature = str(bleu.get_signature())
        if signature != original_blip["bleu_signature"]:
            raise ValueError("The BLEU configuration differs from the original run.")
        base_score = original_blip["local_bleu_4"]
        print(f"Validation BLEU-4: {score:.4f} (original {base_score:.4f}, delta {score - base_score:+.4f})", flush=True)
        test = generate_captions(archive, "test/images", test_ids, model, processor, batch_size=2)

    metrics = {
        "model": MODEL,
        "revision": revision,
        "trainable_decoder_blocks_zero_based": [len(layers) - 2, len(layers) - 1],
        "trainable_parameters": trainable,
        "total_parameters": total,
        "seed": args.training_seed,
        "learning_rate": args.learning_rate,
        "microbatch": MICROBATCH,
        "gradient_accumulation": ACCUMULATION,
        "epochs": train_rows,
        "training_seconds": round(training_seconds, 1),
        "training_peak_allocated_mib": training_peak,
        "inference_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "validation_images": len(val_ids),
        "bleu_signature": signature,
        "original_blip_bleu_4": base_score,
        "local_bleu_4": score,
        "delta_bleu_4": score - base_score,
        "submission_rows": len(test_ids),
    }
    write_predictions(args.out / "validation_predictions.csv", val_ids, validation)
    write_predictions(args.out / "submission.csv", test_ids, test)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()

