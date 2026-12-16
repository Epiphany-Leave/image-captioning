"""Fine-tune and evaluate Microsoft GIT models on the fixed Flickr8k split (MPS/CUDA/CPU)."""

import argparse
import csv
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import torch
import torch.nn.functional as F
from PIL import Image
from sacrebleu.metrics import BLEU
from transformers import AutoModelForCausalLM, AutoProcessor

from blip_baseline import COLUMNS, read_inputs, write_predictions
from fixed_caption import ARCHIVE, ROOT, SEED, read_table
from validate_output_format import format_caption

DEFAULT_MODEL = "microsoft/git-base-coco"
MAX_NEW_TOKENS = 32


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TeeStream:
    """Mirror stdout to a timestamped local train.log file inside the run directory."""

    def __init__(self, primary, log_path: Path):
        self.primary = primary
        self.file = log_path.open("a", encoding="utf-8")
        self._at_line_start = True

    def write(self, data: str):
        self.primary.write(data)
        if not data:
            return 0
        for part in data.splitlines(keepends=True):
            if self._at_line_start and part.strip():
                stamp = datetime.now().strftime("[%Y-%m-%d %H:%M:%S] ")
                self.file.write(stamp + part)
            else:
                self.file.write(part)
            self._at_line_start = part.endswith("\n")
        return len(data)

    def flush(self):
        self.primary.flush()
        self.file.flush()

    def close(self):
        self.flush()
        self.file.close()


def normalize_target_caption(text: str) -> str:
    text = text.strip()
    return text[:-2] + "." if text.endswith(" .") else text


def clean_decoded_caption(text: str) -> str:
    text = " ".join(text.split())
    # Git's BERT tokenizer can decode "word ." with a space before period; tighten for clean English.
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    # Match Flickr8k possessive spacing ("man 's" instead of BERT's "man ' s")
    text = re.sub(r"\s+'\s+s\b", " 's", text)
    return text.strip()


def has_repeated_word_trigram(text: str) -> bool:
    words = text.lower().split()
    if len(words) < 6:
        return False
    seen = set()
    for i in range(len(words) - 2):
        tri = (words[i], words[i + 1], words[i + 2])
        if tri in seen:
            return True
        seen.add(tri)
    return False


def load_train_captions(archive_path: Path, val_ids: list[str]) -> dict[str, list[str]]:
    val_set = set(val_ids)
    train_captions = defaultdict(list)
    with ZipFile(archive_path) as archive:
        for image, sentence in read_table(archive, "data/captions.txt", ["image", "caption"]):
            if image not in val_set:
                train_captions[image].append(normalize_target_caption(sentence))
    if len(train_captions) != 2000 or any(len(refs) != 5 or not all(refs) for refs in train_captions.values()):
        raise ValueError("Expected 2,000 training images with 5 non-empty captions each.")
    return dict(train_captions)


def configure_trainable_params(model, scope: str, lr: float, vision_lr_scale: float, weight_decay: float):
    """Configure frozen/trainable modules and AdamW param groups with no-decay on norm/bias."""
    model.requires_grad_(False)
    vision_layers = model.git.image_encoder.vision_model.encoder.layers
    num_vision = len(vision_layers)

    if scope == "decoder_proj":
        for module in (model.git.visual_projection, model.git.embeddings, model.git.encoder, model.output):
            module.requires_grad_(True)
        trainable_vision_blocks = []
    elif scope.startswith("top_vision_"):
        n_top = int(scope.split("_")[-1])
        if n_top < 1 or n_top > num_vision:
            raise ValueError(f"Invalid vision layer count {n_top} for model with {num_vision} vision layers.")
        for module in (
            model.git.visual_projection,
            model.git.embeddings,
            model.git.encoder,
            model.output,
            model.git.image_encoder.vision_model.post_layernorm,
        ):
            module.requires_grad_(True)
        for layer in vision_layers[-n_top:]:
            layer.requires_grad_(True)
        trainable_vision_blocks = list(range(num_vision - n_top, num_vision))
    elif scope == "full":
        model.requires_grad_(True)
        trainable_vision_blocks = list(range(num_vision))
    else:
        raise ValueError(f"Unknown --train-scope: {scope}")

    # Group parameters cleanly without duplicating tied weights (embeddings <-> output)
    seen_ids = set()
    groups = {
        "decoder_decay": [],
        "decoder_nodecay": [],
        "vision_decay": [],
        "vision_nodecay": [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        is_vision = name.startswith("git.image_encoder.")
        no_decay = param.ndim <= 1 or name.endswith(".bias") or "layernorm" in name.lower() or "LayerNorm" in name
        key = ("vision_" if is_vision else "decoder_") + ("nodecay" if no_decay else "decay")
        groups[key].append(param)

    param_groups = []
    if groups["decoder_decay"]:
        param_groups.append({"params": groups["decoder_decay"], "lr": lr, "weight_decay": weight_decay})
    if groups["decoder_nodecay"]:
        param_groups.append({"params": groups["decoder_nodecay"], "lr": lr, "weight_decay": 0.0})
    if groups["vision_decay"]:
        param_groups.append({"params": groups["vision_decay"], "lr": lr * vision_lr_scale, "weight_decay": weight_decay})
    if groups["vision_nodecay"]:
        param_groups.append({"params": groups["vision_nodecay"], "lr": lr * vision_lr_scale, "weight_decay": 0.0})

    trainable_params = [p for g in param_groups for p in g["params"]]
    total_count = sum(p.numel() for p in set(model.parameters()))
    trainable_count = sum(p.numel() for p in trainable_params)
    return param_groups, trainable_params, trainable_count, total_count, trainable_vision_blocks


def compute_git_single_shift_loss(model, pixel_values, input_ids, attention_mask, label_smoothing: float):
    """Explicit single-shift causal LM loss (avoids transformers 4.54.1 GitForCausalLM double-shift bug)."""
    outputs = model(
        pixel_values=pixel_values,
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    num_image_tokens = model.git.encoder.layer[0].attention.self.image_patch_tokens
    if outputs.logits.shape[1] != num_image_tokens + input_ids.shape[1]:
        raise RuntimeError(
            f"Unexpected GIT logits length {outputs.logits.shape[1]} vs image({num_image_tokens})+text({input_ids.shape[1]})."
        )
    shifted_logits = outputs.logits[:, num_image_tokens:-1, :].float()
    labels = input_ids.masked_fill(attention_mask == 0, -100)
    shifted_labels = labels[:, 1:]
    return F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.size(-1)),
        shifted_labels.reshape(-1),
        ignore_index=-100,
        label_smoothing=label_smoothing,
    )


@torch.inference_mode()
def generate_git_captions(
    image_dir: Path,
    image_ids: list[str],
    model,
    processor,
    device: torch.device,
    *,
    batch_size: int = 16,
    num_beams: int = 4,
    length_penalty: float = 0.6,
    no_repeat_ngram_size: int = 3,
    num_return_sequences: int = 1,
    max_new_tokens: int = MAX_NEW_TOKENS,
    eval_dtype: torch.dtype = torch.float32,
):
    model.eval()
    top1_captions = []
    all_candidates = []
    for offset in range(0, len(image_ids), batch_size):
        batch_ids = image_ids[offset : offset + batch_size]
        images = []
        for image_id in batch_ids:
            with Image.open(image_dir / image_id) as im:
                images.append(im.convert("RGB"))
        pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device=device, dtype=eval_dtype)
        gen_kwargs = {
            "pixel_values": pixel_values,
            "do_sample": False,
            "num_beams": num_beams,
            "num_return_sequences": num_return_sequences,
            "min_new_tokens": 2,
            "max_new_tokens": max_new_tokens,
            "length_penalty": length_penalty,
        }
        if no_repeat_ngram_size and no_repeat_ngram_size > 0:
            gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
        generated = model.generate(**gen_kwargs)
        decoded = [clean_decoded_caption(t) for t in processor.batch_decode(generated, skip_special_tokens=True)]
        if len(decoded) != len(batch_ids) * num_return_sequences:
            raise RuntimeError("Unexpected number of decoded sequences.")
        for i in range(len(batch_ids)):
            cands = decoded[i * num_return_sequences : (i + 1) * num_return_sequences]
            top1_captions.append(cands[0])
            all_candidates.append(cands)
        if (offset // batch_size + 1) % 10 == 0 or len(top1_captions) == len(image_ids):
            print(f"  Generated {len(top1_captions)}/{len(image_ids)}", flush=True)
    return top1_captions, all_candidates


def evaluate_captions(captions: list[str], references, expected_sig: str):
    bleu = BLEU(tokenize="13a", smooth_method="exp")
    raw_res = bleu.corpus_score(captions, references)
    sig = str(bleu.get_signature())
    if sig != expected_sig:
        raise ValueError(f"BLEU signature mismatch: {sig} vs {expected_sig}")
    fmt_captions = [format_caption(c, True, True) for c in captions]
    fmt_res = bleu.corpus_score(fmt_captions, references)
    return {
        "bleu_signature": sig,
        "raw": {
            "bleu_4": round(raw_res.score, 4),
            "bp": round(raw_res.bp, 4),
            "mean_tokens": round(raw_res.sys_len / len(captions), 3),
            "precisions": [round(p, 2) for p in raw_res.precisions],
            "repeated_trigrams": sum(has_repeated_word_trigram(c) for c in captions),
        },
        "capitalized_and_period": {
            "bleu_4": round(fmt_res.score, 4),
            "bp": round(fmt_res.bp, 4),
            "mean_tokens": round(fmt_res.sys_len / len(captions), 3),
            "precisions": [round(p, 2) for p in fmt_res.precisions],
        },
    }


def cosine_with_warmup_lr(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--train-scope", type=str, default="top_vision_2",
                        help="decoder_proj | top_vision_N | full")
    parser.add_argument("--caption-mode", type=str, default="all5", choices=["all5", "random1"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--vision-lr-scale", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--length-penalty", type=float, default=0.6)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=3)
    parser.add_argument("--num-return-sequences", type=int, default=1)
    parser.add_argument("--eval-dtype", type=str, default="fp32", choices=["fp32", "fp16"])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/git_base_exp"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--zero-shot", action="store_true", help="Evaluate pretrained model on validation set only.")
    mode.add_argument("--smoke", action="store_true", help="Verify loss alignment, grads, and MPS step speed (4 steps).")
    mode.add_argument("--eval-checkpoint", type=Path, help="Evaluate an existing saved checkpoint (with optional beam/lp sweep).")
    parser.add_argument("--save-test", action="store_true", help="Also generate test predictions & top-K candidates.")
    args = parser.parse_args()

    if not args.smoke and args.out.exists():
        parser.error(f"{args.out} already exists; choose a new --out directory.")

    tee = None
    orig_stdout = sys.stdout
    if not args.smoke:
        args.out.mkdir(parents=True)
        tee = TeeStream(orig_stdout, args.out / "train.log")
        sys.stdout = tee

    try:
        _run(args, parser)
    finally:
        if tee is not None:
            sys.stdout = orig_stdout
            tee.close()


def _run(args, parser):
    device = select_device(args.device)
    print(f"Using device: {device} | model: {args.model}", flush=True)
    print(f"CLI args: {vars(args)}", flush=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    expected_sig = json.loads(Path("runs/blip_base/metrics.json").read_text(encoding="utf-8"))["bleu_signature"]
    with ZipFile(ARCHIVE) as archive:
        val_ids, val_references, test_ids = read_inputs(archive)
    train_captions = load_train_captions(ARCHIVE, val_ids)
    train_img_dir = Path("data") / ROOT / "data/images"
    test_img_dir = Path("data") / ROOT / "test/images"

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, local_files_only=args.local_files_only
    ).to(device)
    model_revision = getattr(model.config, "_commit_hash", None)
    eval_dtype = torch.float16 if (args.eval_dtype == "fp16" and device.type in ("mps", "cuda")) else torch.float32

    if args.eval_checkpoint is not None:
        state = torch.load(args.eval_checkpoint, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys in checkpoint: {unexpected[:5]}")
        print(f"Loaded checkpoint {args.eval_checkpoint} (loaded {len(state)} tensors, frozen/unloaded {len(missing)})", flush=True)
        t0 = time.monotonic()
        val_top1, val_cands = generate_git_captions(
            train_img_dir, val_ids, model, processor, device,
            batch_size=args.eval_batch_size, num_beams=args.num_beams,
            length_penalty=args.length_penalty, no_repeat_ngram_size=args.no_repeat_ngram_size,
            num_return_sequences=args.num_return_sequences,
        )
        eval_metrics = evaluate_captions(val_top1, val_references, expected_sig)
        eval_metrics.update({
            "model": args.model,
            "model_revision": model_revision,
            "checkpoint": str(args.eval_checkpoint),
            "device": str(device),
            "num_beams": args.num_beams,
            "length_penalty": args.length_penalty,
            "no_repeat_ngram_size": args.no_repeat_ngram_size,
            "num_return_sequences": args.num_return_sequences,
            "val_seconds": round(time.monotonic() - t0, 1),
        })
        write_predictions(args.out / "validation_predictions.csv", val_ids, val_top1)
        if args.num_return_sequences > 1:
            (args.out / "val_candidates.json").write_text(
                json.dumps(dict(zip(val_ids, val_cands, strict=True)), indent=2) + "\n", encoding="utf-8"
            )
        if args.save_test:
            t1 = time.monotonic()
            test_top1, test_cands = generate_git_captions(
                test_img_dir, test_ids, model, processor, device,
                batch_size=args.eval_batch_size, num_beams=args.num_beams,
                length_penalty=args.length_penalty, no_repeat_ngram_size=args.no_repeat_ngram_size,
                num_return_sequences=args.num_return_sequences,
            )
            write_predictions(args.out / "submission_raw.csv", test_ids, test_top1)
            write_predictions(args.out / "submission_formatted.csv", test_ids, [format_caption(c, True, True) for c in test_top1])
            if args.num_return_sequences > 1:
                (args.out / "test_candidates.json").write_text(
                    json.dumps(dict(zip(test_ids, test_cands, strict=True)), indent=2) + "\n", encoding="utf-8"
                )
            eval_metrics["test_seconds"] = round(time.monotonic() - t1, 1)
        (args.out / "metrics.json").write_text(json.dumps(eval_metrics, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(eval_metrics, indent=2), flush=True)
        return

    if args.zero_shot:
        # Sanity-check our single-shift loss vs built-in double-shift bug on 4 training pairs
        sample_ids = sorted(train_captions)[:4]
        sample_imgs = [Image.open(train_img_dir / i).convert("RGB") for i in sample_ids]
        sample_txts = [train_captions[i][0] for i in sample_ids]
        batch = processor(images=sample_imgs, text=sample_txts, padding=True, truncation=True, max_length=40, return_tensors="pt").to(device)
        with torch.inference_mode():
            single_shift_loss = compute_git_single_shift_loss(
                model, batch["pixel_values"], batch["input_ids"], batch["attention_mask"], label_smoothing=0.0
            ).item()
            lbls = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
            hf_builtin_loss = model(**batch, labels=lbls).loss.item()
        print(f"Loss sanity check (pretrained on 4 Flickr8k pairs): explicit single-shift={single_shift_loss:.4f} vs HF builtin={hf_builtin_loss:.4f}", flush=True)

        t0 = time.monotonic()
        val_top1, _ = generate_git_captions(
            train_img_dir, val_ids, model, processor, device,
            batch_size=args.eval_batch_size, num_beams=args.num_beams,
            length_penalty=args.length_penalty, no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        elapsed = time.monotonic() - t0
        metrics = evaluate_captions(val_top1, val_references, expected_sig)
        metrics.update({
            "model": args.model,
            "model_revision": model_revision,
            "mode": "zero_shot",
            "device": str(device),
            "num_beams": args.num_beams,
            "length_penalty": args.length_penalty,
            "no_repeat_ngram_size": args.no_repeat_ngram_size,
            "val_seconds": round(elapsed, 1),
            "loss_sanity_single_shift": round(single_shift_loss, 4),
            "loss_sanity_hf_builtin": round(hf_builtin_loss, 4),
        })
        write_predictions(args.out / "validation_predictions.csv", val_ids, val_top1)
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metrics, indent=2), flush=True)
        print("Sample zero-shot outputs:", flush=True)
        for img_id, cap in zip(val_ids[:8], val_top1[:8]):
            print(f"  {img_id}: {cap}", flush=True)
        return

    param_groups, trainable_params, trainable_count, total_count, trainable_vision_blocks = configure_trainable_params(
        model, args.train_scope, args.lr, args.vision_lr_scale, args.weight_decay
    )
    print(
        f"Train scope={args.train_scope} | trainable={trainable_count:,}/{total_count:,} "
        f"({100.0 * trainable_count / total_count:.1f}%) | vision blocks={trainable_vision_blocks}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)

    if args.smoke:
        model.train()
        sample_pairs = [(img, train_captions[img][0]) for img in sorted(train_captions)[: args.batch_size * args.grad_accum * 4]]
        t0 = time.monotonic()
        eff_bs = args.batch_size * args.grad_accum
        for step in range(4):
            optimizer.zero_grad(set_to_none=True)
            chunk = sample_pairs[step * eff_bs : (step + 1) * eff_bs]
            step_loss = 0.0
            for b in range(0, len(chunk), args.batch_size):
                sub = chunk[b : b + args.batch_size]
                imgs = [Image.open(train_img_dir / img).convert("RGB") for img, _ in sub]
                txts = [txt for _, txt in sub]
                batch = processor(images=imgs, text=txts, padding=True, truncation=True, max_length=MAX_NEW_TOKENS + 4, return_tensors="pt").to(device)
                loss = compute_git_single_shift_loss(
                    model, batch["pixel_values"], batch["input_ids"], batch["attention_mask"], args.label_smoothing
                )
                (loss * (len(sub) / len(chunk))).backward()
                step_loss += loss.item() * (len(sub) / len(chunk))
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item()
            optimizer.step()
            print(f"Smoke step {step + 1}/4: loss={step_loss:.4f}, grad_norm={grad_norm:.3f}", flush=True)
        if device.type == "mps":
            torch.mps.synchronize()
        dt = time.monotonic() - t0
        sec_per_step = dt / 4.0
        steps_per_epoch = math.ceil((10000 if args.caption_mode == "all5" else 2000) / eff_bs)
        print(
            f"Smoke PASSED! {sec_per_step:.2f}s/opt_step (eff_bs={eff_bs}) -> "
            f"est. {steps_per_epoch * sec_per_step / 60.0:.1f} min/epoch ({steps_per_epoch} steps/epoch for {args.caption_mode})",
            flush=True,
        )
        return

    # Build epoch pair schedule
    rng = random.Random(args.seed)
    eff_bs = args.batch_size * args.grad_accum
    pairs_per_epoch = 10000 if args.caption_mode == "all5" else 2000
    steps_per_epoch = math.ceil(pairs_per_epoch / eff_bs)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(total_steps * args.warmup_ratio)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: cosine_with_warmup_lr(s, total_steps, warmup_steps)
    )

    curve_rows = []
    best_raw_bleu = -1.0
    best_fmt_bleu = -1.0
    best_epoch = -1
    best_val_preds = None
    best_val_cands = None
    best_eval_detail = None

    global_step = 0
    t_start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        if args.caption_mode == "all5":
            pairs = [(img, cap) for img in sorted(train_captions) for cap in train_captions[img]]
        else:
            pairs = [(img, rng.choice(train_captions[img])) for img in sorted(train_captions)]
        rng.shuffle(pairs)

        model.train()
        # Keep frozen vision blocks in eval mode so dropout/BN if any stay deterministic
        if args.train_scope == "decoder_proj":
            model.git.image_encoder.eval()

        epoch_loss_sum = 0.0
        epoch_samples = 0
        t_ep = time.monotonic()
        for step_idx, offset in enumerate(range(0, len(pairs), eff_bs), start=1):
            chunk = pairs[offset : offset + eff_bs]
            optimizer.zero_grad(set_to_none=True)
            chunk_loss = 0.0
            for b in range(0, len(chunk), args.batch_size):
                sub = chunk[b : b + args.batch_size]
                imgs = []
                for img_id, _ in sub:
                    with Image.open(train_img_dir / img_id) as im:
                        imgs.append(im.convert("RGB"))
                txts = [txt for _, txt in sub]
                batch = processor(
                    images=imgs, text=txts, padding=True, truncation=True,
                    max_length=MAX_NEW_TOKENS + 4, return_tensors="pt",
                ).to(device)
                if device.type == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = compute_git_single_shift_loss(
                            model, batch["pixel_values"], batch["input_ids"], batch["attention_mask"], args.label_smoothing
                        )
                else:
                    loss = compute_git_single_shift_loss(
                        model, batch["pixel_values"], batch["input_ids"], batch["attention_mask"], args.label_smoothing
                    )
                loss_val = loss.item()
                if not math.isfinite(loss_val):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch} step {step_idx}")
                (loss * (len(sub) / len(chunk))).backward()
                chunk_loss += loss_val * len(sub)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item()
            optimizer.step()
            scheduler.step()
            global_step += 1
            epoch_loss_sum += chunk_loss
            epoch_samples += len(chunk)

            if step_idx % 100 == 0 or step_idx == steps_per_epoch:
                cur_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch}/{args.epochs} step {step_idx}/{steps_per_epoch} | "
                    f"loss={epoch_loss_sum / epoch_samples:.4f} | lr={cur_lr:.2e} | grad={grad_norm:.2f} | "
                    f"elapsed={time.monotonic() - t_ep:.1f}s",
                    flush=True,
                )

        train_sec = time.monotonic() - t_ep
        mean_train_loss = epoch_loss_sum / epoch_samples

        # Snapshot exact FP32 weights before optional FP16 eval cast so training precision stays untouched
        trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
        epoch_fp32_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable_names}

        # Validate at epoch end
        t_val = time.monotonic()
        if eval_dtype == torch.float16:
            model.to(torch.float16)
        val_top1, val_cands = generate_git_captions(
            train_img_dir, val_ids, model, processor, device,
            batch_size=args.eval_batch_size, num_beams=args.num_beams,
            length_penalty=args.length_penalty, no_repeat_ngram_size=args.no_repeat_ngram_size,
            num_return_sequences=args.num_return_sequences, eval_dtype=eval_dtype,
        )
        if eval_dtype == torch.float16:
            model.to(torch.float32)
            model.load_state_dict(epoch_fp32_state, strict=False)
        val_sec = time.monotonic() - t_val
        ev = evaluate_captions(val_top1, val_references, expected_sig)
        row = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(mean_train_loss, 5),
            "val_bleu4_raw": ev["raw"]["bleu_4"],
            "val_bleu4_fmt": ev["capitalized_and_period"]["bleu_4"],
            "val_bp_raw": ev["raw"]["bp"],
            "val_bp_fmt": ev["capitalized_and_period"]["bp"],
            "val_mean_tokens_raw": ev["raw"]["mean_tokens"],
            "val_repeated_trigrams": ev["raw"]["repeated_trigrams"],
            "train_seconds": round(train_sec, 1),
            "val_seconds": round(val_sec, 1),
        }
        curve_rows.append(row)
        print(
            f"--> Epoch {epoch} VAL: raw BLEU-4={row['val_bleu4_raw']:.4f} (BP={row['val_bp_raw']:.4f}, len={row['val_mean_tokens_raw']:.2f}, rep3={row['val_repeated_trigrams']}) | "
            f"fmt BLEU-4={row['val_bleu4_fmt']:.4f} (BP={row['val_bp_fmt']:.4f}) | val={val_sec:.1f}s",
            flush=True,
        )

        # Save trainable state dict if best on formatted BLEU-4 (consistent comparison across epochs)
        if row["val_bleu4_fmt"] > best_fmt_bleu:
            best_fmt_bleu = row["val_bleu4_fmt"]
            best_raw_bleu = row["val_bleu4_raw"]
            best_epoch = epoch
            best_val_preds = val_top1
            best_val_cands = val_cands
            best_eval_detail = ev
            torch.save(epoch_fp32_state, args.out / "best_trainable.pt")

    # Save final trainable weights as well
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    final_state = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable_names}
    torch.save(final_state, args.out / "final_trainable.pt")

    with (args.out / "curve.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curve_rows[0]))
        writer.writeheader()
        writer.writerows(curve_rows)

    write_predictions(args.out / "validation_predictions.csv", val_ids, best_val_preds)
    if args.num_return_sequences > 1 and best_val_cands is not None:
        (args.out / "val_candidates.json").write_text(
            json.dumps(dict(zip(val_ids, best_val_cands, strict=True)), indent=2) + "\n", encoding="utf-8"
        )

    test_sec = None
    if args.save_test:
        # Reload best checkpoint for test inference
        best_state = torch.load(args.out / "best_trainable.pt", map_location="cpu", weights_only=True)
        model.to(torch.float32)
        model.load_state_dict(best_state, strict=False)
        if eval_dtype == torch.float16:
            model.to(torch.float16)
        t_test = time.monotonic()
        test_top1, test_cands = generate_git_captions(
            test_img_dir, test_ids, model, processor, device,
            batch_size=args.eval_batch_size, num_beams=args.num_beams,
            length_penalty=args.length_penalty, no_repeat_ngram_size=args.no_repeat_ngram_size,
            num_return_sequences=args.num_return_sequences, eval_dtype=eval_dtype,
        )
        test_sec = round(time.monotonic() - t_test, 1)
        write_predictions(args.out / "submission_raw.csv", test_ids, test_top1)
        write_predictions(args.out / "submission_formatted.csv", test_ids, [format_caption(c, True, True) for c in test_top1])
        if args.num_return_sequences > 1:
            (args.out / "test_candidates.json").write_text(
                json.dumps(dict(zip(test_ids, test_cands, strict=True)), indent=2) + "\n", encoding="utf-8"
            )

    summary = {
        "model": args.model,
        "model_revision": model_revision,
        "device": str(device),
        "train_scope": args.train_scope,
        "trainable_vision_blocks": trainable_vision_blocks,
        "trainable_parameters": trainable_count,
        "total_parameters": total_count,
        "caption_mode": args.caption_mode,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": eff_bs,
        "lr": args.lr,
        "vision_lr_scale": args.vision_lr_scale,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "label_smoothing": args.label_smoothing,
        "seed": args.seed,
        "num_beams": args.num_beams,
        "length_penalty": args.length_penalty,
        "no_repeat_ngram_size": args.no_repeat_ngram_size,
        "num_return_sequences": args.num_return_sequences,
        "eval_dtype": args.eval_dtype,
        "bleu_signature": expected_sig,
        "best_epoch": best_epoch,
        "best_val_bleu4_raw": best_raw_bleu,
        "best_val_bleu4_fmt": best_fmt_bleu,
        "best_eval_detail": best_eval_detail,
        "final_epoch_val_bleu4_raw": curve_rows[-1]["val_bleu4_raw"],
        "final_epoch_val_bleu4_fmt": curve_rows[-1]["val_bleu4_fmt"],
        "total_seconds": round(time.monotonic() - t_start, 1),
        "test_seconds": test_sec,
    }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Training complete! Summary:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
