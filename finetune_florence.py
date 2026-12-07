"""Train and evaluate Florence-2 on the fixed image-captioning split."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from collections import Counter
from zipfile import ZipFile
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoProcessor, Florence2ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.florence2.modeling_florence2 import shift_tokens_right
from PIL import Image
from sacrebleu.metrics import BLEU
from safetensors.torch import save_file, load_file

BASE = Path(__file__).resolve().parent
REPO = BASE
INVOCATION_DIR = Path.cwd()
os.chdir(REPO)
sys.path.insert(0, str(REPO))
from fixed_caption import ROOT, ARCHIVE, jpg_names, read_table
from blip_baseline import read_inputs
from validate_output_format import format_caption

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("mode", choices=["smoke", "train", "eval", "test"])
p.add_argument("--out", type=Path, required=True)
p.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16), default=8)
p.add_argument(
    "--model-dir", type=Path, required=True, help="Local pinned Florence-2 converted checkpoint"
)
p.add_argument(
    "--weights", type=Path, help="Optional fine-tuned decoder for eval; required for test"
)
a = p.parse_args()
out = (INVOCATION_DIR / a.out).resolve()
model_dir = (INVOCATION_DIR / a.model_dir).resolve()
weights = (INVOCATION_DIR / a.weights).resolve() if a.weights else None
if (a.mode == "test" and weights is None) or (weights and a.mode not in {"eval", "test"}):
    p.error("--weights is required for test and allowed only for eval/test")
if weights is not None and not weights.is_file():
    p.error(f"Missing decoder weights: {weights}")
if out.exists():
    p.error(f"Output directory already exists: {out}")
out.mkdir(parents=True)
inference = a.mode in {"eval", "test"}
split = Path("runs/fixed_caption/split.csv")
split_sha = hashlib.sha256(split.read_bytes()).hexdigest()
assert split_sha == "363ae442956b840e4fbdfdcc6e1545ae5681ee104e0296502aa92f455d6d8c09"
device = "cuda"
if not torch.cuda.is_available() or (not inference and not torch.cuda.is_bf16_supported()):
    p.error("CUDA is required; training also requires BF16 support")
random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.set_num_threads(4)
checkpoint = "florence-community/Florence-2-base-ft@0b03b6f15a4a211370fb204aee4e7dd48887ea37"
processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
model, info = Florence2ForConditionalGeneration.from_pretrained(
    model_dir,
    local_files_only=True,
    dtype=torch.float16 if inference else torch.float32,
    output_loading_info=True,
)
for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
    assert not info.get(k), (k, info[k])
model.eval().to(device)
task = "<CAPTION>"
trainable_prefix = "model.language_model.decoder.layers."
last_layers = set(
    range(
        len(model.model.language_model.decoder.layers) - 2,
        len(model.model.language_model.decoder.layers),
    )
)
params = {
    n: v
    for n, v in model.named_parameters()
    if n.startswith(trainable_prefix)
    and int(n.removeprefix(trainable_prefix).split(".")[0]) in last_layers
}
count = sum(v.numel() for v in params.values())
total = sum(v.numel() for v in model.parameters())
print(
    f"mode={a.mode} params={count}/{total} device={torch.cuda.get_device_name()} torch={torch.__version__} transformers={transformers.__version__}",
    flush=True,
)


def inputs(archive, ids, dtype, directory="data/images"):
    imgs = []
    for key in ids:
        with archive.open(f"{ROOT}/{directory}/{key}") as f:
            with Image.open(f) as im:
                imgs.append(im.convert("RGB"))
    x = processor(text=[task] * len(imgs), images=imgs, return_tensors="pt")
    return {
        k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device)
        for k, v in x.items()
    }, [im.size for im in imgs]


def generate(archive, ids, directory):
    pred = []
    started = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(ids), 4):
            inp, sizes = inputs(archive, ids[i : i + 4], torch.float16, directory)
            tokens = model.generate(**inp, do_sample=False, num_beams=3, max_new_tokens=32)
            captions = processor.batch_decode(tokens, skip_special_tokens=True)
            pred.extend(
                processor.post_process_generation(c, task=task, image_size=sz)[task].strip()
                for c, sz in zip(captions, sizes, strict=True)
            )
            if i % 100 == 0 or len(pred) == len(ids):
                print(
                    f"generated {len(pred)}/{len(ids)} {time.monotonic() - started:.1f}s",
                    flush=True,
                )
    assert len(pred) == len(set(ids)) == 500 and all(c and "<pad>" not in c for c in pred)
    return pred, time.monotonic() - started


def eval_full():
    with ZipFile(ARCHIVE) as archive:
        ids, refs, _ = read_inputs(archive)
        pred, elapsed = generate(archive, ids, "data/images")
        fmt = [format_caption(c, True, True) for c in pred]
        bleu = BLEU(tokenize="13a", smooth_method="exp", references=refs)

        def scores(c):
            z = bleu.corpus_score(c, None)
            return {
                "bleu4": z.score,
                "bp": z.bp,
                "mean_tokens": z.sys_len / len(ids),
                "precisions": z.precisions,
            }

        result = {
            "raw": scores(pred),
            "formatted": scores(fmt),
            "signature": str(bleu.get_signature()),
            "n": len(ids),
            "decode": {"task": task, "num_beams": 3, "max_new_tokens": 32, "sampling": False},
            "checkpoint": checkpoint,
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(),
            "dtype": "fp16",
            "seconds": elapsed,
            "split_sha256": split_sha,
        }
        assert result["signature"] == "nrefs:5|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0"
        with (out / "validation_predictions.csv").open("x", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "caption_raw", "caption_formatted"])
            w.writerows(zip(ids, pred, fmt, strict=True))
        avg = BLEU(tokenize="13a", smooth_method="exp", effective_order=True)
        with (out / "examples.json").open("x", encoding="utf-8") as f:
            examples = [
                {
                    "id": i,
                    "florence": c,
                    "refs": list(r),
                    "sentence_bleu": avg.sentence_score(c, r).score,
                }
                for i, c, r in zip(ids, fmt, zip(*refs), strict=True)
            ]
            json.dump(examples, f, indent=2)
        (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)


if inference:
    if weights is not None:
        w = load_file(weights)
        assert w.keys() == params.keys()
        with torch.no_grad():
            for name, v in w.items():
                params[name].copy_(v)
    if a.mode == "eval":
        eval_full()
    else:
        with ZipFile(ARCHIVE) as archive:
            ids = [
                i for i, _ in read_table(archive, "sample_submission.csv", ["image_id", "caption"])
            ]
            assert len(ids) == len(set(ids)) == 500 and set(ids) == jpg_names(
                archive, "test/images"
            )
            pred, _ = generate(archive, ids, "test/images")
        with (out / "submission.csv").open("x", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "caption"])
            w.writerows(zip(ids, (format_caption(c, True, True) for c in pred), strict=True))
    sys.exit()

for name, v in model.named_parameters():
    v.requires_grad_(name in params)
opt = torch.optim.AdamW(list(params.values()), lr=3e-5, weight_decay=0.01)
with split.open(encoding="utf-8", newline="") as f:
    train_ids = [r["image_id"] for r in csv.DictReader(f) if r["split"] == "train"]
assert len(train_ids) == len(set(train_ids)) == 2000
if a.mode == "smoke":
    train_ids = train_ids[:8]
select = set(train_ids)
id_index = {i: j for j, i in enumerate(train_ids)}


def target(c):
    c = c.strip()
    c = c[:-2] + "." if c.endswith(" .") else c
    return format_caption(c, True, True)


def labels_for(caps):
    x = processor.tokenizer(caps, padding=True, truncation=True, max_length=32, return_tensors="pt")
    return x.input_ids.masked_fill(x.attention_mask == 0, -100).to(device)


def encode(inp):
    ids = inp["input_ids"]
    embeds = model.get_input_embeddings()(ids)
    features = model.get_image_features(pixel_values=inp["pixel_values"]).pooler_output.to(
        embeds.dtype
    )
    mask = (ids == model.config.image_token_id).unsqueeze(-1).expand_as(embeds)
    embeds = embeds.masked_scatter(mask, features)
    enc = model.model.language_model.encoder(
        inputs_embeds=embeds, attention_mask=inp["attention_mask"]
    ).last_hidden_state
    return enc, inp["attention_mask"]


def loss_for(logits, labels):
    return F.cross_entropy(
        logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100, label_smoothing=0.1
    )


t = time.monotonic()
with ZipFile(ARCHIVE) as archive:
    val_ids, _, _ = read_inputs(archive)
    assert not set(val_ids) & select
    pairs = [
        (id_index[i], target(c))
        for i, c in read_table(archive, "data/captions.txt", ["image", "caption"])
        if i in select
    ]
    assert Counter(i for i, _ in pairs) == Counter({j: 5 for j in range(len(train_ids))})
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        choice = [(j, c) for j, c in pairs if 0 <= j < 4]
        ids = [train_ids[j] for j in range(4)]
        first = [next(c for j0, c in choice if j0 == j) for j in range(4)]
        sample_x, _ = inputs(archive, ids, torch.float32)
        label = labels_for(first)
        dd = shift_tokens_right(
            label,
            model.config.text_config.pad_token_id,
            model.config.text_config.decoder_start_token_id,
        )
        direct = model(**sample_x, decoder_input_ids=dd, use_cache=False).logits
        sample_e, sample_m = encode(sample_x)
        cached = model(
            encoder_outputs=BaseModelOutput(last_hidden_state=sample_e),
            attention_mask=sample_m,
            decoder_input_ids=dd,
            use_cache=False,
        ).logits
        torch.testing.assert_close(cached, direct, rtol=0, atol=0)
        print(
            "cached vs direct logits identical; sample label loss",
            float(loss_for(direct, label)),
            flush=True,
        )
        del direct, cached, dd, label, sample_x, sample_e, sample_m
        feats = None
        masks = None
        for j in range(0, len(train_ids), 4):
            x, _ = inputs(archive, train_ids[j : j + 4], torch.float32)
            e, m = encode(x)
            if feats is None:
                feats = torch.empty((len(train_ids), *e.shape[1:]), dtype=e.dtype)
                masks = torch.empty((len(train_ids), *m.shape[1:]), dtype=m.dtype)
            feats[j : j + len(e)].copy_(e.cpu())
            masks[j : j + len(m)].copy_(m.cpu())
            if j % 400 == 0 or j + 4 >= len(train_ids):
                print(
                    f"encoded {min(j + 4, len(train_ids))}/{len(train_ids)} {time.monotonic() - t:.1f}s",
                    flush=True,
                )
    del x, e, m
g = random.Random(42)
g.shuffle(pairs)
mb = a.batch
assert 16 % mb == 0
accum = 16 // mb
total_steps = math.ceil(len(pairs) / 16)
warm = max(1, round(total_steps * 0.1))
for j in last_layers:
    model.model.language_model.decoder.layers[j].train()
losses = []
tt = time.monotonic()
for step in range(total_steps):
    if step < warm:
        factor = (step + 1) / warm
    else:
        factor = 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm)))
    for pg in opt.param_groups:
        pg["lr"] = 3e-5 * factor
    opt.zero_grad(set_to_none=True)
    logs = []
    window = pairs[step * 16 : (step + 1) * 16]
    for b in range(0, len(window), mb):
        part = window[b : b + mb]
        idx = [j for j, _ in part]
        label = labels_for([c for _, c in part])
        dd = shift_tokens_right(
            label,
            model.config.text_config.pad_token_id,
            model.config.text_config.decoder_start_token_id,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(
                encoder_outputs=BaseModelOutput(last_hidden_state=feats[idx].to(device)),
                attention_mask=masks[idx].to(device),
                decoder_input_ids=dd,
                use_cache=False,
            ).logits
            loss = loss_for(z, label)
        logs.append(float(loss.detach()))
        (loss * (len(part) / len(window))).backward()
    grad = float(
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
    )
    opt.step()
    value = sum(logs) / len(logs)
    losses.append(
        {"step": step + 1, "loss": value, "lr": opt.param_groups[0]["lr"], "grad_norm": grad}
    )
    if step == 0 or (step + 1) % 100 == 0 or step + 1 == total_steps:
        print(
            f"train {step + 1}/{total_steps} loss={value:.4f} grad={grad:.4f} time={time.monotonic() - tt:.1f}s",
            flush=True,
        )

from safetensors import safe_open

base_weight = model_dir / "model.safetensors"
with safe_open(base_weight, framework="pt", device="cpu") as initial:
    changes = {
        n: float((v.detach().cpu() - initial.get_tensor(n)).abs().max()) for n, v in params.items()
    }
    assert sum(x > 0 for x in changes.values()) == len(params), changes
    unchanged_keys = [
        n for n, _ in model.named_parameters() if n not in params and n in initial.keys()
    ]
    fixed_checked = []
    for n in (unchanged_keys[0], unchanged_keys[-1]):
        assert torch.equal(model.get_parameter(n).detach().cpu(), initial.get_tensor(n)), n
        fixed_checked.append(n)
report = {
    "seed": 42,
    "checkpoint": checkpoint,
    "split_sha256": split_sha,
    "train_images": len(train_ids),
    "train_pairs": len(pairs),
    "updates": total_steps,
    "effective_batch": 16,
    "microbatch": mb,
    "peak_lr": 3e-5,
    "schedule": "warmup 10% then cosine",
    "label_smoothing": 0.1,
    "trainable_scope": "last two BART decoder blocks",
    "trainable_params": count,
    "total_params": total,
    "max_mag_param_change": max(changes.values()),
    "verified_frozen_params": fixed_checked,
    "encode_seconds": tt - t,
    "train_seconds": time.monotonic() - tt,
    "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
    "loss_first_window_mean": sum(x["loss"] for x in losses[:50]) / len(losses[:50]),
    "loss_last_window_mean": sum(x["loss"] for x in losses[-50:]) / len(losses[-50:]),
}
with (out / "training.csv").open("x", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(losses[0]))
    w.writeheader()
    w.writerows(losses)
(out / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
if a.mode == "train":
    save_file(
        {n: v.detach().cpu().contiguous() for n, v in params.items()},
        out / "decoder_last2.safetensors",
    )
print(json.dumps(report), flush=True)
