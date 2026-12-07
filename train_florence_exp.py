"""Unified MPS/CUDA experiment harness for Florence-2 single-model optimization and ablations."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import torch
import torch.nn.functional as F
import transformers
from PIL import Image
from sacrebleu.metrics import BLEU
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor, Florence2ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.florence2.modeling_florence2 import shift_tokens_right

from blip_baseline import BASELINE, read_inputs
from fixed_caption import ARCHIVE, ROOT, jpg_names, read_table
from validate_output_format import format_caption

EXPECTED_SPLIT_SHA = "363ae442956b840e4fbdfdcc6e1545ae5681ee104e0296502aa92f455d6d8c09"
EXPECTED_SIG = "nrefs:5|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0"
CHECKPOINT_ID = "florence-community/Florence-2-base-ft@0b03b6f15a4a211370fb204aee4e7dd48887ea37"
TASK_PROMPT = "<CAPTION>"


class TeeLogger:
    """Log simultaneously to stdout and local train.log (gitignored)."""

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.fp = log_path.open("a", encoding="utf-8")

    def log(self, msg: str):
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.fp.write(line + "\n")
        self.fp.flush()

    def close(self):
        self.fp.close()


def resolve_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def device_name(device: str) -> str:
    if device == "cuda":
        return torch.cuda.get_device_name()
    if device == "mps":
        return "Apple Silicon MPS"
    return "CPU"


def seed_everything(seed: int, device: str):
    random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)


def normalize_target_caption(c: str) -> str:
    c = c.strip()
    c = c[:-2] + "." if c.endswith(" .") else c
    return format_caption(c, True, True)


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


def has_adjacent_repeat(text: str) -> bool:
    words = re.findall(r"[a-zA-Z]+", text.lower())
    return any(a == b for a, b in zip(words, words[1:]))


def build_train_vocab(archive: ZipFile, train_set: set[str]):
    tw, tlast = Counter(), Counter()
    for img, cap in read_table(archive, "data/captions.txt", ["image", "caption"]):
        if img in train_set:
            words = re.findall(r"[a-zA-Z]+", cap.lower())
            tw.update(words)
            if words:
                tlast[words[-1]] += 1
    return tw, tlast


def count_prefix_truncations(caps: list[str], tw: Counter, tlast: Counter) -> int:
    n = 0
    for cap in caps:
        words = re.findall(r"[a-zA-Z]+", cap.lower())
        if not words:
            continue
        last = words[-1]
        if len(last) >= 3 and tw[last] <= 2 and tlast[last] == 0:
            if any(w.startswith(last) and len(w) > len(last) and c >= 10 for w, c in tw.items()):
                n += 1
    return n


class LoRALinear(torch.nn.Module):
    """Lightweight pure-PyTorch LoRA wrapper (zero external deps, mergeable for zero inference overhead)."""

    def __init__(self, base: torch.nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.drop = torch.nn.Dropout(dropout) if dropout > 0 else torch.nn.Identity()
        self.lora_a = torch.nn.Parameter(
            torch.empty((r, base.in_features), dtype=base.weight.dtype, device=base.weight.device)
        )
        self.lora_b = torch.nn.Parameter(
            torch.zeros((base.out_features, r), dtype=base.weight.dtype, device=base.weight.device)
        )
        torch.nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lora_out = F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b) * self.scale
        return out + lora_out


def inject_decoder_lora(model: Florence2ForConditionalGeneration, r: int, alpha: float, dropout: float) -> None:
    """Wrap all attention and FFN linear projections in all 6 BART decoder layers with LoRA."""
    for layer in model.model.language_model.decoder.layers:
        for attn_name in ("self_attn", "encoder_attn"):
            attn = getattr(layer, attn_name)
            for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
                setattr(attn, proj, LoRALinear(getattr(attn, proj), r=r, alpha=alpha, dropout=dropout))
        for ffn_name in ("fc1", "fc2"):
            setattr(layer, ffn_name, LoRALinear(getattr(layer, ffn_name), r=r, alpha=alpha, dropout=dropout))


def select_trainable_params(model: Florence2ForConditionalGeneration, scope: str) -> dict[str, torch.nn.Parameter]:
    if scope == "decoder_lora":
        return {n: p for n, p in model.named_parameters() if n.endswith(".lora_a") or n.endswith(".lora_b")}
    dec_layers = len(model.model.language_model.decoder.layers)
    enc_layers = len(model.model.language_model.encoder.layers)
    dec_prefix = "model.language_model.decoder.layers."
    enc_prefix = "model.language_model.encoder.layers."

    if scope == "decoder_last2":
        keep_dec = set(range(dec_layers - 2, dec_layers))
        keep_enc = set()
        include_dec_norm = False
    elif scope == "decoder_last4":
        keep_dec = set(range(dec_layers - 4, dec_layers))
        keep_enc = set()
        include_dec_norm = False
    elif scope == "decoder_all6":
        keep_dec = set(range(dec_layers))
        keep_enc = set()
        include_dec_norm = False
    elif scope == "decoder_all6_norm":
        keep_dec = set(range(dec_layers))
        keep_enc = set()
        include_dec_norm = True
    elif scope == "enc_last2_dec_last2":
        keep_dec = set(range(dec_layers - 2, dec_layers))
        keep_enc = set(range(enc_layers - 2, enc_layers))
        include_dec_norm = False
    elif scope == "enc_last2_dec_all6":
        keep_dec = set(range(dec_layers))
        keep_enc = set(range(enc_layers - 2, enc_layers))
        include_dec_norm = False
    else:
        raise ValueError(f"Unsupported train scope: {scope}")

    selected = {}
    for name, p in model.named_parameters():
        take = False
        if name.startswith(dec_prefix):
            idx = int(name.removeprefix(dec_prefix).split(".")[0])
            take = idx in keep_dec
        elif name.startswith(enc_prefix):
            idx = int(name.removeprefix(enc_prefix).split(".")[0])
            take = idx in keep_enc
        elif include_dec_norm and name.startswith("model.language_model.decoder.layernorm_embedding"):
            take = True
        if take:
            selected[name] = p
    return selected


def scope_uses_frozen_encoder(scope: str) -> bool:
    return scope in {"decoder_last2", "decoder_last4", "decoder_all6", "decoder_all6_norm", "decoder_lora"}


def prepare_image_batch(archive: ZipFile, processor, ids: list[str], device: str, dtype: torch.dtype, directory: str):
    imgs = []
    for key in ids:
        with archive.open(f"{ROOT}/{directory}/{key}") as f:
            with Image.open(f) as im:
                imgs.append(im.convert("RGB"))
    x = processor(text=[TASK_PROMPT] * len(imgs), images=imgs, return_tensors="pt")
    inp = {
        k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device)
        for k, v in x.items()
    }
    return inp, [im.size for im in imgs]


def encode_fused_inputs(model, inp):
    """Run vision tower + multimodal input fusion, returning inputs_embeds and attention_mask."""
    ids = inp["input_ids"]
    embeds = model.get_input_embeddings()(ids)
    features = model.get_image_features(pixel_values=inp["pixel_values"]).pooler_output.to(embeds.dtype)
    mask = (ids == model.config.image_token_id).unsqueeze(-1).expand_as(embeds)
    embeds = embeds.masked_scatter(mask, features)
    return embeds, inp["attention_mask"]


def encode_full_encoder(model, inp):
    embeds, attn = encode_fused_inputs(model, inp)
    enc = model.model.language_model.encoder(inputs_embeds=embeds, attention_mask=attn).last_hidden_state
    return enc, attn


def get_or_build_feature_cache(
    cache_path: Path,
    model,
    processor,
    archive: ZipFile,
    ids: list[str],
    device: str,
    dtype: torch.dtype,
    mode: str,
    logger: TeeLogger,
    directory: str = "data/images",
    batch_size: int = 8,
):
    """Cache either encoder last_hidden_state ('encoder') or fused DaViT+prompt embeds ('fused')."""
    if cache_path.is_file():
        data = torch.load(cache_path, map_location="cpu", weights_only=True)
        if data.get("ids") == ids and data.get("checkpoint") == CHECKPOINT_ID and data.get("mode") == mode:
            logger.log(f"Loaded feature cache {cache_path} ({tuple(data['feats'].shape)}, {data['feats'].dtype})")
            return data["feats"], data["masks"], data["sizes"], 0.0

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    feats = None
    masks = None
    all_sizes = []
    model.eval()
    amp_ctx = torch.autocast(device, dtype=dtype) if device in {"cuda", "mps"} and dtype in {torch.bfloat16, torch.float16} else torch.no_grad()
    with torch.no_grad(), amp_ctx:
        for j in range(0, len(ids), batch_size):
            batch_ids = ids[j : j + batch_size]
            inp, sizes = prepare_image_batch(archive, processor, batch_ids, device, torch.float32, directory)
            all_sizes.extend(sizes)
            if mode == "encoder":
                e, m = encode_full_encoder(model, inp)
            else:
                e, m = encode_fused_inputs(model, inp)
            e = e.to(dtype)
            if feats is None:
                feats = torch.empty((len(ids), *e.shape[1:]), dtype=e.dtype)
                masks = torch.empty((len(ids), *m.shape[1:]), dtype=m.dtype)
            feats[j : j + len(e)].copy_(e.cpu())
            masks[j : j + len(m)].copy_(m.cpu())
            if j == 0 or (j + batch_size) % 400 < batch_size or j + batch_size >= len(ids):
                logger.log(f"  Cached {mode} [{min(j + batch_size, len(ids))}/{len(ids)}] {time.monotonic() - t0:.1f}s")
    device_sync(device)
    elapsed = time.monotonic() - t0
    torch.save(
        {
            "checkpoint": CHECKPOINT_ID,
            "mode": mode,
            "ids": ids,
            "feats": feats,
            "masks": masks,
            "sizes": all_sizes,
        },
        cache_path,
    )
    logger.log(f"Saved feature cache {cache_path} ({tuple(feats.shape)}, {feats.dtype}) in {elapsed:.1f}s")
    return feats, masks, all_sizes, elapsed


def evaluate_predictions(preds: list[str], val_refs: list[list[str]], tw: Counter, tlast: Counter) -> dict:
    fmt = [format_caption(c, True, True) for c in preds]
    bleu = BLEU(tokenize="13a", smooth_method="exp", references=val_refs)
    assert str(bleu.get_signature()) == EXPECTED_SIG

    def score_block(hyps: list[str]):
        z = bleu.corpus_score(hyps, None)
        return {
            "bleu4": round(z.score, 4),
            "bp": round(z.bp, 4),
            "mean_tokens": round(z.sys_len / len(hyps), 3),
            "precisions": [round(p, 2) for p in z.precisions],
        }

    return {
        "signature": EXPECTED_SIG,
        "raw": score_block(preds),
        "formatted": score_block(fmt),
        "repeated_trigrams": sum(has_repeated_word_trigram(c) for c in fmt),
        "adjacent_repeats": sum(has_adjacent_repeat(c) for c in fmt),
        "prefix_truncations": count_prefix_truncations(fmt, tw, tlast),
        "raw_vs_fmt_diffs": sum(a != b for a, b in zip(preds, fmt)),
    }


def generate_from_cached_encoder(
    model,
    processor,
    val_feats: torch.Tensor,
    val_masks: torch.Tensor,
    val_sizes: list[tuple[int, int]],
    device: str,
    eval_dtype: torch.dtype,
    *,
    num_beams: int,
    length_penalty: float,
    no_repeat_ngram_size: int,
    max_new_tokens: int,
    batch_size: int,
    frozen_encoder: bool = True,
    allow_cast_model: bool = False,
):
    """Fast deterministic beam decoding reusing cached encoder (or fused) tensors.

    Never casts model weights in-place unless allow_cast_model=True (post-training only),
    preventing FP16 quantization of FP32 trainable parameters during training.
    """
    model.eval()
    run_dtype = next(model.parameters()).dtype
    if allow_cast_model and run_dtype != eval_dtype:
        model.to(eval_dtype)
        run_dtype = eval_dtype
    preds = []
    t0 = time.monotonic()
    gen_kwargs = {
        "do_sample": False,
        "num_beams": num_beams,
        "length_penalty": length_penalty,
        "max_new_tokens": max_new_tokens,
    }
    if no_repeat_ngram_size > 0:
        gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size

    with torch.inference_mode():
        for i in range(0, len(val_sizes), batch_size):
            f_b = val_feats[i : i + batch_size].to(device=device, dtype=run_dtype)
            m_b = val_masks[i : i + batch_size].to(device=device)
            if not frozen_encoder:
                enc_b = model.model.language_model.encoder(inputs_embeds=f_b, attention_mask=m_b).last_hidden_state
            else:
                enc_b = f_b
            toks = model.generate(
                encoder_outputs=BaseModelOutput(last_hidden_state=enc_b),
                attention_mask=m_b,
                **gen_kwargs,
            )
            decoded = processor.batch_decode(toks, skip_special_tokens=True)
            for c, sz in zip(decoded, val_sizes[i : i + batch_size], strict=True):
                preds.append(processor.post_process_generation(c, task=TASK_PROMPT, image_size=sz)[TASK_PROMPT].strip())
    device_sync(device)
    elapsed = time.monotonic() - t0
    assert len(preds) == len(val_sizes) and all(c and "<pad>" not in c for c in preds)
    return preds, elapsed


def generate_direct(
    model,
    processor,
    archive: ZipFile,
    ids: list[str],
    directory: str,
    device: str,
    eval_dtype: torch.dtype,
    *,
    num_beams: int,
    length_penalty: float,
    no_repeat_ngram_size: int,
    max_new_tokens: int,
    batch_size: int,
):
    """Full end-to-end uncached generation directly from archive images."""
    prev_dtype = next(model.parameters()).dtype
    model.eval()
    if prev_dtype != eval_dtype:
        model.to(eval_dtype)
    preds = []
    t0 = time.monotonic()
    gen_kwargs = {
        "do_sample": False,
        "num_beams": num_beams,
        "length_penalty": length_penalty,
        "max_new_tokens": max_new_tokens,
    }
    if no_repeat_ngram_size > 0:
        gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size

    with torch.inference_mode():
        for i in range(0, len(ids), batch_size):
            inp, sizes = prepare_image_batch(archive, processor, ids[i : i + batch_size], device, eval_dtype, directory)
            toks = model.generate(**inp, **gen_kwargs)
            decoded = processor.batch_decode(toks, skip_special_tokens=True)
            for c, sz in zip(decoded, sizes, strict=True):
                preds.append(processor.post_process_generation(c, task=TASK_PROMPT, image_size=sz)[TASK_PROMPT].strip())
    device_sync(device)
    elapsed = time.monotonic() - t0
    if prev_dtype != eval_dtype:
        model.to(prev_dtype)
    assert len(preds) == len(set(ids)) == 500 and all(c and "<pad>" not in c for c in preds)
    return preds, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(".cache/florence-2-base-ft"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/florence_feats"))
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument(
        "--train-scope",
        default="decoder_last2",
        choices=["decoder_last2", "decoder_last4", "decoder_all6", "decoder_all6_norm", "decoder_lora", "enc_last2_dec_last2", "enc_last2_dec_all6"],
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--ema-decay", type=float, default=0.0, help="If >0 (e.g. 0.99), maintain FP32 EMA shadow weights and evaluate both raw and EMA")
    parser.add_argument("--caption-mode", default="all5", choices=["all5", "random1"])
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--effective-batch", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every-steps", type=int, default=0)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--num-beams", type=int, default=3)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--eval-weights", type=Path, default=None, help="Skip training and load saved trainable safetensors")
    parser.add_argument("--sweep-decoding", type=str, default="", help="Comma-separated beam:lp pairs, e.g. 3:0.4,3:0.6,3:0.8,3:1.0")
    parser.add_argument("--verify-direct", action="store_true", help="Verify best val prediction with full uncached direct generate")
    parser.add_argument("--select-best", action="store_true", help="Restore best mid-eval step weights instead of keeping final step")
    parser.add_argument("--save-test", action="store_true", help="Generate full uncached test submission.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")
    if args.effective_batch % args.microbatch != 0:
        parser.error("--effective-batch must be divisible by --microbatch")

    split_path = BASELINE / "split.csv"
    split_sha = hashlib.sha256(split_path.read_bytes()).hexdigest()
    assert split_sha == EXPECTED_SPLIT_SHA, f"Unexpected split SHA256: {split_sha}"

    args.out.mkdir(parents=True)
    logger = TeeLogger(args.out / "train.log")
    try:
        device = resolve_device(args.device)
        seed_everything(args.seed, device)
        logger.log(f"Device={device} ({device_name(device)}) | torch={torch.__version__} | transformers={transformers.__version__}")
        logger.log(f"Args: { {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()} }")

        processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
        model, info = Florence2ForConditionalGeneration.from_pretrained(
            args.model_dir, local_files_only=True, dtype=torch.float32, output_loading_info=True
        )
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            assert not info.get(k), (k, info[k])
        model.eval().to(device)
        if args.train_scope == "decoder_lora":
            inject_decoder_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)

        params = select_trainable_params(model, args.train_scope)
        trainable_count = sum(p.numel() for p in params.values())
        total_count = sum(p.numel() for p in model.parameters())
        frozen_encoder = scope_uses_frozen_encoder(args.train_scope)
        logger.log(f"Scope={args.train_scope} | trainable={trainable_count:,}/{total_count:,} ({100*trainable_count/total_count:.2f}%) | frozen_encoder={frozen_encoder}")

        with ZipFile(ARCHIVE) as archive:
            val_ids, val_refs, test_ids = read_inputs(archive)
            with split_path.open(encoding="utf-8", newline="") as f:
                train_ids = [r["image_id"] for r in csv.DictReader(f) if r["split"] == "train"]
            assert len(train_ids) == len(set(train_ids)) == 2000
            train_set = set(train_ids)
            assert not (set(val_ids) & train_set)
            tw, tlast = build_train_vocab(archive, train_set)

            # Build or load feature caches
            # IMPORTANT: On Apple MPS, bfloat16 autocast causes large encoder drift (max_diff ~35.6 vs CPU FP32);
            # always use pure FP32 feature caching and training on MPS, and BF16 only on CUDA.
            cache_mode = "encoder" if frozen_encoder else "fused"
            eval_dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
            train_amp_dtype = torch.bfloat16 if device == "cuda" else torch.float32

            val_cache_eval = args.cache_dir / f"val_{cache_mode}_{'fp16' if eval_dtype == torch.float16 else 'fp32'}.pt"
            val_feats, val_masks, val_sizes, val_cache_sec = get_or_build_feature_cache(
                val_cache_eval, model, processor, archive, val_ids, device, eval_dtype, cache_mode, logger
            )
            if args.eval_every_steps > 0 and args.eval_weights is None and eval_dtype != torch.float32:
                val_cache_f32 = args.cache_dir / f"val_{cache_mode}_fp32.pt"
                val_feats_mid, val_masks_mid, _, _ = get_or_build_feature_cache(
                    val_cache_f32, model, processor, archive, val_ids, device, torch.float32, cache_mode, logger
                )
            else:
                val_feats_mid, val_masks_mid = val_feats, val_masks

            training_summary = None
            curve_rows = []
            best_state = None
            ema_state = None
            best_bleu = -1.0
            best_step = 0

            if args.eval_weights is not None:
                w = load_file(args.eval_weights)
                assert set(w.keys()) == set(params.keys()), f"Weight keys mismatch for scope {args.train_scope}"
                with torch.no_grad():
                    for n, tensor in w.items():
                        params[n].copy_(tensor.to(device=device, dtype=params[n].dtype))
                logger.log(f"Loaded trainable weights from {args.eval_weights}")
            else:
                train_cache = args.cache_dir / f"train_{cache_mode}_{'bf16' if train_amp_dtype == torch.bfloat16 else 'fp32'}.pt"
                train_feats, train_masks, _, train_cache_sec = get_or_build_feature_cache(
                    train_cache, model, processor, archive, train_ids, device, train_amp_dtype, cache_mode, logger
                )

                # Snapshot initial frozen check weights
                frozen_names = [n for n, _ in model.named_parameters() if n not in params]
                check_frozen = {n: model.get_parameter(n).detach().cpu().clone() for n in (frozen_names[0], frozen_names[-1])}

                # Build training pairs (match captions.txt order before shuffle for exact baseline parity)
                id_index = {img: idx for idx, img in enumerate(train_ids)}
                raw_train_pairs = [
                    (id_index[img], normalize_target_caption(cap))
                    for img, cap in read_table(archive, "data/captions.txt", ["image", "caption"])
                    if img in train_set
                ]
                by_img = {idx: [] for idx in range(len(train_ids))}
                for idx, cap in raw_train_pairs:
                    by_img[idx].append(cap)
                assert all(len(v) == 5 for v in by_img.values())

                g = random.Random(args.seed)
                n_full_epochs = math.ceil(args.epochs)
                all_pairs = []
                for ep in range(n_full_epochs):
                    if args.caption_mode == "all5":
                        ep_pairs = list(raw_train_pairs)
                    else:
                        ep_pairs = [(idx, g.choice(by_img[idx])) for idx in range(len(train_ids))]
                    g.shuffle(ep_pairs)
                    all_pairs.extend(ep_pairs)

                pairs_per_epoch = 10000 if args.caption_mode == "all5" else 2000
                target_pairs = round(pairs_per_epoch * args.epochs)
                all_pairs = all_pairs[:target_pairs]
                total_steps = math.ceil(len(all_pairs) / args.effective_batch)
                warm_steps = max(1, round(total_steps * args.warmup_ratio))
                logger.log(f"Training {len(all_pairs)} pairs ({args.epochs} ep, {args.caption_mode}) -> {total_steps} steps (warmup={warm_steps})")

                for n, p in model.named_parameters():
                    p.requires_grad_(n in params)
                opt = torch.optim.AdamW(list(params.values()), lr=args.lr, weight_decay=args.weight_decay)
                ema_state = {n: p.detach().clone() for n, p in params.items()} if args.ema_decay > 0 else None

                def set_trainable_modules_mode(train_mode: bool):
                    model.eval()
                    if train_mode:
                        for n in params:
                            parts = n.split(".")
                            if "decoder" in parts and "layers" in parts:
                                layer_idx = int(parts[parts.index("layers") + 1])
                                model.model.language_model.decoder.layers[layer_idx].train()
                            elif "encoder" in parts and "layers" in parts:
                                layer_idx = int(parts[parts.index("layers") + 1])
                                model.model.language_model.encoder.layers[layer_idx].train()
                            elif "layernorm_embedding" in parts:
                                model.model.language_model.decoder.layernorm_embedding.train()

                def labels_for(caps: list[str]) -> torch.Tensor:
                    tok = processor.tokenizer(caps, padding=True, truncation=True, max_length=32, return_tensors="pt")
                    return tok.input_ids.masked_fill(tok.attention_mask == 0, -100).to(device)

                train_logs = []
                t_train = time.monotonic()
                set_trainable_modules_mode(True)

                for step in range(total_steps):
                    if step < warm_steps:
                        factor = (step + 1) / warm_steps
                    else:
                        factor = 0.5 * (1.0 + math.cos(math.pi * (step - warm_steps) / max(1, total_steps - warm_steps)))
                    cur_lr = args.lr * factor
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr

                    opt.zero_grad(set_to_none=True)
                    step_losses = []
                    window = all_pairs[step * args.effective_batch : (step + 1) * args.effective_batch]
                    for b in range(0, len(window), args.microbatch):
                        part = window[b : b + args.microbatch]
                        idx = [j for j, _ in part]
                        labels = labels_for([c for _, c in part])
                        dd = shift_tokens_right(
                            labels,
                            model.config.text_config.pad_token_id,
                            model.config.text_config.decoder_start_token_id,
                        )
                        f_b = train_feats[idx].to(device=device)
                        m_b = train_masks[idx].to(device=device)
                        amp_ctx = (
                            torch.autocast(device, dtype=train_amp_dtype)
                            if device in {"cuda", "mps"} and train_amp_dtype in {torch.bfloat16, torch.float16}
                            else torch.enable_grad()
                        )
                        with amp_ctx:
                            if frozen_encoder:
                                enc_out = BaseModelOutput(last_hidden_state=f_b)
                            else:
                                enc_out = BaseModelOutput(
                                    last_hidden_state=model.model.language_model.encoder(
                                        inputs_embeds=f_b, attention_mask=m_b
                                    ).last_hidden_state
                                )
                            logits = model(
                                encoder_outputs=enc_out,
                                attention_mask=m_b,
                                decoder_input_ids=dd,
                                use_cache=False,
                            ).logits
                            loss = F.cross_entropy(
                                logits.float().flatten(0, 1),
                                labels.flatten(),
                                ignore_index=-100,
                                label_smoothing=args.label_smoothing,
                            )
                        step_losses.append(float(loss.detach()))
                        (loss * (len(part) / len(window))).backward()

                    grad_norm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), args.max_grad_norm, error_if_nonfinite=True))
                    opt.step()
                    if ema_state is not None:
                        eff_decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
                        with torch.no_grad():
                            for n, p in params.items():
                                ema_state[n].mul_(eff_decay).add_(p.detach(), alpha=1.0 - eff_decay)
                    mean_loss = sum(step_losses) / len(step_losses)
                    train_logs.append({"step": step + 1, "loss": mean_loss, "lr": cur_lr, "grad_norm": grad_norm})

                    if step == 0 or (step + 1) % 100 == 0 or step + 1 == total_steps:
                        logger.log(f"  step {step + 1}/{total_steps} | loss={mean_loss:.4f} | lr={cur_lr:.2e} | grad={grad_norm:.3f} | t={time.monotonic() - t_train:.1f}s")

                    is_last = (step + 1 == total_steps)
                    do_mid_eval = args.eval_every_steps > 0 and ((step + 1) % args.eval_every_steps == 0 or (is_last and not args.sweep_decoding))
                    if do_mid_eval:
                        preds, ev_sec = generate_from_cached_encoder(
                            model, processor, val_feats_mid, val_masks_mid, val_sizes, device, torch.float32,
                            num_beams=args.num_beams, length_penalty=args.length_penalty,
                            no_repeat_ngram_size=args.no_repeat_ngram_size, max_new_tokens=args.max_new_tokens,
                            batch_size=args.eval_batch, frozen_encoder=frozen_encoder, allow_cast_model=False,
                        )
                        ev = evaluate_predictions(preds, val_refs, tw, tlast)
                        b_fmt = ev["formatted"]["bleu4"]
                        logger.log(
                            f"  --> VAL step {step + 1}: raw={ev['raw']['bleu4']:.4f} | fmt={b_fmt:.4f} "
                            f"(BP={ev['formatted']['bp']:.4f}, tok={ev['formatted']['mean_tokens']:.2f}, rep3={ev['repeated_trigrams']}) [{ev_sec:.1f}s]"
                        )
                        curve_rows.append({
                            "step": step + 1,
                            "train_loss_recent50": round(sum(x["loss"] for x in train_logs[-50:]) / len(train_logs[-50:]), 4),
                            "val_bleu4_raw": ev["raw"]["bleu4"],
                            "val_bleu4_fmt": b_fmt,
                            "bp": ev["formatted"]["bp"],
                            "mean_tokens": ev["formatted"]["mean_tokens"],
                            "rep3": ev["repeated_trigrams"],
                        })
                        if b_fmt > best_bleu:
                            best_bleu = b_fmt
                            best_step = step + 1
                            best_state = {n: p.detach().cpu().clone() for n, p in params.items()}
                        set_trainable_modules_mode(True)

                device_sync(device)
                train_seconds = time.monotonic() - t_train

                # Verify frozen weights untouched
                for n, orig in check_frozen.items():
                    assert torch.equal(model.get_parameter(n).detach().cpu(), orig), f"Frozen param mutated: {n}"

                # Save training logs
                with (args.out / "training.csv").open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["step", "loss", "lr", "grad_norm"])
                    w.writeheader()
                    w.writerows(train_logs)
                if curve_rows:
                    with (args.out / "curve.csv").open("w", encoding="utf-8", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
                        w.writeheader()
                        w.writerows(curve_rows)
                    if args.select_best and best_state is not None and best_step != total_steps:
                        logger.log(f"Restoring best checkpoint from step {best_step} (fmt BLEU-4={best_bleu:.4f})")
                        with torch.no_grad():
                            for n, tensor in best_state.items():
                                params[n].copy_(tensor.to(device=device, dtype=params[n].dtype))

                save_file(
                    {n: p.detach().cpu().contiguous() for n, p in params.items()},
                    args.out / "trainable_weights.safetensors",
                )
                if ema_state is not None:
                    save_file(
                        {n: t.detach().cpu().contiguous() for n, t in ema_state.items()},
                        args.out / "ema_weights.safetensors",
                    )
                training_summary = {
                    "caption_mode": args.caption_mode,
                    "epochs": args.epochs,
                    "total_steps": total_steps,
                    "effective_batch": args.effective_batch,
                    "microbatch": args.microbatch,
                    "lr": args.lr,
                    "warmup_ratio": args.warmup_ratio,
                    "label_smoothing": args.label_smoothing,
                    "weight_decay": args.weight_decay,
                    "ema_decay": args.ema_decay,
                    "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout} if args.train_scope == "decoder_lora" else None,
                    "seed": args.seed,
                    "trainable_params": trainable_count,
                    "total_params": total_count,
                    "train_cache_seconds": round(train_cache_sec, 2),
                    "train_seconds": round(train_seconds, 2),
                    "loss_first50": round(sum(x["loss"] for x in train_logs[:50]) / min(50, len(train_logs)), 4),
                    "loss_last50": round(sum(x["loss"] for x in train_logs[-50:]) / min(50, len(train_logs)), 4),
                    "grad_mean": round(sum(x["grad_norm"] for x in train_logs) / len(train_logs), 4),
                    "grad_max": round(max(x["grad_norm"] for x in train_logs), 4),
                    "best_step": best_step if curve_rows else total_steps,
                }

            # Decoding evaluation or sweep (evaluate raw weights; if EMA enabled, also evaluate EMA weights and keep best)
            def run_eval_or_sweep(tag: str):
                s_rows = []
                if args.sweep_decoding:
                    pairs_spec = [s.strip() for s in args.sweep_decoding.split(",") if s.strip()]
                    b_cfg, b_preds, b_ev = None, None, None
                    for spec in pairs_spec:
                        b_str, lp_str = spec.split(":")
                        nb, lp = int(b_str), float(lp_str)
                        preds, ev_sec = generate_from_cached_encoder(
                            model, processor, val_feats, val_masks, val_sizes, device, eval_dtype,
                            num_beams=nb, length_penalty=lp,
                            no_repeat_ngram_size=args.no_repeat_ngram_size, max_new_tokens=args.max_new_tokens,
                            batch_size=args.eval_batch, frozen_encoder=frozen_encoder, allow_cast_model=True,
                        )
                        ev = evaluate_predictions(preds, val_refs, tw, tlast)
                        row = {
                            "weight_variant": tag,
                            "num_beams": nb,
                            "length_penalty": lp,
                            "raw_bleu4": ev["raw"]["bleu4"],
                            "fmt_bleu4": ev["formatted"]["bleu4"],
                            "bp": ev["formatted"]["bp"],
                            "mean_tokens": ev["formatted"]["mean_tokens"],
                            "p1": ev["formatted"]["precisions"][0],
                            "p2": ev["formatted"]["precisions"][1],
                            "p3": ev["formatted"]["precisions"][2],
                            "p4": ev["formatted"]["precisions"][3],
                            "rep3": ev["repeated_trigrams"],
                            "trunc": ev["prefix_truncations"],
                            "eval_seconds": round(ev_sec, 1),
                        }
                        s_rows.append(row)
                        logger.log(
                            f"  SWEEP [{tag}] beam={nb} lp={lp:.1f}: raw={row['raw_bleu4']:.4f} | fmt={row['fmt_bleu4']:.4f} "
                            f"(BP={row['bp']:.4f}, tok={row['mean_tokens']:.2f}, rep3={row['rep3']}, trunc={row['trunc']}) [{ev_sec:.1f}s]"
                        )
                        if b_ev is None or row["fmt_bleu4"] > b_ev["formatted"]["bleu4"]:
                            b_ev, b_preds, b_cfg = ev, preds, {"num_beams": nb, "length_penalty": lp, "weight_variant": tag}
                    return b_preds, b_ev, b_cfg, s_rows
                else:
                    preds, ev_sec = generate_from_cached_encoder(
                        model, processor, val_feats, val_masks, val_sizes, device, eval_dtype,
                        num_beams=args.num_beams, length_penalty=args.length_penalty,
                        no_repeat_ngram_size=args.no_repeat_ngram_size, max_new_tokens=args.max_new_tokens,
                        batch_size=args.eval_batch, frozen_encoder=frozen_encoder, allow_cast_model=True,
                    )
                    ev = evaluate_predictions(preds, val_refs, tw, tlast)
                    cfg = {"num_beams": args.num_beams, "length_penalty": args.length_penalty, "weight_variant": tag}
                    logger.log(
                        f"FINAL VAL [{tag}] (beam={args.num_beams}, lp={args.length_penalty}): raw={ev['raw']['bleu4']:.4f} | "
                        f"fmt={ev['formatted']['bleu4']:.4f} (BP={ev['formatted']['bp']:.4f}, tok={ev['formatted']['mean_tokens']:.2f}, "
                        f"rep3={ev['repeated_trigrams']}, trunc={ev['prefix_truncations']}) [{ev_sec:.1f}s]"
                    )
                    return preds, ev, cfg, s_rows

            raw_backup = {n: p.detach().cpu().clone() for n, p in params.items()} if ema_state is not None else None
            final_preds, final_ev, final_decode, sweep_results = run_eval_or_sweep("raw")

            ema_ev = None
            if ema_state is not None:
                with torch.no_grad():
                    for n, tensor in ema_state.items():
                        params[n].copy_(tensor.to(device=device, dtype=params[n].dtype))
                ema_preds, ema_ev, ema_decode, ema_sweep = run_eval_or_sweep("ema")
                sweep_results.extend(ema_sweep)
                if ema_ev["formatted"]["bleu4"] > final_ev["formatted"]["bleu4"]:
                    final_preds, final_ev, final_decode = ema_preds, ema_ev, ema_decode
                else:
                    # Restore raw weights if raw won (important for --verify-direct / --save-test)
                    with torch.no_grad():
                        for n, tensor in raw_backup.items():
                            params[n].copy_(tensor.to(device=device, dtype=params[n].dtype))

            if sweep_results:
                with (args.out / "sweep.csv").open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(sweep_results[0].keys()))
                    w.writeheader()
                    w.writerows(sweep_results)

            # Save best validation predictions
            with (args.out / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image_id", "caption_raw", "caption_formatted"])
                for img_id, c in zip(val_ids, final_preds, strict=True):
                    w.writerow([img_id, c, format_caption(c, True, True)])

            # Optional direct uncached verification on validation set
            direct_check = None
            if args.verify_direct:
                dir_preds, dir_sec = generate_direct(
                    model, processor, archive, val_ids, "data/images", device, eval_dtype,
                    num_beams=final_decode["num_beams"], length_penalty=final_decode["length_penalty"],
                    no_repeat_ngram_size=args.no_repeat_ngram_size, max_new_tokens=args.max_new_tokens,
                    batch_size=args.eval_batch,
                )
                exact = sum(a == b for a, b in zip(final_preds, dir_preds))
                dir_ev = evaluate_predictions(dir_preds, val_refs, tw, tlast)
                direct_check = {
                    "exact_matches_vs_cached": exact,
                    "direct_fmt_bleu4": dir_ev["formatted"]["bleu4"],
                    "direct_seconds": round(dir_sec, 1),
                }
                logger.log(f"DIRECT VERIFY: {exact}/500 exact match | direct fmt BLEU-4={dir_ev['formatted']['bleu4']:.4f} [{dir_sec:.1f}s]")

            # Optional full uncached test submission generation
            test_audit = None
            if args.save_test:
                sample_ids = [i for i, _ in read_table(archive, "sample_submission.csv", ["image_id", "caption"])]
                assert sample_ids == test_ids and len(sample_ids) == 500 and set(sample_ids) == jpg_names(archive, "test/images")
                test_preds, test_sec = generate_direct(
                    model, processor, archive, sample_ids, "test/images", device, eval_dtype,
                    num_beams=final_decode["num_beams"], length_penalty=final_decode["length_penalty"],
                    no_repeat_ngram_size=args.no_repeat_ngram_size, max_new_tokens=args.max_new_tokens,
                    batch_size=args.eval_batch,
                )
                test_fmt = [format_caption(c, True, True) for c in test_preds]
                with (args.out / "submission.csv").open("w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["image_id", "caption"])
                    w.writerows(zip(sample_ids, test_fmt, strict=True))
                test_audit = {
                    "rows": len(test_fmt),
                    "repeated_trigrams": sum(has_repeated_word_trigram(c) for c in test_fmt),
                    "adjacent_repeats": sum(has_adjacent_repeat(c) for c in test_fmt),
                    "prefix_truncations": count_prefix_truncations(test_fmt, tw, tlast),
                    "seconds": round(test_sec, 1),
                }
                logger.log(f"TEST SUBMISSION SAVED: {test_audit}")

        report = {
            "checkpoint": CHECKPOINT_ID,
            "split_sha256": split_sha,
            "device": device,
            "device_name": device_name(device),
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "train_scope": args.train_scope,
            "decode": {
                "task": TASK_PROMPT,
                **final_decode,
                "no_repeat_ngram_size": args.no_repeat_ngram_size,
                "max_new_tokens": args.max_new_tokens,
            },
            "training": training_summary,
            "validation": final_ev,
            "sweep": sweep_results if sweep_results else None,
            "direct_verification": direct_check,
            "test_audit": test_audit,
        }
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        logger.log("Experiment complete!")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
