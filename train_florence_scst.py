"""Self-Critical Sequence Training (SCST) for Florence-2 single-model BLEU alignment (MPS/CUDA)."""

import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from zipfile import ZipFile

import torch
import torch.nn.functional as F
import transformers
from sacrebleu.metrics import BLEU
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor, Florence2ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.florence2.modeling_florence2 import shift_tokens_right

from blip_baseline import BASELINE, read_inputs
from fixed_caption import ARCHIVE, read_table
from train_florence_exp import (
    CHECKPOINT_ID,
    EXPECTED_SIG,
    EXPECTED_SPLIT_SHA,
    TASK_PROMPT,
    TeeLogger,
    build_train_vocab,
    device_name,
    device_sync,
    evaluate_predictions,
    generate_direct,
    generate_from_cached_encoder,
    get_or_build_feature_cache,
    has_adjacent_repeat,
    has_repeated_word_trigram,
    normalize_target_caption,
    resolve_device,
    seed_everything,
    select_trainable_params,
)
from validate_output_format import format_caption


def compute_caption_reward(
    cap: str,
    refs: list[str],
    sbleu: BLEU,
) -> float:
    """Train-only sentence-BLEU reward in [0, 1] with anti-reward-hacking fluency guards."""
    text = cap.strip()
    if not text:
        return -0.25
    score = sbleu.sentence_score(text, refs).score / 100.0
    words = text.split()
    # Penalize degeneration, premature truncation, or dropped terminal punctuation
    if has_repeated_word_trigram(text) or has_adjacent_repeat(text):
        score -= 0.25
    if len(words) < 4 or not text.endswith((".", "!", "?")):
        score -= 0.20
    return score


def sequence_token_logprobs(
    model: Florence2ForConditionalGeneration,
    feats: torch.Tensor,
    masks: torch.Tensor,
    seqs: torch.Tensor,
    pad_id: int,
):
    """Recompute per-token log-probabilities and full log-probs for generated sequences."""
    dec_in = seqs[:, :-1]
    tgt = seqs[:, 1:]
    logits = model(
        encoder_outputs=BaseModelOutput(last_hidden_state=feats),
        attention_mask=masks,
        decoder_input_ids=dec_in,
        use_cache=False,
    ).logits
    log_probs = F.log_softmax(logits.float(), dim=-1)
    tok_logp = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    # Step 0 predicts forced BOS token (0); mask step 0 and all pad positions
    valid_mask = tgt != pad_id
    valid_mask[:, 0] = False
    return tok_logp, log_probs, valid_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(".cache/florence-2-base-ft"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/florence_feats"))
    parser.add_argument("--init-weights", type=Path, required=True, help="Initial MLE trainable_weights.safetensors")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--train-scope", default="decoder_last2", choices=["decoder_last2", "decoder_last4", "decoder_all6"])
    parser.add_argument("--epochs", type=float, default=2.0, help="Passes over the 2,000 unique training images")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-samples", type=int, default=2, help="Stochastic rollouts per image")
    parser.add_argument("--baseline-mode", default="greedy", choices=["greedy", "rloo"], help="SCST greedy baseline or zero-mean RLOO/GRPO group baseline")
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--ce-weight", type=float, default=0.05, help="CE anchor weight on train captions to preserve fluency")
    parser.add_argument("--kl-beta", type=float, default=0.02, help="KL penalty weight against frozen initial MLE policy")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every-steps", type=int, default=50)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--sweep-decoding", type=str, default="3:1.0,3:0.8,4:0.6")
    parser.add_argument("--verify-direct", action="store_true")
    parser.add_argument("--save-test", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")

    split_path = BASELINE / "split.csv"
    split_sha = hashlib.sha256(split_path.read_bytes()).hexdigest()
    assert split_sha == EXPECTED_SPLIT_SHA

    args.out.mkdir(parents=True)
    logger = TeeLogger(args.out / "train.log")
    try:
        device = resolve_device(args.device)
        seed_everything(args.seed, device)
        logger.log(f"SCST Device={device} ({device_name(device)}) | torch={torch.__version__} | transformers={transformers.__version__}")
        logger.log(f"Args: { {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()} }")

        processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
        model, info = Florence2ForConditionalGeneration.from_pretrained(
            args.model_dir, local_files_only=True, dtype=torch.float32, output_loading_info=True
        )
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            assert not info.get(k), (k, info[k])
        model.eval().to(device)

        params = select_trainable_params(model, args.train_scope)
        init_w = load_file(args.init_weights)
        assert set(init_w.keys()) == set(params.keys()), "Init weights mismatch train_scope"
        with torch.no_grad():
            for n, t in init_w.items():
                params[n].copy_(t.to(device=device, dtype=params[n].dtype))
        trainable_count = sum(p.numel() for p in params.values())
        logger.log(f"Loaded MLE init weights from {args.init_weights} ({trainable_count:,} trainable params)")

        # Reference copy of decoder only needed when kl_beta > 0: keep initial trainable weights on CPU/device
        ref_model = None
        if args.kl_beta > 0:
            ref_model = Florence2ForConditionalGeneration.from_pretrained(
                args.model_dir, local_files_only=True, dtype=torch.float32
            ).eval().to(device)
            ref_params = select_trainable_params(ref_model, args.train_scope)
            with torch.no_grad():
                for n, t in init_w.items():
                    ref_params[n].copy_(t.to(device=device, dtype=ref_params[n].dtype))
            for p in ref_model.parameters():
                p.requires_grad_(False)
            logger.log(f"Prepared frozen MLE reference policy for KL anchor (beta={args.kl_beta})")

        # Snapshot frozen parameters to assert zero mutation
        frozen_names = [n for n, _ in model.named_parameters() if n not in params]
        check_frozen = {n: model.get_parameter(n).detach().cpu().clone() for n in (frozen_names[0], frozen_names[-1])}

        with ZipFile(ARCHIVE) as archive:
            val_ids, val_refs, test_ids = read_inputs(archive)
            with split_path.open(encoding="utf-8", newline="") as f:
                train_ids = [r["image_id"] for r in csv.DictReader(f) if r["split"] == "train"]
            assert len(train_ids) == len(set(train_ids)) == 2000
            train_set = set(train_ids)
            assert not (set(val_ids) & train_set) and not (set(test_ids) & train_set)
            tw, tlast = build_train_vocab(archive, train_set)

            # Build train-only 5-reference list per image (strictly zero val references!)
            id_index = {img: idx for idx, img in enumerate(train_ids)}
            train_refs_by_idx = [[] for _ in range(len(train_ids))]
            train_targets_by_idx = [[] for _ in range(len(train_ids))]
            for img, cap in read_table(archive, "data/captions.txt", ["image", "caption"]):
                if img in train_set:
                    idx = id_index[img]
                    train_refs_by_idx[idx].append(cap.strip())
                    train_targets_by_idx[idx].append(normalize_target_caption(cap))
            assert all(len(v) == 5 for v in train_refs_by_idx)

            eval_dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
            train_feats, train_masks, train_sizes, _ = get_or_build_feature_cache(
                args.cache_dir / "train_encoder_fp32.pt",
                model, processor, archive, train_ids, device, torch.float32, "encoder", logger,
            )
            val_feats_f32, val_masks_f32, val_sizes, _ = get_or_build_feature_cache(
                args.cache_dir / "val_encoder_fp32.pt",
                model, processor, archive, val_ids, device, torch.float32, "encoder", logger,
            )
            val_feats_eval, val_masks_eval, _, _ = get_or_build_feature_cache(
                args.cache_dir / f"val_encoder_{'fp16' if eval_dtype == torch.float16 else 'fp32'}.pt",
                model, processor, archive, val_ids, device, eval_dtype, "encoder", logger,
            )

            # Baseline step-0 val check in pure FP32
            preds0, _ = generate_from_cached_encoder(
                model, processor, val_feats_f32, val_masks_f32, val_sizes, device, torch.float32,
                num_beams=3, length_penalty=1.0, no_repeat_ngram_size=0, max_new_tokens=32,
                batch_size=args.eval_batch, frozen_encoder=True, allow_cast_model=False,
            )
            ev0 = evaluate_predictions(preds0, val_refs, tw, tlast)
            logger.log(
                f"STEP 0 INIT VAL (FP32 3:1.0): fmt={ev0['formatted']['bleu4']:.4f} "
                f"(BP={ev0['formatted']['bp']:.4f}, tok={ev0['formatted']['mean_tokens']:.2f}, rep3={ev0['repeated_trigrams']})"
            )

            for n, p in model.named_parameters():
                p.requires_grad_(n in params)
            opt = torch.optim.AdamW(list(params.values()), lr=args.lr, weight_decay=args.weight_decay)

            def set_train_mode(on: bool):
                model.eval()
                if on:
                    for n in params:
                        parts = n.split(".")
                        layer_idx = int(parts[parts.index("layers") + 1])
                        model.model.language_model.decoder.layers[layer_idx].train()

            # Build image index schedule over args.epochs
            rng = random.Random(args.seed)
            n_full = math.ceil(args.epochs)
            img_order = []
            for _ in range(n_full):
                ep_idx = list(range(len(train_ids)))
                rng.shuffle(ep_idx)
                img_order.extend(ep_idx)
            img_order = img_order[: round(len(train_ids) * args.epochs)]
            total_steps = math.ceil(len(img_order) / args.batch_size)
            warm_steps = max(1, round(total_steps * args.warmup_ratio))
            logger.log(f"SCST schedule: {len(img_order)} train images ({args.epochs} ep) -> {total_steps} steps (warmup={warm_steps}, K={args.num_samples})")

            sbleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=True)
            pad_id = model.config.text_config.pad_token_id
            dec_start_id = model.config.text_config.decoder_start_token_id

            train_logs = []
            curve_rows = [
                {
                    "step": 0,
                    "mean_greedy_reward": None,
                    "mean_sample_reward": None,
                    "val_bleu4_fmt": ev0["formatted"]["bleu4"],
                    "bp": ev0["formatted"]["bp"],
                    "mean_tokens": ev0["formatted"]["mean_tokens"],
                    "rep3": ev0["repeated_trigrams"],
                }
            ]
            t_start = time.monotonic()

            for step in range(total_steps):
                if step < warm_steps:
                    factor = (step + 1) / warm_steps
                else:
                    factor = 0.5 * (1.0 + math.cos(math.pi * (step - warm_steps) / max(1, total_steps - warm_steps)))
                cur_lr = args.lr * factor
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                batch_idx = img_order[step * args.batch_size : (step + 1) * args.batch_size]
                bsz = len(batch_idx)
                f_b = train_feats[batch_idx].to(device=device)
                m_b = train_masks[batch_idx].to(device=device)
                sz_b = [train_sizes[i] for i in batch_idx]

                # 1. Rollouts under eval mode (deterministic greedy monitor + K stochastic samples)
                model.eval()
                with torch.no_grad():
                    g_seqs = model.generate(
                        encoder_outputs=BaseModelOutput(last_hidden_state=f_b),
                        attention_mask=m_b,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=32,
                    )
                    g_txt = [
                        processor.post_process_generation(c, task=TASK_PROMPT, image_size=sz)[TASK_PROMPT].strip()
                        for c, sz in zip(processor.batch_decode(g_seqs, skip_special_tokens=True), sz_b, strict=True)
                    ]
                    g_rewards = [compute_caption_reward(c, train_refs_by_idx[i], sbleu) for c, i in zip(g_txt, batch_idx, strict=True)]

                    s_seqs_list = []
                    s_rew_matrix = []  # shape [K][B]
                    s_rewards_all = []
                    for _ in range(args.num_samples):
                        s_seqs = model.generate(
                            encoder_outputs=BaseModelOutput(last_hidden_state=f_b),
                            attention_mask=m_b,
                            do_sample=True,
                            num_beams=1,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            max_new_tokens=32,
                        )
                        s_txt = [
                            processor.post_process_generation(c, task=TASK_PROMPT, image_size=sz)[TASK_PROMPT].strip()
                            for c, sz in zip(processor.batch_decode(s_seqs, skip_special_tokens=True), sz_b, strict=True)
                        ]
                        s_rew = [compute_caption_reward(c, train_refs_by_idx[i], sbleu) for c, i in zip(s_txt, batch_idx, strict=True)]
                        s_rewards_all.extend(s_rew)
                        s_seqs_list.append(s_seqs)
                        s_rew_matrix.append(s_rew)

                    adv_list = []
                    if args.baseline_mode == "rloo" and args.num_samples >= 2:
                        # Strictly zero-mean leave-one-out group baseline (RLOO / GRPO): eliminates negative-advantage drift
                        K = args.num_samples
                        for k in range(K):
                            adv = []
                            for b_i in range(bsz):
                                others_mean = sum(s_rew_matrix[j][b_i] for j in range(K) if j != k) / (K - 1)
                                adv.append(max(-0.5, min(0.5, s_rew_matrix[k][b_i] - others_mean)))
                            adv_list.append(torch.tensor(adv, dtype=torch.float32, device=device))
                    else:
                        for k in range(args.num_samples):
                            adv = [max(-0.5, min(0.5, sr - gr)) for sr, gr in zip(s_rew_matrix[k], g_rewards, strict=True)]
                            adv_list.append(torch.tensor(adv, dtype=torch.float32, device=device))

                # 2. Policy gradient + KL anchor + CE anchor
                set_train_mode(True)
                opt.zero_grad(set_to_none=True)

                scst_loss_val = 0.0
                kl_loss_val = 0.0
                for s_seqs, adv_t in zip(s_seqs_list, adv_list, strict=True):
                    tok_logp, log_probs, valid_mask = sequence_token_logprobs(model, f_b, m_b, s_seqs, pad_id)
                    tok_counts = valid_mask.sum(dim=1).clamp(min=1).float()
                    seq_mean_logp = (tok_logp * valid_mask).sum(dim=1) / tok_counts
                    pg_loss = -(adv_t * seq_mean_logp).mean() / args.num_samples

                    if ref_model is not None and args.kl_beta > 0:
                        with torch.no_grad():
                            ref_tok_logp, _, _ = sequence_token_logprobs(ref_model, f_b, m_b, s_seqs, pad_id)
                        # Token-level reverse KL surrogate on sampled tokens: E[log pi_theta - log pi_ref]
                        # Plus unbiased Schulman k3 estimator: exp(ref - cur) - (ref - cur) - 1 >= 0
                        log_ratio = ref_tok_logp - tok_logp
                        kl_tok = (torch.exp(log_ratio.clamp(-10.0, 10.0)) - log_ratio - 1.0) * valid_mask
                        kl_pen = (kl_tok.sum(dim=1) / tok_counts).mean() / args.num_samples
                    else:
                        kl_pen = torch.tensor(0.0, device=device)

                    total_k = pg_loss + args.kl_beta * kl_pen
                    total_k.backward()
                    scst_loss_val += float(pg_loss.detach())
                    kl_loss_val += float(kl_pen.detach())

                ce_loss_val = 0.0
                if args.ce_weight > 0:
                    ce_caps = [rng.choice(train_targets_by_idx[i]) for i in batch_idx]
                    tok = processor.tokenizer(ce_caps, padding=True, truncation=True, max_length=32, return_tensors="pt")
                    labels = tok.input_ids.masked_fill(tok.attention_mask == 0, -100).to(device)
                    dd = shift_tokens_right(labels, pad_id, dec_start_id)
                    ce_logits = model(
                        encoder_outputs=BaseModelOutput(last_hidden_state=f_b),
                        attention_mask=m_b,
                        decoder_input_ids=dd,
                        use_cache=False,
                    ).logits
                    ce_loss = F.cross_entropy(
                        ce_logits.float().flatten(0, 1),
                        labels.flatten(),
                        ignore_index=-100,
                        label_smoothing=0.1,
                    )
                    (args.ce_weight * ce_loss).backward()
                    ce_loss_val = float(ce_loss.detach())

                grad_norm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), args.max_grad_norm, error_if_nonfinite=True))
                opt.step()

                mean_gr = sum(g_rewards) / len(g_rewards)
                mean_sr = sum(s_rewards_all) / len(s_rewards_all)
                mean_adv = mean_sr - mean_gr
                train_logs.append({
                    "step": step + 1,
                    "lr": cur_lr,
                    "greedy_reward": round(mean_gr, 4),
                    "sample_reward": round(mean_sr, 4),
                    "mean_adv": round(mean_adv, 4),
                    "scst_loss": round(scst_loss_val, 5),
                    "kl": round(kl_loss_val, 5),
                    "ce_loss": round(ce_loss_val, 4),
                    "grad_norm": round(grad_norm, 4),
                })

                if step == 0 or (step + 1) % 25 == 0 or step + 1 == total_steps:
                    recent = train_logs[-25:]
                    avg_gr = sum(x["greedy_reward"] for x in recent) / len(recent)
                    avg_sr = sum(x["sample_reward"] for x in recent) / len(recent)
                    avg_kl = sum(x["kl"] for x in recent) / len(recent)
                    logger.log(
                        f"  step {step + 1}/{total_steps} | gRew={avg_gr:.4f} sRew={avg_sr:.4f} | "
                        f"kl={avg_kl:.4f} ce={ce_loss_val:.3f} | grad={grad_norm:.3f} | lr={cur_lr:.2e} | t={time.monotonic() - t_start:.1f}s"
                    )

                if args.eval_every_steps > 0 and (step + 1) % args.eval_every_steps == 0 and (step + 1) < total_steps:
                    preds_m, ev_sec = generate_from_cached_encoder(
                        model, processor, val_feats_f32, val_masks_f32, val_sizes, device, torch.float32,
                        num_beams=3, length_penalty=1.0, no_repeat_ngram_size=0, max_new_tokens=32,
                        batch_size=args.eval_batch, frozen_encoder=True, allow_cast_model=False,
                    )
                    evm = evaluate_predictions(preds_m, val_refs, tw, tlast)
                    logger.log(
                        f"  --> VAL step {step + 1} (FP32 3:1.0): fmt={evm['formatted']['bleu4']:.4f} "
                        f"(BP={evm['formatted']['bp']:.4f}, tok={evm['formatted']['mean_tokens']:.2f}, "
                        f"rep3={evm['repeated_trigrams']}, adj={evm['adjacent_repeats']}, trunc={evm['prefix_truncations']}) [{ev_sec:.1f}s]"
                    )
                    logger.log(f"      samples: [0] {preds_m[0]} | [1] {preds_m[1]} | [2] {preds_m[2]}")
                    curve_rows.append({
                        "step": step + 1,
                        "mean_greedy_reward": round(sum(x["greedy_reward"] for x in train_logs[-50:]) / len(train_logs[-50:]), 4),
                        "mean_sample_reward": round(sum(x["sample_reward"] for x in train_logs[-50:]) / len(train_logs[-50:]), 4),
                        "val_bleu4_fmt": evm["formatted"]["bleu4"],
                        "bp": evm["formatted"]["bp"],
                        "mean_tokens": evm["formatted"]["mean_tokens"],
                        "rep3": evm["repeated_trigrams"],
                    })

            device_sync(device)
            train_seconds = time.monotonic() - t_start

            for n, orig in check_frozen.items():
                assert torch.equal(model.get_parameter(n).detach().cpu(), orig), f"Frozen param mutated: {n}"

            # Save FP32 trainable weights BEFORE post-training FP16 eval
            save_file(
                {n: p.detach().cpu().contiguous() for n, p in params.items()},
                args.out / "trainable_weights.safetensors",
            )
            with (args.out / "training.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(train_logs[0].keys()))
                w.writeheader()
                w.writerows(train_logs)

            # Final evaluation sweep on fixed decodings
            sweep_results = []
            best_preds, best_ev, best_cfg = None, None, None
            for spec in [s.strip() for s in args.sweep_decoding.split(",") if s.strip()]:
                b_str, lp_str = spec.split(":")
                nb, lp = int(b_str), float(lp_str)
                preds, ev_sec = generate_from_cached_encoder(
                    model, processor, val_feats_eval, val_masks_eval, val_sizes, device, eval_dtype,
                    num_beams=nb, length_penalty=lp, no_repeat_ngram_size=0, max_new_tokens=32,
                    batch_size=args.eval_batch, frozen_encoder=True, allow_cast_model=True,
                )
                ev = evaluate_predictions(preds, val_refs, tw, tlast)
                row = {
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
                    "adj": ev["adjacent_repeats"],
                    "trunc": ev["prefix_truncations"],
                    "eval_seconds": round(ev_sec, 1),
                }
                sweep_results.append(row)
                logger.log(
                    f"  FINAL SWEEP beam={nb} lp={lp:.1f}: fmt={row['fmt_bleu4']:.4f} "
                    f"(BP={row['bp']:.4f}, tok={row['mean_tokens']:.2f}, rep3={row['rep3']}, adj={row['adj']}, trunc={row['trunc']}) [{ev_sec:.1f}s]"
                )
                if nb == 3 and abs(lp - 1.0) < 1e-6:
                    curve_rows.append({
                        "step": total_steps,
                        "mean_greedy_reward": round(sum(x["greedy_reward"] for x in train_logs[-50:]) / len(train_logs[-50:]), 4),
                        "mean_sample_reward": round(sum(x["sample_reward"] for x in train_logs[-50:]) / len(train_logs[-50:]), 4),
                        "val_bleu4_fmt": ev["formatted"]["bleu4"],
                        "bp": ev["formatted"]["bp"],
                        "mean_tokens": ev["formatted"]["mean_tokens"],
                        "rep3": ev["repeated_trigrams"],
                    })
                if best_ev is None or row["fmt_bleu4"] > best_ev["formatted"]["bleu4"]:
                    best_ev, best_preds, best_cfg = ev, preds, {"num_beams": nb, "length_penalty": lp}

            with (args.out / "curve.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
                w.writeheader()
                w.writerows(curve_rows)
            with (args.out / "sweep.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(sweep_results[0].keys()))
                w.writeheader()
                w.writerows(sweep_results)
            with (args.out / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image_id", "caption_raw", "caption_formatted"])
                for img_id, c in zip(val_ids, best_preds, strict=True):
                    w.writerow([img_id, c, format_caption(c, True, True)])

            logger.log("Sample final val captions (first 5):")
            for k in range(5):
                logger.log(f"  [{val_ids[k]}] {best_preds[k]}")

            direct_check = None
            if args.verify_direct:
                dir_preds, dir_sec = generate_direct(
                    model, processor, archive, val_ids, "data/images", device, eval_dtype,
                    num_beams=best_cfg["num_beams"], length_penalty=best_cfg["length_penalty"],
                    no_repeat_ngram_size=0, max_new_tokens=32, batch_size=args.eval_batch,
                )
                exact = sum(a == b for a, b in zip(best_preds, dir_preds))
                dir_ev = evaluate_predictions(dir_preds, val_refs, tw, tlast)
                direct_check = {
                    "exact_matches_vs_cached": exact,
                    "direct_fmt_bleu4": dir_ev["formatted"]["bleu4"],
                    "direct_seconds": round(dir_sec, 1),
                }
                logger.log(f"DIRECT VERIFY: {exact}/500 exact match | direct fmt BLEU-4={dir_ev['formatted']['bleu4']:.4f} [{dir_sec:.1f}s]")

            report = {
                "checkpoint": CHECKPOINT_ID,
                "init_weights": str(args.init_weights),
                "split_sha256": split_sha,
                "device": device,
                "device_name": device_name(device),
                "pytorch": torch.__version__,
                "transformers": transformers.__version__,
                "train_scope": args.train_scope,
                "scst_config": {
                    "baseline_mode": args.baseline_mode,
                    "epochs": args.epochs,
                    "total_steps": total_steps,
                    "batch_size": args.batch_size,
                    "num_samples": args.num_samples,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "lr": args.lr,
                    "ce_weight": args.ce_weight,
                    "kl_beta": args.kl_beta,
                    "seed": args.seed,
                    "train_seconds": round(train_seconds, 1),
                    "greedy_reward_first25": round(sum(x["greedy_reward"] for x in train_logs[:25]) / min(25, len(train_logs)), 4),
                    "greedy_reward_last25": round(sum(x["greedy_reward"] for x in train_logs[-25:]) / min(25, len(train_logs)), 4),
                },
                "decode": {"task": TASK_PROMPT, **best_cfg},
                "init_val_fp32_3_10": ev0,
                "validation": best_ev,
                "sweep": sweep_results,
                "direct_verification": direct_check,
            }
            (args.out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            logger.log("SCST experiment complete!")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
