"""Evaluate fixed BLIP validation images without changing the training model or its optimizer."""

import csv
import json
import os
from copy import deepcopy
from zipfile import ZipFile

import torch
from sacrebleu.metrics import BLEU

from blip_baseline import MAX_NEW_TOKENS, generate_captions


def has_repeated_fourgram(caption):
    words = caption.split()
    phrases = list(zip(words, words[1:], words[2:], words[3:]))
    return len(set(phrases)) < len(phrases)


class StepValidation:
    def __init__(self, out, archive_path, model, processor, val_ids, references, signature):
        self.out = out
        self.archive_path = archive_path
        # The optimizer retains FP32 training weights; only this inference copy uses FP16.
        self.model = deepcopy(model).requires_grad_(False).eval().half()
        self.processor = processor
        self.ids = val_ids
        self.references = references
        self.signature = signature
        self.bleu = BLEU(tokenize="13a", smooth_method="exp")
        self.predictions = {}
        self.rows = []
        self.prior_run = None

    def reuse_validation(self, path, revision, learning_rate):
        """Reuse saved evaluations after the replay reproduces each checkpoint exactly."""
        meta = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        same_config = (
            meta["revision"] == revision and meta["bleu_signature"] == self.signature
            and meta["learning_rate"] == learning_rate and meta["num_beams"] == 3
            and meta["length_penalty"] == 0.0 and meta["max_new_tokens"] == MAX_NEW_TOKENS
        )
        if not same_config:
            raise ValueError("Prior run uses a different model, training rate, scoring or decoding configuration.")
        with (path / "curve.csv").open(newline="", encoding="utf-8") as f:
            self.prior_rows = {int(row["step"]): row for row in csv.DictReader(f)}
        with (path / "validation_comparison.csv").open(newline="", encoding="utf-8") as f:
            self.prior_captions = list(csv.DictReader(f))
        if [row["image_id"] for row in self.prior_captions] != self.ids:
            raise ValueError("Prior validation image IDs or order differ.")
        self.prior_run = path

    def reuse_step(self, step, loss, blocks):
        row = self.prior_rows[step]
        old_loss = float(row["train_loss"]) if row["train_loss"] else None
        if old_loss != loss:
            raise ValueError(f"Training loss changed at replay step {step}: {old_loss} vs {loss}")
        source = self.prior_run / f"step_{step}" / "decoder_last2.pt"
        saved = torch.load(source, map_location="cpu", weights_only=True)
        live = blocks.state_dict()
        if live.keys() != saved.keys() or any(not torch.equal(saved[k], v.cpu()) for k, v in live.items()):
            raise ValueError(f"Weight mismatch at replay step {step}")
        folder = self.out / f"step_{step}"
        folder.mkdir()
        os.link(source, folder / "decoder_last2.pt")
        self.rows.append({
            "step": step, "train_loss": loss, "bleu_4": float(row["bleu_4"]),
            "mean_caption_tokens": float(row["mean_caption_tokens"]),
            "repeated_captions": int(row["repeated_captions"]),
        })
        self.predictions[step] = [r[f"caption_step_{step}"] for r in self.prior_captions]
        print(f"Replayed step {step}: loss and all {len(saved)} tensors matched.", flush=True)

    def record(self, step, train_loss, trained_blocks):
        if self.prior_run and step in self.prior_rows:
            self.reuse_step(step, train_loss, trained_blocks)
            self.write_curves()
            return
        weights = trained_blocks.state_dict()
        self.model.text_decoder.bert.encoder.layer[-2:].load_state_dict(weights, strict=True)
        with ZipFile(self.archive_path) as archive:
            captions = generate_captions(
                archive, "data/images", self.ids, self.model, self.processor,
                batch_size=2, num_beams=3, length_penalty=0.0,
            )
        score = self.bleu.corpus_score(captions, self.references)
        if str(self.bleu.get_signature()) != self.signature:
            raise ValueError("Validation BLEU signature differs from the baseline.")
        row = {
            "step": step,
            "train_loss": train_loss,
            "bleu_4": score.score,
            "mean_caption_tokens": score.sys_len / len(self.ids),
            "repeated_captions": sum(has_repeated_fourgram(caption) for caption in captions),
        }
        folder = self.out / f"step_{step}"
        folder.mkdir()
        torch.save({k: v.cpu() for k, v in weights.items()}, folder / "decoder_last2.pt")
        self.rows.append(row)
        self.predictions[step] = captions
        self.write_curves()
        print(f"Validation step {step}: {row}", flush=True)

    def write_curves(self):
        with (self.out / "curve.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        with (self.out / "validation_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_id", *(f"caption_step_{s}" for s in self.predictions)])
            writer.writerows(zip(self.ids, *self.predictions.values(), strict=True))
