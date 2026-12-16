"""Classic Show, Attend and Tell (ResNet50 7x7 grid + Bahdanau Spatial Attention + LSTM) trained from scratch."""

import argparse
import csv
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sacrebleu.metrics import BLEU
from torchvision import models, transforms

from blip_baseline import read_inputs, write_predictions
from fixed_caption import ARCHIVE, ROOT, SEED, read_table
from validate_output_format import format_caption

PAD_IDX = 0
BOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TeeStream:
    """Mirror stdout to a timestamped train.log inside the run directory."""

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
                self.file.write(datetime.now().strftime("[%Y-%m-%d %H:%M:%S] ") + part)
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


def tokenize_caption(text: str) -> list[str]:
    """Simple lowercase English word tokenizer for train-only vocabulary."""
    text = text.strip().lower()
    if text.endswith(" ."):
        text = text[:-2]
    text = re.sub(r"[.!?]+$", "", text)
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text)


def build_train_vocab(train_captions: dict[str, list[str]], min_freq: int = 2):
    """Build vocabulary strictly from the 2,000 training images (zero validation leakage)."""
    counter = Counter()
    for caps in train_captions.values():
        for cap in caps:
            counter.update(tokenize_caption(cap))
    itos = list(SPECIAL_TOKENS)
    for word, freq in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])):
        if freq >= min_freq:
            itos.append(word)
    stoi = {w: i for i, w in enumerate(itos)}
    return stoi, itos, len(counter)


class BahdanauAttention(nn.Module):
    """Additive spatial attention over 49 (7x7) CNN grid features."""

    def __init__(self, encoder_dim: int, decoder_dim: int, attention_dim: int):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)

    def forward(self, encoder_out: torch.Tensor, decoder_hidden: torch.Tensor):
        # encoder_out: (B, 49, encoder_dim), decoder_hidden: (B, decoder_dim)
        att1 = self.encoder_att(encoder_out)
        att2 = self.decoder_att(decoder_hidden).unsqueeze(1)
        scores = self.full_att(torch.tanh(att1 + att2)).squeeze(-1)  # (B, 49)
        alpha = F.softmax(scores, dim=1)
        context = (encoder_out * alpha.unsqueeze(-1)).sum(dim=1)  # (B, encoder_dim)
        return context, alpha


class ShowAttendTellDecoder(nn.Module):
    """Xu et al. (2015) Soft-Attention LSTM caption decoder."""

    def __init__(
        self,
        vocab_size: int,
        encoder_dim: int = 2048,
        embed_dim: int = 256,
        decoder_dim: int = 512,
        attention_dim: int = 256,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim

        self.enc_proj = nn.Sequential(
            nn.Linear(encoder_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        proj_dim = 512
        self.attention = BahdanauAttention(proj_dim, decoder_dim, attention_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.dropout = nn.Dropout(dropout)
        self.decode_step = nn.LSTMCell(embed_dim + proj_dim, decoder_dim)
        self.init_h = nn.Linear(proj_dim, decoder_dim)
        self.init_c = nn.Linear(proj_dim, decoder_dim)
        self.f_beta = nn.Linear(decoder_dim, proj_dim)
        self.fc = nn.Linear(decoder_dim, vocab_size)

    def init_hidden_state(self, enc_proj: torch.Tensor):
        mean_enc = enc_proj.mean(dim=1)
        h = torch.tanh(self.init_h(mean_enc))
        c = torch.tanh(self.init_c(mean_enc))
        return h, c

    def forward(self, encoder_out: torch.Tensor, captions: torch.Tensor):
        """Teacher-forcing forward pass over (B, L) token sequences starting with <bos>."""
        bsz, seq_len = captions.shape
        enc_proj = self.enc_proj(encoder_out)  # (B, 49, 512)
        h, c = self.init_hidden_state(enc_proj)
        embeddings = self.dropout(self.embedding(captions))  # (B, L, embed_dim)

        num_steps = seq_len - 1
        logits_all = torch.zeros(bsz, num_steps, self.vocab_size, device=encoder_out.device)
        alphas_all = torch.zeros(bsz, num_steps, enc_proj.size(1), device=encoder_out.device)

        for t in range(num_steps):
            context, alpha = self.attention(enc_proj, h)
            gate = torch.sigmoid(self.f_beta(h))
            gated_context = gate * context
            lstm_in = torch.cat([embeddings[:, t, :], gated_context], dim=1)
            h, c = self.decode_step(lstm_in, (h, c))
            logits_all[:, t, :] = self.fc(self.dropout(h))
            alphas_all[:, t, :] = alpha

        return logits_all, alphas_all

    @torch.inference_mode()
    def beam_search_single(
        self,
        encoder_feat: torch.Tensor,
        *,
        beam_size: int = 4,
        max_len: int = 24,
        length_penalty: float = 0.6,
        forbid_repeat_trigram: bool = True,
    ):
        """Autoregressive beam search for one image returning (token_ids, attention_maps)."""
        self.eval()
        enc_proj = self.enc_proj(encoder_feat.unsqueeze(0))  # (1, 49, 512)
        h0, c0 = self.init_hidden_state(enc_proj)

        # Each beam: (log_prob_sum, token_ids, alphas_list, h, c)
        beams = [(0.0, [BOS_IDX], [], h0, c0)]
        completed = []

        for _ in range(max_len):
            candidates = []
            for score, seq, alphas, h, c in beams:
                last_tok = seq[-1]
                if last_tok == EOS_IDX:
                    completed.append((score, seq, alphas))
                    continue
                emb = self.embedding(torch.tensor([last_tok], device=enc_proj.device))
                context, alpha = self.attention(enc_proj, h)
                gate = torch.sigmoid(self.f_beta(h))
                lstm_in = torch.cat([emb, gate * context], dim=1)
                h_next, c_next = self.decode_step(lstm_in, (h, c))
                log_probs = F.log_softmax(self.fc(h_next), dim=-1).squeeze(0)  # (V,)
                # Forbid <pad>, <bos>, <unk>; forbid immediate <eos> on step 0
                log_probs[PAD_IDX] = -1e9
                log_probs[BOS_IDX] = -1e9
                log_probs[UNK_IDX] = -1e9
                if len(seq) < 3:
                    log_probs[EOS_IDX] = -1e9

                # Optional no-repeat-trigram mask on word tokens
                if forbid_repeat_trigram and len(seq) >= 3:
                    prev2 = (seq[-2], seq[-1])
                    for i in range(len(seq) - 2):
                        if (seq[i], seq[i + 1]) == prev2:
                            log_probs[seq[i + 2]] = -1e9

                topk_vals, topk_ids = torch.topk(log_probs, beam_size)
                alpha_np = alpha.squeeze(0).detach().cpu().numpy()
                for val, tok_id in zip(topk_vals.tolist(), topk_ids.tolist()):
                    new_seq = seq + [tok_id]
                    new_alphas = alphas + [alpha_np]
                    if tok_id == EOS_IDX:
                        completed.append((score + val, new_seq, new_alphas))
                    else:
                        candidates.append((score + val, new_seq, new_alphas, h_next, c_next))
            if not candidates:
                break
            candidates.sort(key=lambda x: x[0] / (max(1, len(x[1]) - 1) ** length_penalty), reverse=True)
            beams = candidates[:beam_size]
            if len(completed) >= beam_size * 2:
                break

        if not completed:
            completed = [(s, seq, a) for s, seq, a, _, _ in beams]
        completed.sort(key=lambda x: x[0] / (max(1, len(x[1]) - 1) ** length_penalty), reverse=True)
        _, best_seq, best_alphas = completed[0]
        # Strip <bos> and trailing <eos>
        words_ids = []
        word_alphas = []
        for tok_id, al in zip(best_seq[1:], best_alphas):
            if tok_id == EOS_IDX:
                break
            words_ids.append(tok_id)
            word_alphas.append(al)
        return words_ids, word_alphas


@torch.inference_mode()
def extract_resnet50_grid_features(image_dir: Path, image_ids: list[str], device: torch.device, batch_size: int = 32):
    """Extract frozen ImageNet-pretrained ResNet50 7x7 spatial features (N, 49, 2048) in fp16 on CPU RAM."""
    weights = models.ResNet50_Weights.DEFAULT
    backbone = models.resnet50(weights=weights)
    encoder = nn.Sequential(*list(backbone.children())[:-2]).to(device).eval()
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    feats = {}
    t0 = time.monotonic()
    for offset in range(0, len(image_ids), batch_size):
        batch_ids = image_ids[offset : offset + batch_size]
        imgs = []
        for img_id in batch_ids:
            with Image.open(image_dir / img_id) as im:
                imgs.append(preprocess(im.convert("RGB")))
        x = torch.stack(imgs, dim=0).to(device)
        out = encoder(x)  # (B, 2048, 7, 7)
        grid = out.permute(0, 2, 3, 1).reshape(out.size(0), 49, 2048).to(dtype=torch.float16, device="cpu")
        for i, img_id in enumerate(batch_ids):
            feats[img_id] = grid[i]
        if (offset // batch_size + 1) % 25 == 0 or len(feats) == len(image_ids):
            print(f"  Extracted ResNet50 features: {len(feats)}/{len(image_ids)} ({time.monotonic() - t0:.1f}s)", flush=True)
    del encoder, backbone
    return feats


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


def configure_fonts():
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "Songti SC", "Noto Sans CJK SC", "DejaVu Sans"]
    chosen = [c for c in candidates if c in available] or ["DejaVu Sans"]
    plt.rcParams.update({
        "font.family": chosen,
        "axes.unicode_minus": False,
        "font.size": 10.5,
        "text.color": "#18263C",
        "axes.labelcolor": "#35455E",
    })


def plot_learning_curves(out_path: Path, curve_rows: list[dict]):
    configure_fonts()
    epochs = [r["epoch"] for r in curve_rows]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), facecolor="#F6F8FC")
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.14, top=0.83, wspace=0.25)
    fig.suptitle("经典 Show, Attend and Tell（ResNet50 + Bahdanau 注意力 + LSTM）训练曲线", fontsize=13, fontweight="bold", y=0.95)

    ax = axes[0]
    ax.set_facecolor("#FFFFFF")
    ax.plot(epochs, [r["train_loss"] for r in curve_rows], "-o", color="#2358A2", linewidth=2, markersize=4)
    ax.set_title("A. 训练集损失（交叉熵 + 双随机注意力正则）", fontweight="bold")
    ax.set_xlabel("训练轮次 (Epoch)")
    ax.set_ylabel("损失")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.set_facecolor("#FFFFFF")
    ax.plot(epochs, [r["val_bleu4_raw"] for r in curve_rows], "-o", color="#A35422", linewidth=2, markersize=4, label="原格式 BLEU-4")
    ax.plot(epochs, [r["val_bleu4_fmt"] for r in curve_rows], "-s", color="#087F73", linewidth=2.2, markersize=4, label="首字母大写+句号 BLEU-4")
    best_r = max(curve_rows, key=lambda r: r["val_bleu4_fmt"])
    ax.scatter([best_r["epoch"]], [best_r["val_bleu4_fmt"]], s=90, facecolors="none", edgecolors="#087F73", linewidths=2, zorder=5)
    ax.set_title(f"B. 验证集 BLEU-4（峰值 第 {best_r['epoch']} 轮：{best_r['val_bleu4_fmt']:.2f}）", fontweight="bold")
    ax.set_xlabel("训练轮次 (Epoch)")
    ax.set_ylabel("BLEU-4")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_attention_gallery(out_path: Path, image_dir: Path, samples: list[dict]):
    """Visualize word-by-word 7x7 spatial attention heatmaps overlaid on original validation images."""
    configure_fonts()
    n_rows = len(samples)
    max_cols = max(min(len(s["words"]), 8) for s in samples) + 1  # col 0 = original image + caption
    fig, axes = plt.subplots(n_rows, max_cols, figsize=(2.15 * max_cols, 2.65 * n_rows), facecolor="#F6F8FC")
    if n_rows == 1:
        axes = axes[None, :]
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.03, top=0.90, wspace=0.08, hspace=0.34)
    fig.suptitle("经典 Show, Attend and Tell 逐词空间注意力可视化（模型吐出每个单词时的视线落点）", fontsize=13.5, fontweight="bold", y=0.96)

    for r, sample in enumerate(samples):
        with Image.open(image_dir / sample["image_id"]) as im:
            img_224 = im.convert("RGB").resize((224, 224))
        img_np = np.asarray(img_224)

        # Column 0: Original photo
        ax0 = axes[r, 0]
        ax0.imshow(img_np)
        ax0.set_title(f"原图\n({sample['image_id'][:10]}...)", fontsize=8.8, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        words = sample["words"][: max_cols - 1]
        alphas = sample["alphas"][: max_cols - 1]
        for c in range(1, max_cols):
            ax = axes[r, c]
            if c - 1 < len(words):
                att_7x7 = alphas[c - 1].reshape(7, 7)
                # Smoothly upscale 7x7 attention map to 224x224 via bilinear PIL resize
                att_norm = (att_7x7 - att_7x7.min()) / (att_7x7.max() - att_7x7.min() + 1e-8)
                att_img = np.asarray(Image.fromarray((att_norm * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255.0
                ax.imshow(img_np)
                ax.imshow(att_img, cmap="inferno", alpha=0.52)
                ax.set_title(f'"{words[c - 1]}"', fontsize=10, fontweight="bold", color="#1F4E79")
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.axis("off")

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--alpha-c", type=float, default=1.0, help="Doubly stochastic attention regularization weight.")
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--length-penalty", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=Path("runs/yifan_sat_lstm"))
    args = parser.parse_args()

    if args.out.exists():
        parser.error(f"{args.out} already exists; choose a new --out directory.")

    args.out.mkdir(parents=True)
    orig_stdout = sys.stdout
    tee = TeeStream(orig_stdout, args.out / "train.log")
    sys.stdout = tee
    try:
        _run(args)
    finally:
        sys.stdout = orig_stdout
        tee.close()


def _run(args):
    device = select_device(args.device)
    print(f"Using device: {device} | Classic Show, Attend and Tell (ResNet50 + Bahdanau Attention + LSTM)", flush=True)
    print(f"CLI args: {vars(args)}", flush=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    expected_sig = json.loads(Path("runs/blip_base/metrics.json").read_text(encoding="utf-8"))["bleu_signature"]
    with ZipFile(ARCHIVE) as archive:
        val_ids, val_references, _ = read_inputs(archive)
        all_rows = read_table(archive, "data/captions.txt", ["image", "caption"])

    val_set = set(val_ids)
    train_captions = defaultdict(list)
    for img, cap in all_rows:
        if img not in val_set:
            train_captions[img].append(cap.strip())
    train_ids = sorted(train_captions)
    assert len(train_ids) == 2000

    stoi, itos, raw_vocab_size = build_train_vocab(train_captions, min_freq=args.min_freq)
    print(f"Train-only vocabulary: {len(itos)} tokens (min_freq={args.min_freq}, raw unique words={raw_vocab_size})", flush=True)

    # Pre-encode all 10,000 training pairs
    train_pairs = []
    for img_id in train_ids:
        for cap in train_captions[img_id]:
            toks = tokenize_caption(cap)[:24]
            ids = [BOS_IDX] + [stoi.get(w, UNK_IDX) for w in toks] + [EOS_IDX]
            train_pairs.append((img_id, ids))
    print(f"Training pairs: {len(train_pairs)} (all 5 captions per image)", flush=True)

    image_dir = Path("data") / ROOT / "data/images"
    print("Extracting frozen ResNet50 7x7 spatial features for 2,500 labeled images...", flush=True)
    t_feat = time.monotonic()
    feats = extract_resnet50_grid_features(image_dir, train_ids + val_ids, device=device, batch_size=32)
    feat_seconds = round(time.monotonic() - t_feat, 1)

    model = ShowAttendTellDecoder(vocab_size=len(itos)).to(device)
    total_dec_params = sum(p.numel() for p in model.parameters())
    print(f"Decoder trainable parameters (from scratch): {total_dec_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    bleu = BLEU(tokenize="13a", smooth_method="exp")

    rng = random.Random(args.seed)
    curve_rows = []
    best_fmt_bleu = -1.0
    best_raw_bleu = -1.0
    best_epoch = -1
    best_val_captions = None
    best_eval_detail = None

    t_train_all = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_pairs)
        ep_loss_sum = 0.0
        ep_tokens = 0
        t_ep = time.monotonic()

        for offset in range(0, len(train_pairs), args.batch_size):
            batch = train_pairs[offset : offset + args.batch_size]
            max_l = max(len(seq) for _, seq in batch)
            enc_batch = torch.stack([feats[img_id] for img_id, _ in batch], dim=0).to(device=device, dtype=torch.float32)
            cap_tensor = torch.full((len(batch), max_l), PAD_IDX, dtype=torch.long, device=device)
            for i, (_, seq) in enumerate(batch):
                cap_tensor[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            logits, alphas = model(enc_batch, cap_tensor)
            targets = cap_tensor[:, 1:]
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=PAD_IDX,
                label_smoothing=args.label_smoothing,
            )
            # Doubly stochastic attention regularization (mask out padded time steps)
            valid_mask = (targets != PAD_IDX).float().unsqueeze(-1)  # (B, T, 1)
            att_sum = (alphas * valid_mask).sum(dim=1)  # (B, 49)
            ds_reg = args.alpha_c * ((1.0 - att_sum) ** 2).mean()
            loss = ce_loss + ds_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            n_valid = int((targets != PAD_IDX).sum().item())
            ep_loss_sum += loss.item() * n_valid
            ep_tokens += n_valid

        scheduler.step()
        train_sec = time.monotonic() - t_ep
        mean_loss = ep_loss_sum / max(1, ep_tokens)

        # Evaluate every 2 epochs and on epoch 1 & final epoch
        if epoch == 1 or epoch % 2 == 0 or epoch == args.epochs:
            t_val = time.monotonic()
            val_captions = []
            for img_id in val_ids:
                feat = feats[img_id].to(device=device, dtype=torch.float32)
                tok_ids, _ = model.beam_search_single(
                    feat, beam_size=args.beam_size, length_penalty=args.length_penalty
                )
                cap = " ".join(itos[i] for i in tok_ids) or "a person"
                val_captions.append(cap)
            val_sec = time.monotonic() - t_val

            raw_res = bleu.corpus_score(val_captions, val_references)
            sig = str(bleu.get_signature())
            if sig != expected_sig:
                raise ValueError(f"BLEU signature mismatch: {sig}")
            fmt_caps = [format_caption(c, True, True) for c in val_captions]
            fmt_res = bleu.corpus_score(fmt_caps, val_references)
            rep3 = sum(has_repeated_word_trigram(c) for c in val_captions)

            row = {
                "epoch": epoch,
                "train_loss": round(mean_loss, 4),
                "lr": round(optimizer.param_groups[0]["lr"], 6),
                "val_bleu4_raw": round(raw_res.score, 4),
                "val_bleu4_fmt": round(fmt_res.score, 4),
                "val_bp_raw": round(raw_res.bp, 4),
                "val_bp_fmt": round(fmt_res.bp, 4),
                "val_mean_tokens_raw": round(raw_res.sys_len / len(val_ids), 3),
                "val_repeated_trigrams": rep3,
                "train_seconds": round(train_sec, 1),
                "val_seconds": round(val_sec, 1),
            }
            curve_rows.append(row)
            print(
                f"Epoch {epoch:2d}/{args.epochs} | loss={mean_loss:.4f} | "
                f"raw BLEU-4={row['val_bleu4_raw']:.4f} | fmt BLEU-4={row['val_bleu4_fmt']:.4f} "
                f"(BP={row['val_bp_fmt']:.4f}, len={row['val_mean_tokens_raw']:.2f}, rep3={rep3}) | "
                f"train={train_sec:.1f}s val={val_sec:.1f}s",
                flush=True,
            )

            if row["val_bleu4_fmt"] > best_fmt_bleu:
                best_fmt_bleu = row["val_bleu4_fmt"]
                best_raw_bleu = row["val_bleu4_raw"]
                best_epoch = epoch
                best_val_captions = val_captions
                best_eval_detail = {
                    "raw": {
                        "bleu_4": round(raw_res.score, 4),
                        "bp": round(raw_res.bp, 4),
                        "mean_tokens": round(raw_res.sys_len / len(val_ids), 3),
                        "precisions": [round(p, 2) for p in raw_res.precisions],
                        "repeated_trigrams": rep3,
                    },
                    "capitalized_and_period": {
                        "bleu_4": round(fmt_res.score, 4),
                        "bp": round(fmt_res.bp, 4),
                        "mean_tokens": round(fmt_res.sys_len / len(val_ids), 3),
                        "precisions": [round(p, 2) for p in fmt_res.precisions],
                    },
                }
                torch.save(
                    {"model_state": model.state_dict(), "itos": itos, "stoi": stoi, "epoch": epoch},
                    args.out / "best_sat_lstm.pt",
                )
        else:
            print(f"Epoch {epoch:2d}/{args.epochs} | loss={mean_loss:.4f} | train={train_sec:.1f}s", flush=True)

    # Load best checkpoint and generate word-by-word spatial attention heatmaps on 4 clear validation images
    ckpt = torch.load(args.out / "best_sat_lstm.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    viz_ids = [
        "2524003134_580e74328b.jpg",  # dog swimming in water
        "2130203183_49bae96b96.jpg",  # brown dog in snow
        "241345811_46b5f157d4.jpg",   # football players on field
        "2592019072_a6c0090da4.jpg",  # little girl running in grass
    ]
    viz_samples = []
    for img_id in viz_ids:
        feat = feats[img_id].to(device=device, dtype=torch.float32)
        tok_ids, word_alphas = model.beam_search_single(
            feat, beam_size=args.beam_size, length_penalty=args.length_penalty
        )
        words = [itos[i] for i in tok_ids]
        viz_samples.append({"image_id": img_id, "words": words, "alphas": word_alphas})
        print(f"Attention sample {img_id}: {' '.join(words)}", flush=True)

    with (args.out / "curve.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0]))
        w.writeheader()
        w.writerows(curve_rows)

    write_predictions(args.out / "validation_predictions.csv", val_ids, best_val_captions)
    plot_learning_curves(args.out / "learning_curves_sat.png", curve_rows)
    plot_attention_gallery(args.out / "attention_visualization.png", image_dir, viz_samples)

    metrics = {
        "model": "ShowAttendTell_ResNet50_LSTM_Bahdanau",
        "encoder": "torchvision ResNet50 (frozen ImageNet weights, 7x7x2048 spatial grid)",
        "decoder": "From-scratch LSTMCell (512) + Bahdanau Soft Attention (256) + Attention Gate",
        "device": str(device),
        "train_vocab_size": len(itos),
        "raw_train_unique_words": raw_vocab_size,
        "decoder_trainable_parameters": total_dec_params,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "label_smoothing": args.label_smoothing,
        "alpha_c_doubly_stochastic": args.alpha_c,
        "beam_size": args.beam_size,
        "length_penalty": args.length_penalty,
        "seed": args.seed,
        "bleu_signature": expected_sig,
        "best_epoch": best_epoch,
        "best_val_bleu4_raw": best_raw_bleu,
        "best_val_bleu4_fmt": best_fmt_bleu,
        "best_eval_detail": best_eval_detail,
        "feature_extract_seconds": feat_seconds,
        "total_train_eval_seconds": round(time.monotonic() - t_train_all, 1),
        "sample_predictions": [
            {"image_id": val_ids[i], "caption_fmt": format_caption(best_val_captions[i], True, True)}
            for i in range(10)
        ],
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Show, Attend and Tell complete! Summary:", flush=True)
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
