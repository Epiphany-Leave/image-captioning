"""Single-variable decoding length_penalty sweep on saved GIT checkpoint with truncation audit (MPS/CUDA/CPU)."""

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from PIL import Image
from sacrebleu.metrics import BLEU
from transformers import AutoModelForCausalLM, AutoProcessor

from analyze_dataset_and_errors import detect_suspicious_truncations, normalize_caption
from blip_baseline import BASELINE, read_inputs, write_predictions
from fixed_caption import ARCHIVE, ROOT, read_table
from train_git import clean_decoded_caption, evaluate_captions, select_device
from validate_output_format import format_caption

DEFAULT_CKPT = Path("runs/yifan_git_base_all5_ep2/best_trainable.pt")
DEFAULT_OUT = Path("runs/yifan_git_lp_sweep")


class TeeStream:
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


def plot_lp_comparison(out_path: Path, git_rows: list[dict], blip_lp_json: Path):
    configure_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), facecolor="#F6F8FC")
    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.14, top=0.82, wspace=0.26)
    fig.suptitle("解码长度惩罚 (length_penalty) 单变量消融：GIT-base vs BLIP-base", fontsize=13.5, fontweight="bold", y=0.95)

    g_lps = [r["length_penalty"] for r in git_rows]
    g_raw = [r["raw_bleu_4"] for r in git_rows]
    g_fmt = [r["fmt_bleu_4"] for r in git_rows]
    g_len = [r["mean_tokens_raw"] for r in git_rows]
    g_trunc = [r["prefix_truncations"] for r in git_rows]

    # Panel A: BLEU-4 vs length_penalty (also overlay teammate BLIP-base raw curve for contrast)
    ax = axes[0]
    ax.set_facecolor("#FFFFFF")
    ax.plot(g_lps, g_fmt, "-o", color="#087F73", linewidth=2.3, markersize=6, label="GIT-base（首字母大写+句号）")
    ax.plot(g_lps, g_raw, "--s", color="#2358A2", linewidth=2.0, markersize=5.5, label="GIT-base（原格式）")
    if blip_lp_json.is_file():
        b_data = json.loads(blip_lp_json.read_text(encoding="utf-8"))["results"]
        b_pts = sorted([(r["length_penalty"], r["bleu_4"]) for r in b_data if r["length_penalty"] <= 1.0])
        ax.plot([x for x, _ in b_pts], [y for _, y in b_pts], ":^", color="#A35422", linewidth=2.0, markersize=6, label="BLIP-base 1轮（原格式，上游参照）")
    for x, y in zip(g_lps, g_fmt):
        ax.text(x, y + 0.45, f"{y:.2f}", ha="center", va="bottom", fontsize=9, color="#087F73", fontweight="bold")
    ax.set_title("A. 验证集 BLEU-4 随 length_penalty 的变化", fontweight="bold", pad=8)
    ax.set_xlabel("length_penalty (α)")
    ax.set_ylabel("BLEU-4")
    ax.set_ylim(min(g_raw) - 8, max(g_fmt) + 3.0)
    ax.legend(frameon=False, fontsize=8.8, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel B: Mean token length & prefix truncations
    ax2 = axes[1]
    ax2.set_facecolor("#FFFFFF")
    ax2.plot(g_lps, g_len, "-o", color="#2358A2", linewidth=2.2, markersize=6, label="平均预测词元数（左轴）")
    ax2.axhline(11.82, color="#64748B", linestyle="--", linewidth=1.2, label="验证集人工参考均值 11.82")
    ax2.set_xlabel("length_penalty (α)")
    ax2.set_ylabel("平均词元数 / 句", color="#2358A2")
    ax2.set_ylim(7.0, 13.5)
    ax2.grid(alpha=0.25)

    ax2r = ax2.twinx()
    ax2r.bar(g_lps, g_trunc, width=0.10, alpha=0.35, color="#C2410C", label="前缀半词截断数（右轴）")
    for x, tr in zip(g_lps, g_trunc):
        ax2r.text(x, tr + 0.25, f"{tr}", ha="center", va="bottom", fontsize=9, color="#9A3412", fontweight="bold")
    ax2r.set_ylabel("前缀半词截断条数（/500）", color="#9A3412")
    ax2r.set_ylim(0, max(5, max(g_trunc) + 3))
    ax2.set_title("B. GIT-base 句长与半词截断随 length_penalty 的权衡", fontweight="bold", pad=8)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8.5, loc="upper left")

    for a in (ax, ax2):
        a.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax2r.spines["top"].set_visible(False)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


@torch.inference_mode()
def generate_batch_fp16(image_dir: Path, image_ids: list[str], model, processor, device: torch.device, dtype: torch.dtype, *, batch_size: int, num_beams: int, length_penalty: float, no_repeat_ngram_size: int):
    captions = []
    for offset in range(0, len(image_ids), batch_size):
        batch_ids = image_ids[offset : offset + batch_size]
        imgs = []
        for img_id in batch_ids:
            with Image.open(image_dir / img_id) as im:
                imgs.append(im.convert("RGB"))
        pix = processor(images=imgs, return_tensors="pt").pixel_values.to(device=device, dtype=dtype)
        gen_kwargs = {
            "pixel_values": pix,
            "do_sample": False,
            "num_beams": num_beams,
            "min_new_tokens": 2,
            "max_new_tokens": 32,
            "length_penalty": length_penalty,
        }
        if no_repeat_ngram_size > 0:
            gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
        out_ids = model.generate(**gen_kwargs)
        decoded = [clean_decoded_caption(t) for t in processor.batch_decode(out_ids, skip_special_tokens=True)]
        captions.extend(decoded)
        if (offset // batch_size + 1) % 8 == 0 or len(captions) == len(image_ids):
            print(f"    lp={length_penalty}: {len(captions)}/{len(image_ids)}", flush=True)
    return captions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default="microsoft/git-base-coco")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--lps", type=float, nargs="+", default=[0.0, 0.3, 0.6, 1.0])
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32"])
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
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
    dtype = torch.float16 if (args.dtype == "fp16" and device.type in ("mps", "cuda")) else torch.float32
    print(f"Device={device} | dtype={dtype} | checkpoint={args.checkpoint} | lps={args.lps}", flush=True)

    expected_sig = json.loads(Path("runs/blip_base/metrics.json").read_text(encoding="utf-8"))["bleu_signature"]
    with ZipFile(ARCHIVE) as archive:
        val_ids, val_references, _ = read_inputs(archive)
        all_rows = read_table(archive, "data/captions.txt", ["image", "caption"])

    # Train-only vocabulary for truncation audit
    with (BASELINE / "split.csv").open(encoding="utf-8", newline="") as f:
        train_set = {r["image_id"] for r in csv.DictReader(f) if r["split"] == "train"}
    tw, tlast = Counter(), Counter()
    for img, cap in all_rows:
        if img in train_set:
            words = re.findall(r"[a-zA-Z]+", normalize_caption(cap).lower())
            tw.update(words)
            if words:
                tlast[words[-1]] += 1

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=dtype).to(device).eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.to(dtype) for k, v in state.items()}, strict=False)

    img_dir = Path("data") / ROOT / "data/images"
    rows = []
    detailed = []
    for lp in args.lps:
        t0 = time.monotonic()
        caps = generate_batch_fp16(
            img_dir, val_ids, model, processor, device, dtype,
            batch_size=args.batch_size, num_beams=args.num_beams,
            length_penalty=lp, no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        sec = round(time.monotonic() - t0, 1)
        ev = evaluate_captions(caps, val_references, expected_sig)
        truncs = detect_suspicious_truncations(val_ids, caps, tw, tlast)
        prefix_truncs = [x for x in truncs if x["prefix_candidates"]]
        write_predictions(args.out / f"val_lp_{lp:.1f}.csv", val_ids, caps)

        row = {
            "length_penalty": lp,
            "raw_bleu_4": ev["raw"]["bleu_4"],
            "fmt_bleu_4": ev["capitalized_and_period"]["bleu_4"],
            "raw_bp": ev["raw"]["bp"],
            "fmt_bp": ev["capitalized_and_period"]["bp"],
            "mean_tokens_raw": ev["raw"]["mean_tokens"],
            "repeated_trigrams": ev["raw"]["repeated_trigrams"],
            "suspicious_oov_finals": len(truncs),
            "prefix_truncations": len(prefix_truncs),
            "seconds": sec,
        }
        rows.append(row)
        detailed.append({
            **row,
            "raw_precisions": ev["raw"]["precisions"],
            "fmt_precisions": ev["capitalized_and_period"]["precisions"],
            "prefix_truncation_examples": prefix_truncs[:10],
        })
        print(
            f"--> lp={lp:.1f} | raw={row['raw_bleu_4']:.4f} (BP={row['raw_bp']:.4f}, len={row['mean_tokens_raw']:.2f}) | "
            f"fmt={row['fmt_bleu_4']:.4f} (BP={row['fmt_bp']:.4f}) | prefix_trunc={len(prefix_truncs)} | {sec}s",
            flush=True,
        )

    with (args.out / "sweep.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    best = max(detailed, key=lambda r: r["fmt_bleu_4"])
    report = {
        "model": args.model,
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "dtype": str(dtype),
        "num_beams": args.num_beams,
        "no_repeat_ngram_size": args.no_repeat_ngram_size,
        "bleu_signature": expected_sig,
        "best_length_penalty": best["length_penalty"],
        "best_raw_bleu_4": best["raw_bleu_4"],
        "best_fmt_bleu_4": best["fmt_bleu_4"],
        "results": detailed,
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plot_lp_comparison(args.out / "lp_sweep_git_vs_blip.png", rows, Path("runs/blip_length_penalty/metrics.json"))
    print("Length penalty sweep complete! Best:", best["length_penalty"], "fmt BLEU-4:", best["fmt_bleu_4"], flush=True)


if __name__ == "__main__":
    main()
