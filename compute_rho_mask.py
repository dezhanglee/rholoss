#!/usr/bin/env python3
"""
Compute rho-loss outputs from per-token CE loss files.

Supports two modes:
  token_mask  — per-token binary mask (uint8 memmap), keeps top-k% highest rho-loss tokens
  seq_filter  — per-sequence filtering (int64 .npy), keeps top-k% highest mean-rho-loss sequences

Both modes read the same annotation memmaps and can be run independently.
This script runs on the login node (no GPU needed) and can be re-run cheaply
with different thresholds without re-annotating.

Usage:
    # Token-level masking (default):
    python compute_rho_mask.py \
        --ref_loss /path/to/ref_loss.bin \
        --target_loss /path/to/target_loss.bin \
        --output /path/to/rho_mask.bin \
        --num_samples 1024 --seq_length 4096 --top_k_pct 40

    # Sequence-level filtering:
    python compute_rho_mask.py \
        --mode seq_filter \
        --ref_loss /path/to/ref_loss.bin \
        --target_loss /path/to/target_loss.bin \
        --output /path/to/rho_filtered_indices.npy \
        --num_samples 1024 --seq_length 4096 --top_k_pct 40
"""

import argparse
import os

import numpy as np


def _load_rho_loss(args):
    """Load ref/target memmaps and compute per-token rho loss."""
    total_tokens = args.num_samples * args.seq_length
    print(f"Loading loss files: {total_tokens} tokens ({args.num_samples} samples x {args.seq_length} seq_len)")

    ref = np.memmap(args.ref_loss, dtype=np.float32, mode="r", shape=(total_tokens,))
    target = np.memmap(args.target_loss, dtype=np.float32, mode="r", shape=(total_tokens,))

    rho_loss = np.array(target - ref)
    print(f"Rho loss stats (token-level): min={rho_loss.min():.4f}, max={rho_loss.max():.4f}, "
          f"mean={rho_loss.mean():.4f}, std={rho_loss.std():.4f}")
    return rho_loss


def _write_stats(path, stats: dict):
    """Write a key-value stats file."""
    with open(path, "w") as f:
        for k, v in stats.items():
            f.write(f"{k}: {v}\n")
    print(f"Stats written to: {path}")


def token_mask_mode(args):
    """Produce a uint8 per-token binary mask keeping top-k% tokens."""
    rho_loss = _load_rho_loss(args)
    total_tokens = len(rho_loss)

    threshold_percentile = 100.0 - args.top_k_pct
    threshold = np.percentile(rho_loss, threshold_percentile)
    print(f"Keeping top {args.top_k_pct}% tokens (rho_loss >= {threshold:.4f})")

    mask = (rho_loss >= threshold).astype(np.uint8)
    num_kept = int(mask.sum())
    print(f"Mask: {num_kept}/{total_tokens} tokens kept ({100.0 * num_kept / total_tokens:.1f}%)")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out = np.memmap(args.output, dtype=np.uint8, mode="w+", shape=(total_tokens,))
    out[:] = mask
    out.flush()
    del out

    stats_path = args.output.replace(".bin", "_stats.txt")
    _write_stats(stats_path, {
        "mode": "token_mask",
        "num_samples": args.num_samples,
        "seq_length": args.seq_length,
        "total_tokens": total_tokens,
        "top_k_pct": args.top_k_pct,
        "threshold": f"{threshold:.6f}",
        "tokens_kept": num_kept,
        "tokens_kept_pct": f"{100.0 * num_kept / total_tokens:.2f}",
        "rho_loss_min": f"{rho_loss.min():.6f}",
        "rho_loss_max": f"{rho_loss.max():.6f}",
        "rho_loss_mean": f"{rho_loss.mean():.6f}",
        "rho_loss_std": f"{rho_loss.std():.6f}",
        "ref_loss": args.ref_loss,
        "target_loss": args.target_loss,
    })
    print(f"Mask written to: {args.output}")


def seq_filter_mode(args):
    """Produce an int64 .npy index array keeping top-k% sequences by mean rho loss."""
    rho_loss = _load_rho_loss(args)

    per_seq = rho_loss.reshape(args.num_samples, args.seq_length).mean(axis=1)
    print(f"Rho loss stats (seq-level): min={per_seq.min():.4f}, max={per_seq.max():.4f}, "
          f"mean={per_seq.mean():.4f}, std={per_seq.std():.4f}")

    threshold_percentile = 100.0 - args.top_k_pct
    threshold = np.percentile(per_seq, threshold_percentile)
    print(f"Keeping top {args.top_k_pct}% sequences (mean_rho_loss >= {threshold:.4f})")

    kept_indices = np.where(per_seq >= threshold)[0].astype(np.int64)
    print(f"Filter: {len(kept_indices)}/{args.num_samples} sequences kept "
          f"({100.0 * len(kept_indices) / args.num_samples:.1f}%)")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.save(args.output, kept_indices)

    stats_path = args.output.replace(".npy", "_stats.txt")
    _write_stats(stats_path, {
        "mode": "seq_filter",
        "num_samples": args.num_samples,
        "seq_length": args.seq_length,
        "top_k_pct": args.top_k_pct,
        "threshold": f"{threshold:.6f}",
        "sequences_kept": len(kept_indices),
        "sequences_kept_pct": f"{100.0 * len(kept_indices) / args.num_samples:.2f}",
        "seq_rho_loss_min": f"{per_seq.min():.6f}",
        "seq_rho_loss_max": f"{per_seq.max():.6f}",
        "seq_rho_loss_mean": f"{per_seq.mean():.6f}",
        "seq_rho_loss_std": f"{per_seq.std():.6f}",
        "ref_loss": args.ref_loss,
        "target_loss": args.target_loss,
    })
    print(f"Filtered indices written to: {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Compute rho-loss mask or sequence filter")
    parser.add_argument("--mode", choices=["token_mask", "seq_filter"], default="token_mask",
                        help="token_mask: per-token binary mask; seq_filter: per-sequence index filter")
    parser.add_argument("--ref_loss", required=True, help="Path to reference model loss memmap (float32)")
    parser.add_argument("--target_loss", required=True, help="Path to target model loss memmap (float32)")
    parser.add_argument("--output", required=True,
                        help="Output path (.bin for token_mask, .npy for seq_filter)")
    parser.add_argument("--num_samples", type=int, required=True, help="Number of samples in the annotation")
    parser.add_argument("--seq_length", type=int, required=True, help="Sequence length per sample")
    parser.add_argument("--top_k_pct", type=float, default=40.0,
                        help="Percentage of tokens/sequences to keep (default: 40%%)")
    args = parser.parse_args()

    if args.mode == "token_mask":
        token_mask_mode(args)
    else:
        seq_filter_mode(args)


if __name__ == "__main__":
    main()
