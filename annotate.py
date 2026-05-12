#!/usr/bin/env python3
"""
Rho-loss annotation script.

Runs a model over the training dataset in forward-only mode and writes
per-token CE losses to a sample-indexed numpy memmap file.

The output file is a flat float32 memmap of shape (num_samples * seq_length,).
For sample ``idx``, losses are at ``[idx * seq_length : (idx+1) * seq_length]``.

This script reuses Megatron-Bridge's ``setup()`` to initialize distributed
training, model weights, and data iterators, then runs its own forward loop
(no backward pass, no optimizer step).

Usage (via torchrun):
    torchrun ... annotate.py --config /path/to/annotation_config.yaml
"""

import argparse
import logging
import os
import sys

import numpy as np
import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# Reuse llm.py helpers (same directory layout: rholoss/ is sibling of scripts/)
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from llm import load_config, _cfg, _env, get_pretrain_args, apply_pretrain_args, apply_overrides, save_recipe


def build_annotation_config(config_path: str):
    """Build a Megatron-Bridge ConfigContainer configured for annotation.

    Key differences from training:
    - ``skip_train=True`` so ``pretrain()`` won't enter the training loop
    - ``dataloader_type='single'`` for sequential (deterministic) iteration
    - Checkpoint saving disabled (save_interval set very high)
    """
    from megatron.bridge.recipes.qwen import qwen3
    from megatron.bridge.training.config import ConfigContainer

    ycfg = load_config(config_path)
    log_dir = _env("LOG_DIR", "./logs")

    recipe_name = _cfg(ycfg, "model_recipe", "SIZE", "qwen3_4b")
    config_func = getattr(qwen3, f"{recipe_name}_pretrain_config")

    cfg = config_func()

    pretrain_args, additional_args = get_pretrain_args(ycfg)
    apply_pretrain_args(cfg, pretrain_args)
    apply_overrides(cfg, ycfg, additional_args)

    # --- Annotation-specific overrides ---
    cfg.validation.skip_train = True
    cfg.dataset.dataloader_type = "single"
    cfg.checkpoint.save_interval = 999_999_999

    # Reduce optimizer memory: no distributed optimizer and smaller settings
    cfg.ddp.use_distributed_optimizer = False
    cfg.optimizer.use_distributed_optimizer = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.overlap_param_gather = False

    # Annotation-specific fields from YAML
    annotation_output = _cfg(ycfg, "annotation_output", default=None)
    annotation_num_samples = _cfg(ycfg, "annotation_num_samples", default=None)

    save_recipe(cfg, "annotation", log_dir)
    return cfg, ycfg, annotation_output, annotation_num_samples


# ---------------------------------------------------------------------------
# Annotation forward loop
# ---------------------------------------------------------------------------

def run_annotation(cfg, annotation_output: str, annotation_num_samples: int | None):
    """Set up the model and data, then run the forward-only annotation loop."""
    from megatron.bridge.data.utils import get_dataset_provider
    from megatron.bridge.training.config import runtime_config_update
    from megatron.bridge.training.setup import setup
    from megatron.bridge.training.state import GlobalState
    from megatron.bridge.training.gpt_step import get_batch
    from megatron.core.transformer.module import MegatronModule
    from megatron.bridge.utils.common_utils import print_rank_0

    runtime_config_update(cfg)
    state = GlobalState()
    state.cfg = cfg

    dataset_provider = get_dataset_provider(cfg.dataset)
    setup_output = setup(state, dataset_provider)

    state = setup_output.state
    model = setup_output.model
    train_data_iterator = setup_output.train_data_iterator
    pg_collection = setup_output.pg_collection

    if train_data_iterator is None:
        print_rank_0("No training data iterator - nothing to annotate.")
        return

    # Determine how many samples to process
    seq_length = cfg.dataset.seq_length
    gbs = cfg.train.global_batch_size
    mbs = cfg.train.micro_batch_size

    if annotation_num_samples is not None:
        total_samples = annotation_num_samples
    else:
        total_samples = cfg.train.train_iters * gbs
    print_rank_0(f"Annotation: {total_samples} samples, seq_length={seq_length}")

    # Distributed info
    dp_rank = dist.get_rank() if dist.is_initialized() else 0
    dp_size = dist.get_world_size() if dist.is_initialized() else 1
    tp_rank = 0
    try:
        tp_rank = pg_collection.tp.rank() if hasattr(pg_collection, 'tp') else 0
    except Exception:
        pass

    # Only TP rank 0 writes to avoid duplicates
    is_writer = (tp_rank == 0)

    # Create output memmap (only on writer ranks)
    os.makedirs(os.path.dirname(annotation_output), exist_ok=True)
    output_path = annotation_output
    if is_writer:
        total_tokens = total_samples * seq_length
        print_rank_0(f"Creating loss memmap: {output_path} ({total_tokens} float32 entries)")
        loss_memmap = np.memmap(
            output_path, dtype=np.float32, mode="w+", shape=(total_tokens,)
        )
    else:
        loss_memmap = None

    # Put model in eval mode
    if isinstance(model, list):
        for m in model:
            m.eval()
    else:
        model.eval()

    use_mtp = (getattr(cfg.model, "mtp_num_layers", None) or 0) > 0 and getattr(cfg.model, "mtp_enabled", False)

    # Compute how many microbatches this DP rank processes
    num_micro_batches_per_iter = gbs // (mbs * dp_size)
    total_iters = (total_samples + gbs - 1) // gbs

    sample_counter = 0
    print_rank_0(f"Starting annotation loop: {total_iters} iterations, {num_micro_batches_per_iter} microbatches/iter")

    with torch.no_grad():
        for iteration in range(total_iters):
            for mb_idx in range(num_micro_batches_per_iter):
                try:
                    batch_result = get_batch(
                        train_data_iterator, state.cfg, use_mtp, pg_collection=pg_collection
                    )
                    tokens = batch_result[0]
                    labels = batch_result[1]
                    loss_mask = batch_result[2]
                    attention_mask = batch_result[3]
                    position_ids = batch_result[4]
                except StopIteration:
                    print_rank_0(f"Data exhausted at iteration {iteration}, mb {mb_idx}")
                    break

                if tokens is None:
                    continue

                the_model = model[0] if isinstance(model, list) else model

                forward_args = {
                    "input_ids": tokens,
                    "position_ids": position_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
                output_tensor = the_model(**forward_args)

                if output_tensor is not None and is_writer:
                    per_token_loss = output_tensor.view(-1).float().cpu().numpy()
                    current_mbs = tokens.shape[0]

                    for s in range(current_mbs):
                        global_sample_idx = (
                            iteration * gbs
                            + dp_rank * num_micro_batches_per_iter * mbs
                            + mb_idx * mbs
                            + s
                        )
                        if global_sample_idx >= total_samples:
                            break

                        start = global_sample_idx * seq_length
                        end = start + seq_length
                        token_start = s * seq_length
                        token_end = token_start + seq_length
                        loss_memmap[start:end] = per_token_loss[token_start:token_end]

            sample_counter = (iteration + 1) * gbs
            if iteration % 100 == 0 or iteration == total_iters - 1:
                print_rank_0(f"  Annotation progress: iter {iteration + 1}/{total_iters} ({sample_counter} samples)")

            if is_writer:
                loss_memmap.flush()

    if is_writer:
        loss_memmap.flush()
        del loss_memmap
    print_rank_0(f"Annotation complete. Output: {output_path}")

    if dist.is_initialized():
        dist.barrier()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Rho-loss Annotation")
    parser.add_argument("--config", type=str, required=True, help="Path to annotation YAML config")
    args = parser.parse_args()

    cfg, ycfg, annotation_output, annotation_num_samples = build_annotation_config(args.config)

    if not annotation_output:
        raise ValueError("annotation_output must be set in the YAML config")

    run_annotation(cfg, annotation_output, annotation_num_samples)


if __name__ == "__main__":
    main()
