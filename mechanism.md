# Rho-Loss: Working Mechanism

## Overview

Rho-loss is a training objective that focuses gradient updates on tokens where the model has the most to learn relative to a baseline. It was introduced by the RHO-Loss and Rho-1 papers. The core idea: instead of training on every token equally, compute the *excess loss* (rho loss) for each token — defined as the difference between the target model's CE loss and a reference model's CE loss — then only train on the tokens with the highest excess loss.

Our implementation splits this into three decoupled steps: **annotation**, **postprocessing**, and **training**.

---

## Step 1: Per-Token CE Loss Computation (Annotation)

### What is computed

For each token position in every sample of the training dataset, we compute the **cross-entropy (CE) loss** — the standard next-token prediction loss. This is the raw per-token loss that the GPT model produces in its forward pass (the `output_tensor` from `model(**forward_args)` has shape `[batch_size * seq_length]` and contains one float32 CE loss value per token position).

### How annotation works

The annotation script (`annotate.py`) reuses Megatron-Bridge's `setup()` to initialize distributed training, load model weights from a pretrained checkpoint, and construct the data iterator. It then runs its own forward-only loop (no backward pass, no optimizer step) over the dataset.

Two separate annotation passes are required — one for the **reference model** (e.g. Qwen3-0.6B) and one for the **target model** (e.g. Qwen3-4B). Each pass produces a single output file.

### Storage format

Each annotation pass produces a **flat float32 numpy memmap** file. The file has shape `(num_samples * seq_length,)` and is **sample-indexed**: for sample index `idx`, the per-token losses occupy positions `[idx * seq_length : (idx+1) * seq_length]`.

For example, with 1024 samples and seq_length=4096:
- File size: 1024 × 4096 × 4 bytes = 16 MB
- Tokens 0..4095 belong to sample 0
- Tokens 4096..8191 belong to sample 1
- etc.

### Alignment guarantee

Both annotation passes must use **identical dataset construction parameters** — same data files, same `seq_length`, same `num_samples`, same random seed, and `dataloader_type='single'` (sequential sampler). This ensures that sample index `idx` maps to the same tokens in both the reference and target loss files, because Megatron's `GPTDataset` constructs samples deterministically given identical parameters.

---

## Step 2: Rho Loss and Threshold-Based Mask Generation (Postprocessing)

### What is rho loss

The **rho loss** (also called "excess loss") for each token is defined as:

    rho_loss[t] = target_CE_loss[t] - ref_CE_loss[t]

A positive rho loss means the target model finds the token harder than the reference model — these are the tokens where the target model has the most room to improve. A near-zero or negative rho loss indicates tokens that both models handle similarly, or that the target already handles better.

### How the threshold is applied

The postprocessing script (`compute_rho_mask.py`) loads both loss memmap files, computes the element-wise difference (rho loss), then applies a **percentile-based threshold**:

1. Given a `--top_k_pct` parameter (e.g. 40%), compute the percentile threshold: `threshold = np.percentile(rho_loss, 100 - top_k_pct)`
2. Mark every token where `rho_loss >= threshold` as 1, all others as 0

This produces a binary mask that keeps exactly the top-k% of tokens (those with the highest excess loss).

### Mask storage format

The output mask is a **flat uint8 numpy memmap** file with the same sample-indexed layout as the loss files: shape `(num_samples * seq_length,)`, where each byte is either 0 or 1. For the same 1024-sample example:
- File size: 1024 × 4096 × 1 byte = 4 MB
- Values: 0 (masked out) or 1 (kept for training)

A companion `_stats.txt` file is saved alongside with summary statistics (rho loss min/max/mean/std, threshold value, percentage of tokens kept).

### Why this is a separate step

Decoupling mask generation from annotation means the expensive GPU-intensive annotation (running the model forward) only needs to happen once. The threshold can then be swept cheaply on a login node by re-running `compute_rho_mask.py` with different `--top_k_pct` values without any GPU usage.

---
