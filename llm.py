#!/usr/bin/env python3
"""
Megatron-Bridge training script.

Reads training parameters from a YAML config file (--config) with env-var overrides.
Env vars take precedence over YAML values, enabling sweep.sh to override specific params.

Usage:
    torchrun ... llm.py --config /path/to/config.yaml
"""
import argparse
import os
import logging
import io
import sys
from typing import Any
import ast

import yaml

from megatron.bridge.recipes.qwen import qwen3
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.gpt_step import forward_step

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _env(env_var_name: str, default_value: Any = None):
    """Read an env var and coerce to a Python literal."""
    env_value = os.environ.get(env_var_name)
    if env_value is None:
        return default_value

    if env_value.lower() in ('true', 'false'):
        return env_value.lower() == 'true'

    try:
        return ast.literal_eval(env_value)
    except (ValueError, SyntaxError):
        return env_value


def _cfg(yaml_cfg: dict, key: str, env_var: str = None, default: Any = None):
    """
    Resolve a config value with priority: env var > yaml > default.
    If env_var is None, derive it from the key (e.g. 'global_batch_size' -> 'GBS' not done;
    caller must explicitly pass the env var name for sweep-overridable params).
    """
    if env_var:
        env_val = _env(env_var)
        if env_val is not None:
            return env_val
    return yaml_cfg.get(key, default)


def load_config(config_path: str) -> dict:
    """Load a YAML config file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Recipe save
# ---------------------------------------------------------------------------

def save_recipe(cfg: ConfigContainer, recipe_name: str, log_dir: str):
    """Save the recipe to a pseudo-yaml file in the log directory."""
    recipe_dir = os.path.join(log_dir, "recipe")
    os.makedirs(recipe_dir, exist_ok=True)
    recipe_path = os.path.join(recipe_dir, f"{recipe_name}.yaml")

    old_stdout = sys.stdout
    sys.stdout = captured_output = io.StringIO()
    try:
        cfg.to_yaml()
        content = captured_output.getvalue()
    finally:
        sys.stdout = old_stdout

    if not content.strip():
        content = str(cfg)

    with open(recipe_path, "w") as f:
        f.write(content)
    logger.info(f"Saved recipe to {recipe_path}")


# ---------------------------------------------------------------------------
# Build pretrain args from config
# ---------------------------------------------------------------------------

def get_pretrain_args(ycfg: dict):
    """Build pretrain_args and additional_args from the YAML config + env overrides."""
    data_root = _cfg(ycfg, "data_root", "DATA_ROOT", "/mnt/weka/aisg/data/megatron/qwen3")

    # Build train data paths (relative paths under data_root)
    train_data_rel = _cfg(ycfg, "train_data", default=[])
    train_data = [f"{data_root}/{p}" for p in train_data_rel]

    valid_data_rel = _cfg(ycfg, "valid_data", default=None)
    valid_data = [f"{data_root}/{p}" for p in valid_data_rel] if valid_data_rel else None

    # Training duration
    max_duration_in_token = int(float(_cfg(ycfg, "max_duration_in_token", "MAX_DURATION_IN_TOKEN", 5e9)))
    global_batch_size = _cfg(ycfg, "global_batch_size", "GBS", 64)
    micro_batch_size = _cfg(ycfg, "micro_batch_size", "MBS", 4)
    seq_length = _cfg(ycfg, "seq_length", "SEQ_LEN", 4096)
    train_iters = max_duration_in_token // (global_batch_size * seq_length)

    # Learning rate
    lr = _cfg(ycfg, "lr", "LR", 1e-4)
    lr_min = _cfg(ycfg, "lr_min", "LR_MIN", 1e-9)
    warmup_ratio = _cfg(ycfg, "warmup_ratio", "WARMUP_RATIO", 0.1)
    warmup_iters = int(train_iters * warmup_ratio)
    decay_ratio = _cfg(ycfg, "decay_ratio", "DECAY_RATIO", 0.1)
    decay_iters = int(train_iters * decay_ratio)

    # Checkpoint
    pretrain_ckpt = _cfg(ycfg, "pretrain_ckpt", "PRETRAIN_CKPT", True)
    print(f"doing CPT: {pretrain_ckpt}")

    additional_args = {
        "pretrain_ckpt": pretrain_ckpt,
        "decay_iters": decay_iters,
    }

    # MTP settings
    mtp_enabled = _cfg(ycfg, "mtp_enabled", "MTP_ENABLED", True)
    if mtp_enabled:
        additional_args["mtp_num_layers"] = _cfg(ycfg, "mtp_num_layers", "MTP_NUM_LAYERS", 4)
        additional_args["mtp_loss_scaling_factor"] = _cfg(ycfg, "mtp_loss_scaling_factor", "MTP_LOSS_SCALING_FACTOR", 0.3)
        additional_args["freeze_non_mtp"] = _cfg(ycfg, "freeze_non_mtp", "FREEZE_NON_MTP", False)

        if additional_args["freeze_non_mtp"]:
            additional_args["decay_iters"] = 0
        else:
            additional_args["load_optim"] = _cfg(ycfg, "load_optim", default=False)

    pretrain_args = {
        "dir": _env("CKPT_DIR", "./checkpoints/qwen_4b_rholoss_trained"),
        "name": "",
        "data_paths": train_data,
        "train_data_path": None,
        "valid_data_path": valid_data,
        "test_data_path": None,
        "tensor_parallelism": _cfg(ycfg, "tensor_parallelism", "TP", 1),
        "pipeline_parallelism": _cfg(ycfg, "pipeline_parallelism", "PP", 1),
        "context_parallelism": _cfg(ycfg, "context_parallelism", "CP", 1),
        "train_iters": train_iters,
        "global_batch_size": global_batch_size,
        "micro_batch_size": micro_batch_size,
        "seq_length": seq_length,
        "lr": lr,
        "min_lr": lr_min,
        "lr_warmup_iters": warmup_iters,
        "precision_config": _cfg(ycfg, "precision_config", "PRECISION_CONFIG", "bf16_with_fp8_subchannel_scaling_mixed"),
    }

    import pprint
    pprint.pprint(pretrain_args)
    pprint.pprint(additional_args)

    return pretrain_args, additional_args


# ---------------------------------------------------------------------------
# Apply pretrain args to config
# ---------------------------------------------------------------------------

def apply_pretrain_args(cfg, pretrain_args: dict):
    """Apply pretrain_args from YAML to the recipe config."""
    from megatron.bridge.data.loaders import get_blend_and_blend_per_split

    if pretrain_args.get("dir"):
        cfg.checkpoint.save = pretrain_args["dir"]
        cfg.checkpoint.load = pretrain_args["dir"]

    data_paths = pretrain_args.get("data_paths")
    valid_data_path = pretrain_args.get("valid_data_path")
    if data_paths:
        if valid_data_path:
            blend, blend_per_split = get_blend_and_blend_per_split(
                train_data_paths=data_paths,
                valid_data_paths=valid_data_path,
            )
        else:
            blend, blend_per_split = get_blend_and_blend_per_split(
                train_data_paths=data_paths,
                valid_data_paths=data_paths,
            )
        if blend is not None:
            cfg.dataset.blend = blend
        if blend_per_split is not None:
            cfg.dataset.blend = None
            cfg.dataset.split = None
            cfg.dataset.blend_per_split = blend_per_split

    if pretrain_args.get("tensor_parallelism"):
        cfg.model.tensor_model_parallel_size = pretrain_args["tensor_parallelism"]
    if pretrain_args.get("pipeline_parallelism"):
        cfg.model.pipeline_model_parallel_size = pretrain_args["pipeline_parallelism"]
    if pretrain_args.get("context_parallelism"):
        cfg.model.context_parallel_size = pretrain_args["context_parallelism"]

    if pretrain_args.get("train_iters"):
        cfg.train.train_iters = pretrain_args["train_iters"]
    if pretrain_args.get("global_batch_size"):
        cfg.train.global_batch_size = pretrain_args["global_batch_size"]
    if pretrain_args.get("micro_batch_size"):
        cfg.train.micro_batch_size = pretrain_args["micro_batch_size"]
    if pretrain_args.get("seq_length"):
        cfg.model.seq_length = pretrain_args["seq_length"]
        cfg.dataset.seq_length = pretrain_args["seq_length"]

    if pretrain_args.get("lr"):
        cfg.optimizer.lr = pretrain_args["lr"]
    if pretrain_args.get("min_lr"):
        cfg.optimizer.min_lr = pretrain_args["min_lr"]
    if pretrain_args.get("lr_warmup_iters") is not None:
        cfg.scheduler.lr_warmup_iters = pretrain_args["lr_warmup_iters"]

    if pretrain_args.get("precision_config"):
        cfg.mixed_precision = pretrain_args["precision_config"]


# ---------------------------------------------------------------------------
# Apply overrides
# ---------------------------------------------------------------------------

def apply_overrides(cfg, ycfg: dict, additional_args: dict):
    """Apply configuration overrides from YAML config + env vars."""
    weight_decay = float(_cfg(ycfg, "weight_decay", "WEIGHT_DECAY", 1e-12))

    # Checkpoint settings
    if additional_args["pretrain_ckpt"]:
        pretrained_checkpoint = _cfg(ycfg, "pretrained_checkpoint", default=None)
        if pretrained_checkpoint:
            cfg.checkpoint.pretrained_checkpoint = pretrained_checkpoint

    ckpt_interval_in_token = int(float(_cfg(ycfg, "ckpt_interval_in_token", default=2.5e9)))
    gbs = cfg.data.global_batch_size if hasattr(cfg, 'data') else _cfg(ycfg, "global_batch_size", "GBS", 64)
    seq_len = cfg.data.seq_length if hasattr(cfg, 'data') else _cfg(ycfg, "seq_length", "SEQ_LEN", 4096)
    cfg.checkpoint.save_interval = _env("CKPT_INTERVAL", ckpt_interval_in_token // (gbs * seq_len))

    # Optimizer
    optimizer = _cfg(ycfg, "optimizer", "OPTIMIZER", "adam")
    if optimizer == "muon":
        cfg.optimizer.optimizer = "muon"
        cfg.ddp.use_distributed_optimizer = False
        cfg.optimizer.use_distributed_optimizer = False
        cfg.optimizer.muon_use_nesterov = True
    elif optimizer == "adam":
        cfg.optimizer.weight_decay = weight_decay
    else:
        raise ValueError(f"Invalid optimizer: {optimizer}")

    cfg.optimizer.weight_decay = weight_decay

    # Scheduler
    cfg.scheduler.lr_decay_style = _cfg(ycfg, "lr_decay_style", default="WSD")
    cfg.scheduler.lr_wsd_decay_style = _cfg(ycfg, "lr_wsd_decay_style", default="minus_sqrt")
    cfg.scheduler.lr_wsd_decay_iters = additional_args["decay_iters"]

    # Evaluation
    if cfg.dataset.blend_per_split is None:
        cfg.dataset.split = _cfg(ycfg, "dataset_split", default="999,1,0")
    cfg.dataset.multiple_validation_sets = _cfg(ycfg, "multiple_validation_sets", default=True)
    # cfg.validation.eval_interval = _cfg(ycfg, "eval_interval", "USER_EVAL_INTERVAL", 1000)
    # cfg.validation.eval_iters = _cfg(ycfg, "eval_iters", "USER_EVAL_ITERS", 100)
    # cfg.validation.val_global_batch_size = _cfg(ycfg, "val_global_batch_size", default=32)
    # cfg.validation.val_micro_batch_size = _cfg(ycfg, "val_micro_batch_size", default=4)
    # Handle Megatron version differences (validation vs validate)
    val_cfg = getattr(cfg, 'validate', getattr(cfg, 'validation', None))
    if val_cfg is not None:
        val_cfg.eval_interval = _cfg(ycfg, "eval_interval", "USER_EVAL_INTERVAL", 1000)
        val_cfg.eval_iters = _cfg(ycfg, "eval_iters", "USER_EVAL_ITERS", 100)
        val_cfg.val_global_batch_size = _cfg(ycfg, "val_global_batch_size", default=32)
        val_cfg.val_micro_batch_size = _cfg(ycfg, "val_micro_batch_size", default=4)
        
    cfg.dataset.dataloader_type = _cfg(ycfg, "dataloader_type", default="cyclic")
    cfg.dataset.num_workers = _cfg(ycfg, "num_workers", default=8)
    cfg.dataset.pin_memory = _cfg(ycfg, "pin_memory", default=True)
    cfg.dataset.val_num_workers = _cfg(ycfg, "val_num_workers", default=0)
    cfg.dataset.val_pin_memory = _cfg(ycfg, "val_pin_memory", default=False)
    cfg.dataset.val_persistent_workers = _cfg(ycfg, "val_persistent_workers", default=False)

    # Rho-loss masking and filtering
    cfg.train.rho_masking = _cfg(ycfg, "rho_masking", default=False)
    cfg.train.rho_mask_path = _cfg(ycfg, "rho_mask_path", default=None)
    cfg.train.rho_filtering = _cfg(ycfg, "rho_filtering", default=False)
    cfg.train.rho_filter_path = _cfg(ycfg, "rho_filter_path", default=None)

    # MTP
    cfg.model.mtp_enabled = _cfg(ycfg, "mtp_enabled", "MTP_ENABLED", True)
    if cfg.model.mtp_enabled:
        cfg.model.mtp_num_layers = additional_args["mtp_num_layers"]
        cfg.model.mtp_loss_scaling_factor = additional_args["mtp_loss_scaling_factor"]
        print(f"MTP is enabled with {cfg.model.mtp_num_layers} layers")
        cfg.model.freeze_non_mtp = additional_args["freeze_non_mtp"]
        print(f"freezing non-MTP modules: {cfg.model.freeze_non_mtp}")

        if cfg.model.freeze_non_mtp:
            print("Freeze main trunk")
        else:
            cfg.checkpoint.load_optim = additional_args["load_optim"]
            print("Train MTP and trunk together")
    else:
        print("MTP is disabled")

    # Logging
    cfg.logger.log_throughput = True
    cfg.logger.log_progress = True
    cfg.logger.wandb_project = _env("WANDB_PROJECT", _cfg(ycfg, "wandb_project", default="yuli_test"))
    cfg.logger.wandb_exp_name = _env("WANDB_EXP_NAME", "bash")
    cfg.logger.wandb_save_dir = _env("CKPT_DIR", "/mnt/weka/aisg/checkpoint_mb/test/bash")
    cfg.logger.log_l2_norm_grad_to_tensorboard = True
    cfg.logger.log_memory_to_tensorboard = True
    cfg.logger.log_params_norm = True
    cfg.logger.log_runtime_to_tensorboard = True
    cfg.logger.log_throughput_to_tensorboard = True
    cfg.logger.throughput_window_size = 20
    cfg.logger.runtime_time_unit = "hours"

    return cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Megatron-Bridge Training")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    args = parser.parse_args()

    # Load YAML config
    ycfg = load_config(args.config)
    log_dir = _env("LOG_DIR", "./logs")

    # Get recipe
    recipe_name = _cfg(ycfg, "model_recipe", "SIZE", "qwen3_4b")
    config_func = getattr(qwen3, f"{recipe_name}_pretrain_config")

    # Save original recipe
    original_cfg = config_func()
    save_recipe(original_cfg, "original", log_dir)

    # Build pretrain args and apply
    pretrain_args, additional_args = get_pretrain_args(ycfg)
    cfg = config_func()

    # Apply pretrain_args to cfg
    apply_pretrain_args(cfg, pretrain_args)

    # Apply overrides
    apply_overrides(cfg, ycfg, additional_args)
    save_recipe(cfg, "override", log_dir)

    # Start training
    logger.info("Starting pretraining...")
    pretrain(config=cfg, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
