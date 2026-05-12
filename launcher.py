"""
Rho-Loss Launcher

Submits Megatron-Bridge jobs to SLURM for either:
  - Annotation mode (--annotation): runs annotate.py to compute per-token CE losses
  - Training mode (default): runs llm.py for rho-masked training

Supports both batch submission (sbatch) and interactive execution (--interactive).

Usage:
    Batch annotation:
        python launcher.py --annotation

    Batch training:
        python launcher.py

    Interactive annotation:
        python launcher.py --annotation --interactive

    Interactive training:
        python launcher.py --interactive
"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

# ==================== CONFIGURATION ====================

# === Slurm Resources ===
NODES = 2
GPUS = 2

# === Node Selection ===
INCLUDE_NODES = "smc-pod-[2-3,5,8-18]"
EXCLUDE_NODES = ""
PARTITION = ""

# === Paths ===
SHARED_FS_DIR = "/mnt/weka/aisg"

SQSH_IMAGE = f"{SHARED_FS_DIR}/sqsh/nemo:25.11.nemotron_3_nano.sqsh"

SOURCE_DIR = f"{SHARED_FS_DIR}/source_files"
MEGATRON_LM_DIR = f"{SOURCE_DIR}/megatron_yuli"
MEGATRON_BRIDGE_DIR = f"{SOURCE_DIR}/megatron-bridge_yuli/src"
EO_DIR = "/mnt/weka/aisg/users/karthik/test_muon_mb_v2/Emerging-Optimizers"

SCRIPT_DIR = Path(__file__).resolve().parent        # rholoss/
PARENT_SCRIPTS_DIR = SCRIPT_DIR.parent              # scripts/
REPO_ROOT = PARENT_SCRIPTS_DIR.parent               # megatron_bridge/

ANNOTATE_PY = SCRIPT_DIR / "annotate.py"
LLM_PY = PARENT_SCRIPTS_DIR / "llm.py"
LLM_PY_COPY = LLM_PY  # always copied to LOG_DIR so annotate.py can import it
DATA_CONFIG = REPO_ROOT / "configs" / "data_config.yaml"
CALC_PROPORTION = REPO_ROOT / "configs" / "calc_proportion.py"

LOG_ROOT = str(SCRIPT_DIR / "logs")

WANDB_PROJECT = "CPT_Experiments_2025_LLM"
SWEEP_NAME = "rholoss"

# === Config Files ===
ANNOTATION_CONFIGS = [
    str(REPO_ROOT / "configs" / "rholoss_annotate_ref.yaml"),
    str(REPO_ROOT / "configs" / "rholoss_annotate_target.yaml"),
]

TRAIN_CONFIGS = [
    str(REPO_ROOT / "configs" / "rholoss_train.yaml"),
]


# ==================== SBATCH TEMPLATE ====================

SBATCH_SCRIPT_TEMPLATE = '''#!/bin/bash

#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:{gpus}
#SBATCH --time=1440:00:00
#SBATCH --output={log_root}/{sweep_name}/{job_name}/%j/slurm.log
#SBATCH --error={log_root}/{sweep_name}/{job_name}/%j/slurm.log
{optional_sbatch_directives}

set -eoux pipefail

# ---- Shared Filesystem ----
export SHARED_FS_DIR="{shared_fs_dir}"
export SWEEP_NAME="{sweep_name}"
export LOG_ROOT="{log_root}"
export LOG_DIR="${{LOG_ROOT}}/${{SWEEP_NAME}}/${{SLURM_JOB_NAME}}/${{SLURM_JOB_ID}}"
export CKPT_DIR="${{SHARED_FS_DIR}}/checkpoint_mb/${{SWEEP_NAME}}/${{SLURM_JOB_NAME}}"
export NEMO_HOME=${{SHARED_FS_DIR}}/.cache/nemo
export NEMO_MODELS_CACHE=${{SHARED_FS_DIR}}/.cache/nemo/models

[ -d $LOG_DIR ] || mkdir -p $LOG_DIR
cp "$0" $LOG_DIR/launch.slurm

# ---- Container and Source Overrides ----
export sqsh_dir="{sqsh_image}"
export megatron_lm_dir="{megatron_lm_dir}"
export megatron_bridge_dir="{megatron_bridge_dir}"
export eo_dir="{eo_dir}"
export TOKENIZERS_PARALLELISM=false

# ---- NCCL / GLOO / Triton ----
export NCCL_DEBUG=INFO
export NCCL_DEBUG_FILE="${{LOG_DIR}}/nccl/$(hostname).log"
export NCCL_TIMEOUT=1800
export TORCH_HOME=${{SHARED_FS_DIR}}/.cache/torch
mkdir -p "${{LOG_DIR}}/nccl"
export GLOO_SOCKET_IFNAME=ib1
export TRITON_CACHE_DIR="/tmp/cache_${{USER}}/triton"
[ -d $TRITON_CACHE_DIR ] || mkdir -p $TRITON_CACHE_DIR

# ---- Credentials and Caches ----
module load nccl
export HF_HOME=${{SHARED_FS_DIR}}/.cache/huggingface
source "${{HOME}}/.wandb"
source "${{HOME}}/.hf_token"

# ---- W&B ----
export WANDB_PROJECT="{wandb_project}"
export WANDB_RUN_GROUP="${{SWEEP_NAME}}"
export WANDB_EXP_NAME="${{SLURM_JOB_NAME}}-${{SLURM_JOB_ID}}"

# ---- Distributed Info ----
gpus_per_node=$SLURM_GPUS_ON_NODE
num_node=${{SLURM_JOB_NUM_NODES}}
world_size=$(( $gpus_per_node * $num_node ))
master_addr=$(scontrol show hostnames ${{SLURM_JOB_NODELIST}} | head -n 1)
master_port=$((10000 + $RANDOM % 9000))

# ---- Copy artifacts ----
cp "{launcher_py}" $LOG_DIR/launcher.py
cp "{entrypoint_py}" $LOG_DIR/{entrypoint_basename}
cp "{llm_py}" $LOG_DIR/llm.py
cp "{config_file}" $LOG_DIR/config.yaml
[ -f "{data_config}" ] && cp "{data_config}" $LOG_DIR/data_config.yaml
[ -f "{calc_proportion}" ] && cp "{calc_proportion}" $LOG_DIR/calc_proportion.py
chmod +rx $LOG_DIR/*

mkdir -p ${{LOG_DIR}}/envvar
printenv | sort > ${{LOG_DIR}}/envvar/EnvVar_hostOS.log

# ---- Container Launch ----
container_mounts=("${{SHARED_FS_DIR}}")
HOST_VARS=$(sed 's/ \\{{1,\\}}/,/g' <<<"${{!NCCL*}} ${{!NVTE*}} ${{!FI*}} ENROOT_DATA_PATH SLURM_NODEID SLURMD_NODENAME")
container_mounts_str=$(IFS=,; echo "${{container_mounts[*]}}")

srun_args=" \\
    --nodes=${{num_node}} \\
    --ntasks-per-node=1 \\
    --overlap \\
    --export=All \\
    --container-image=${{sqsh_dir}} \\
    --container-mounts=${{container_mounts_str}} \\
    --container-env=${{HOST_VARS}} \\
    --container-writable \\
    --container-workdir=$(pwd) \\
    --wait=60 \\
    --kill-on-bad-exit=1 \\
    "

# ---- Inner Launch Command ----
launch_cmd="\\
    export PYTHONPATH=${{megatron_bridge_dir}}:${{megatron_lm_dir}}:${{eo_dir}}:${{PYTHONPATH:-}} && \\
    export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 && \\
    export CUDA_DEVICE_MAX_CONNECTIONS=1 && \\
    export TORCHELASTIC_EXIT_TIMEOUT=120 && \\
    env | sort > ${{LOG_DIR}}/envvar/EnvVar_container.log && \\
    torchrun \\
        --nnodes ${{num_node}} \\
        --node_rank \\$SLURM_NODEID \\
        --nproc_per_node ${{gpus_per_node}} \\
        --rdzv_endpoint ${{master_addr}}:${{master_port}} \\
        --rdzv_backend static \\
        --rdzv_conf timeout=120,endpoint_timeout=120 \\
        ${{LOG_DIR}}/{entrypoint_basename} --config ${{LOG_DIR}}/config.yaml \\
    2>&1 | tee ${{LOG_DIR}}/\\$(echo \\$SLURMD_NODENAME | sed 's/^smc-pod-//')_python\\$([ \\$SLURM_NODEID -eq $((num_node - 1)) ] && echo _master || echo '').log \\
    "

srun ${{srun_args}} --jobid ${{SLURM_JOB_ID}} bash -c "${{launch_cmd}}"
'''


# ==================== SUBMISSION LOGIC ====================

def build_optional_sbatch_directives() -> str:
    directives = []
    if PARTITION:
        directives.append(f"#SBATCH --partition={PARTITION}")
    if INCLUDE_NODES:
        directives.append(f"#SBATCH --nodelist={INCLUDE_NODES}")
    if EXCLUDE_NODES:
        directives.append(f"#SBATCH --exclude={EXCLUDE_NODES}")
    return "\n".join(directives)


def _build_script_content(config: str, *, annotation: bool = False) -> tuple[str, str]:
    config_path = Path(config)
    job_name = config_path.stem

    (Path(LOG_ROOT) / SWEEP_NAME / job_name).mkdir(parents=True, exist_ok=True)

    entrypoint = ANNOTATE_PY if annotation else LLM_PY
    optional_directives = build_optional_sbatch_directives()

    script_content = SBATCH_SCRIPT_TEMPLATE.format(
        nodes=NODES,
        gpus=GPUS,
        shared_fs_dir=SHARED_FS_DIR,
        sweep_name=SWEEP_NAME,
        sqsh_image=SQSH_IMAGE,
        megatron_lm_dir=MEGATRON_LM_DIR,
        megatron_bridge_dir=MEGATRON_BRIDGE_DIR,
        eo_dir=EO_DIR,
        log_root=LOG_ROOT,
        job_name=job_name,
        config_file=str(config_path),
        entrypoint_py=str(entrypoint),
        entrypoint_basename=entrypoint.name,
        llm_py=str(LLM_PY),
        launcher_py=str(Path(__file__).resolve()),
        data_config=str(DATA_CONFIG),
        calc_proportion=str(CALC_PROPORTION),
        wandb_project=WANDB_PROJECT,
        optional_sbatch_directives=optional_directives,
    )
    return job_name, script_content


def submit_job(config: str, *, interactive: bool = False, annotation: bool = False):
    job_name, script_content = _build_script_content(config, annotation=annotation)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".slurm", delete=False) as f:
        f.write(script_content)
        script_path = f.name

    mode_label = "annotation" if annotation else "training"

    if interactive:
        assert "SLURM_JOB_ID" in os.environ, (
            "--interactive requires an active SLURM allocation "
            "(SLURM_JOB_ID not found in environment)"
        )

        slurm_job_id = os.environ["SLURM_JOB_ID"]
        print(
            f"Running {mode_label} '{job_name}' interactively in SLURM job {slurm_job_id} "
            f"(LOG_DIR will be {LOG_ROOT}/{SWEEP_NAME}/{job_name}/{slurm_job_id}/)"
        )

        env = os.environ.copy()
        env["SLURM_JOB_NAME"] = job_name

        result = subprocess.run(["bash", script_path], env=env)
        Path(script_path).unlink()

        if result.returncode != 0:
            print(f"  FAILED with exit code {result.returncode}")
        else:
            print("  Done.")
    else:
        print(f"Submitting {mode_label} '{job_name}' (LOG_DIR will be {LOG_ROOT}/{SWEEP_NAME}/{job_name}/<job_id>/)")
        result = subprocess.run(
            ["sbatch", "--job-name", job_name, script_path],
            capture_output=True,
            text=True,
        )
        Path(script_path).unlink()

        if result.returncode == 0:
            print(f"  OK: {result.stdout.strip()}")
        else:
            print(f"  ERROR: {result.stderr.strip()}")


def print_config_summary(annotation: bool):
    mode = "Annotation" if annotation else "Training"
    print("=" * 60)
    print(f"Rho-Loss {mode} Job Submission")
    print("=" * 60)
    print(f"  Nodes: {NODES}  |  GPUs: {GPUS}")
    print(f"  Partition: {PARTITION or '(default)'}")
    print(f"  Include nodes: {INCLUDE_NODES or '(any)'}")
    print(f"  Exclude nodes: {EXCLUDE_NODES or '(none)'}")
    print(f"  Container: {Path(SQSH_IMAGE).name}")
    print(f"  Sweep: {SWEEP_NAME}")
    print("=" * 60)
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rho-Loss Launcher")
    parser.add_argument(
        "--annotation",
        action="store_true",
        help="Run annotation mode (compute per-token CE losses) instead of training",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run inside an existing SLURM allocation instead of submitting via sbatch",
    )
    args = parser.parse_args()

    configs = ANNOTATION_CONFIGS if args.annotation else TRAIN_CONFIGS

    if not configs:
        print("No configs specified!")
        print("Add config file paths to ANNOTATION_CONFIGS or TRAIN_CONFIGS.")
        exit(1)

    print_config_summary(args.annotation)

    mode = "interactive" if args.interactive else "batch"
    print(f"Launching {len(configs)} job(s) in {mode} mode...\n")
    for config in configs:
        submit_job(config, interactive=args.interactive, annotation=args.annotation)
    print("\nDone!")
