#!/bin/bash
#SBATCH --job-name=val-03-nemo-mbridge
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --time=00:30:00
#SBATCH --partition=slinky
#SBATCH --exclusive
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 03 / TEST 3 — NeMo Megatron-Bridge multi-node smoke test
#
# Per the nemo-mbridge-multi-node-slurm skill: two-phase srun (a single-
# process `uv sync` to warm the shared cache, then the full multi-node run),
# `--ntasks-per-node=1` with `uv run python -m torch.distributed.run` doing
# the per-node process spawning (NOT `--ntasks-per-node=8` — that causes
# EADDRINUSE port collisions). MASTER_ADDR/PORT and RANK/WORLD_SIZE are
# auto-derived from SLURM env vars by Bridge's initialize.py; do not set
# them manually. `rm -rf nemo_experiments` avoids stale-checkpoint auto-resume.
#
# Validates NeMo/Megatron-Bridge's OWN multi-node Slurm launch path,
# distinct from both the raw Megatron-Core launch (test 1) and NeMo
# AutoModel's PyTorch-native launch (test 4) — training frameworks can
# diverge in how they bootstrap distributed state even on an already-proven-
# healthy fabric.
#
# Required env vars (no defaults — must be set before sbatch):
#   MEGATRON_BRIDGE_ROOT   Path to a Megatron-Bridge checkout on shared
#                          storage (mounted at /opt/Megatron-Bridge in-container).
#   MBRIDGE_RECIPE         Recipe name for `scripts/training/run_recipe.py
#                          --recipe <name>`. Pick the smallest/fastest recipe
#                          your Megatron-Bridge checkout ships (see
#                          `scripts/training/run_recipe.py --help` or the
#                          recipes/ directory) — no default is guessed here.
#
# Overridable env vars:
#   MBRIDGE_TP, MBRIDGE_PP   Parallelism sizes (default 1, 1)
#   MBRIDGE_MBS, MBRIDGE_GBS Micro/global batch size (default 1, 8)
#   MBRIDGE_TRAIN_ITERS      Smoke-test iteration count (default 20)
#
# Usage:
#   MEGATRON_BRIDGE_ROOT=/shared/Megatron-Bridge MBRIDGE_RECIPE=<recipe> \
#     sbatch --nodes=2 stages/03_distributed_training/03_nemo_mbridge_multi_node.slurm
# =============================================================================

set -euo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="03_distributed_training-03_nemo_mbridge_multi_node"

if [ -z "${MEGATRON_BRIDGE_ROOT:-}" ]; then
  error "MEGATRON_BRIDGE_ROOT is required (path to a Megatron-Bridge checkout on shared storage)."
  record_result "$STAGE" FAIL "MEGATRON_BRIDGE_ROOT not set"
  exit 1
fi
if [ -z "${MBRIDGE_RECIPE:-}" ]; then
  error "MBRIDGE_RECIPE is required — pick the smallest/fastest recipe your Megatron-Bridge"
  error "checkout ships (see 'scripts/training/run_recipe.py --help' or the recipes/ directory)."
  record_result "$STAGE" FAIL "MBRIDGE_RECIPE not set"
  exit 1
fi

MBRIDGE_TP="${MBRIDGE_TP:-1}"
MBRIDGE_PP="${MBRIDGE_PP:-1}"
MBRIDGE_MBS="${MBRIDGE_MBS:-1}"
MBRIDGE_GBS="${MBRIDGE_GBS:-8}"
MBRIDGE_TRAIN_ITERS="${MBRIDGE_TRAIN_ITERS:-20}"
WORKDIR="/opt/Megatron-Bridge"

banner "NeMo Megatron-Bridge multi-node smoke test — job ${SLURM_JOB_ID}"
echo " Nodes: ${SLURM_NNODES}  Recipe: ${MBRIDGE_RECIPE}  TP=${MBRIDGE_TP} PP=${MBRIDGE_PP}"

LOG_PATH="${LOG_ROOT}/nemo_mbridge_${SLURM_JOB_ID}.log"
mkdir -p "${LOG_ROOT}"

WANDB_LOGIN_CMD="true"
[ -n "${WANDB_API_KEY}" ] && WANDB_LOGIN_CMD="wandb login ${WANDB_API_KEY}"

TRAIN_CMD="
export CUDA_DEVICE_MAX_CONNECTIONS=1 && \
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1 && \
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
export NCCL_NVLS_ENABLE=0 && \
export HF_HOME=${SUITE_ROOT}/.cache/hf_home && \
export UV_CACHE_DIR=${SUITE_ROOT}/.cache/uv_cache && \
export NEMO_HOME=${SUITE_ROOT}/.cache/nemo && \
${WANDB_LOGIN_CMD} && \
mkdir -p \$NEMO_HOME \$HF_HOME \$UV_CACHE_DIR && \
cd ${WORKDIR} && \
uv sync && \
rm -rf nemo_experiments && \
uv run python -m torch.distributed.run \
  --nproc_per_node=${GPUS_PER_NODE} \
  --nnodes=\${SLURM_JOB_NUM_NODES} \
  --node_rank=\${SLURM_NODEID} \
  scripts/training/run_recipe.py \
  --recipe ${MBRIDGE_RECIPE} \
  model.tensor_model_parallel_size=${MBRIDGE_TP} \
  model.pipeline_model_parallel_size=${MBRIDGE_PP} \
  train.micro_batch_size=${MBRIDGE_MBS} \
  train.global_batch_size=${MBRIDGE_GBS} \
  train.train_iters=${MBRIDGE_TRAIN_ITERS}
"

# Phase 1: single-process uv sync to warm the shared cache.
srun --mpi=pmix -N 1 --ntasks=1 \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${MEGATRON_BRIDGE_ROOT}:${WORKDIR}" \
  --no-container-mount-home \
  bash -c "cd ${WORKDIR} && uv sync"

# Phase 2: full multi-node run (uv sync in TRAIN_CMD is now a fast no-op).
srun --mpi=pmix --no-kill \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${MEGATRON_BRIDGE_ROOT}:${WORKDIR}" \
  --no-container-mount-home \
  bash -c "$TRAIN_CMD" 2>&1 | tee "$LOG_PATH"
RC=${PIPESTATUS[0]}

if [ "$RC" -ne 0 ]; then
  error "Megatron-Bridge smoke test failed (exit ${RC}). Check exit code: 1=Python error,"
  error "9=OOM killed, 143=SIGTERM (timeout/cascade). Find the FIRST failed rank/node before"
  error "chasing downstream NCCL timeouts. See ${LOG_PATH}."
  record_result "$STAGE" FAIL "run_recipe.py exited ${RC} — see ${LOG_PATH}"
  exit "$RC"
fi

LOSS_LINES=$(grep -E "iteration\s+" "$LOG_PATH" | grep -iE "lm loss|reduced_train_loss" | tail -5)
record_result "$STAGE" PASS "recipe '${MBRIDGE_RECIPE}' completed ${MBRIDGE_TRAIN_ITERS} iters — see ${LOG_PATH}"
echo "Losses (last 5):"
echo "${LOSS_LINES:-no loss lines found}"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
