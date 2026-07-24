#!/bin/bash
#SBATCH --job-name=val-03-mcore-smoke
#SBATCH --partition=slinky
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --exclusive
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 03 / TEST 1 — Megatron-Core distributed training smoke test
#
# Per the mcore-run-on-slurm skill: one srun task per node, workers launched
# via `python -m torch.distributed.run` (NOT bare torchrun), MASTER_ADDR from
# the first allocated hostname, NODE_RANK from SLURM_NODEID. Proves real
# Megatron-Core distributed training works end-to-end across >=2 nodes —
# this is the first stage that actually trains something, after ground-zero/
# compute/network stages only checked infrastructure.
#
# A tiny GPT config (4 layers, hidden=512) with Megatron's built-in
# --mock-data (no real dataset needed) and 20 iterations keeps this to a
# ~10-20 minute smoke test, not a real training run.
#
# CUDA_DEVICE_MAX_CONNECTIONS: set to 1 for pre-Blackwell (Hopper/Ampere)
# with TP>1 or CP>1 and non-FSDP — this smoke test defaults to TP=1/PP=1
# (pure data-parallel) so it's left unset by default; override
# MCORE_CUDA_DEVICE_MAX_CONNECTIONS explicitly if you raise TP/CP.
#
# MEGATRON_LM_ROOT (env/paths.env) defaults to a shared cache path and is
# bootstrapped automatically -- if it doesn't exist yet, run:
#   sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm
# Or set MEGATRON_LM_ROOT to an existing checkout instead.
#
# Overridable env vars:
#   MCORE_TP, MCORE_PP        Tensor/pipeline parallel size (default 1, 1)
#   MCORE_TRAIN_ITERS         Smoke-test iteration count (default 20)
#   MCORE_NUM_LAYERS          Model depth (default 4)
#   MCORE_HIDDEN_SIZE         Model width (default 512)
#
# Usage:
#   sbatch --nodes=2 stages/03_distributed_training/01_mcore_smoke_test.slurm
#   MEGATRON_LM_ROOT=/shared/Megatron-LM sbatch --nodes=2 \
#     stages/03_distributed_training/01_mcore_smoke_test.slurm   # use an existing checkout
# =============================================================================

set -euo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="03_distributed_training-01_mcore_smoke_test"

if [ ! -d "${MEGATRON_LM_ROOT}" ]; then
  error "MEGATRON_LM_ROOT (${MEGATRON_LM_ROOT}) does not exist. Run:"
  error "  sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm"
  error "to clone and set it up automatically, or set MEGATRON_LM_ROOT to an existing checkout."
  record_result "$STAGE" FAIL "MEGATRON_LM_ROOT (${MEGATRON_LM_ROOT}) does not exist"
  exit 1
fi

MCORE_TP="${MCORE_TP:-1}"
MCORE_PP="${MCORE_PP:-1}"
MCORE_TRAIN_ITERS="${MCORE_TRAIN_ITERS:-20}"
MCORE_NUM_LAYERS="${MCORE_NUM_LAYERS:-4}"
MCORE_HIDDEN_SIZE="${MCORE_HIDDEN_SIZE:-512}"

NNODES="${SLURM_NNODES}"
torch_dist_env
export WORLD_SIZE=$((NNODES * GPUS_PER_NODE))

if [ -n "${MCORE_CUDA_DEVICE_MAX_CONNECTIONS:-}" ]; then
  export CUDA_DEVICE_MAX_CONNECTIONS="${MCORE_CUDA_DEVICE_MAX_CONNECTIONS}"
fi

banner "Megatron-Core smoke test — job ${SLURM_JOB_ID}"
echo " Nodes: ${NNODES}  GPUs/node: ${GPUS_PER_NODE}  World size: ${WORLD_SIZE}"
echo " TP=${MCORE_TP} PP=${MCORE_PP}  layers=${MCORE_NUM_LAYERS} hidden=${MCORE_HIDDEN_SIZE} iters=${MCORE_TRAIN_ITERS}"

LOG_PATH="${LOG_ROOT}/mcore_smoke_${SLURM_JOB_ID}.log"
mkdir -p "${LOG_ROOT}"

srun --ntasks="${NNODES}" --ntasks-per-node=1 \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${MEGATRON_LM_ROOT}:${MEGATRON_LM_ROOT}" \
  bash -c '
    set -euo pipefail
    cd "'"${MEGATRON_LM_ROOT}"'"
    NODE_RANK=${SLURM_NODEID}
    uv run python -m torch.distributed.run \
      --nnodes='"${NNODES}"' \
      --nproc-per-node='"${GPUS_PER_NODE}"' \
      --node-rank=${NODE_RANK} \
      --master-addr='"${MASTER_ADDR}"' \
      --master-port='"${MASTER_PORT}"' \
      pretrain_gpt.py \
        --num-layers '"${MCORE_NUM_LAYERS}"' \
        --hidden-size '"${MCORE_HIDDEN_SIZE}"' \
        --num-attention-heads 8 \
        --seq-length 512 \
        --max-position-embeddings 512 \
        --micro-batch-size 2 \
        --global-batch-size $(( 2 * '"${WORLD_SIZE}"' / ('"${MCORE_TP}"' * '"${MCORE_PP}"') )) \
        --train-iters '"${MCORE_TRAIN_ITERS}"' \
        --lr 1.0e-4 \
        --tensor-model-parallel-size '"${MCORE_TP}"' \
        --pipeline-model-parallel-size '"${MCORE_PP}"' \
        --mock-data \
        --tokenizer-type NullTokenizer \
        --vocab-size 32000 \
        --bf16 \
        --distributed-backend nccl \
        --use-mcore-models \
        --no-load-optim \
        --no-load-rng \
        --log-interval 1
  ' 2>&1 | tee "$LOG_PATH"
RC=${PIPESTATUS[0]}

if [ "$RC" -ne 0 ]; then
  error "Megatron-Core smoke test failed (exit ${RC}). Scan stderr from EVERY rank, not just rank 0 —"
  error "the earliest non-NCCL Python traceback is usually the root cause; later NCCL timeouts on"
  error "other ranks are downstream symptoms. See ${LOG_PATH}."
  record_result "$STAGE" FAIL "pretrain_gpt.py exited ${RC} — see ${LOG_PATH}"
  exit "$RC"
fi

FINAL_LOSS=$(grep -E 'iteration\s+' "$LOG_PATH" | grep -iE 'lm loss' | tail -1)
record_result "$STAGE" PASS "${MCORE_TRAIN_ITERS} iterations completed across ${WORLD_SIZE} GPUs — ${FINAL_LOSS:-no loss line found}"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
