#!/bin/bash
#SBATCH --job-name=val-03-nemo-automodel
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --time=00:20:00
#SBATCH --partition=slinky
#SBATCH --exclusive
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 03 / TEST 4 — NeMo AutoModel distributed PyTorch training smoke test
#
# Per the nemo-automodel-distributed-training skill: all parallelism goes
# through a single MeshContext built from the YAML `distributed:` section.
# For a multi-node LAUNCH-MECHANICS smoke test (as opposed to a parallelism-
# tuning exercise), the recommended shape is `strategy: fsdp2` with
# tp_size=pp_size=cp_size=ep_size=1 — pure data parallelism, dp_size is
# auto-inferred as world_size, no NVLink-domain or _pp_plan constraints to
# worry about. See automodel_smoke_distributed.yaml (sourced alongside this
# script) for that override block.
#
# This validates NeMo AutoModel's OWN PyTorch-native distributed launch path
# — distinct from Megatron-Core (test 1) and Megatron-Bridge (test 3), which
# bootstrap distributed state differently even on an already-proven fabric.
#
# AUTOMODEL_ROOT (env/paths.env) defaults to a shared cache path and is
# bootstrapped automatically -- if it doesn't exist yet, run:
#   sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm
#
# Still required (no default — genuinely can't be guessed, checkout- and
# recipe-specific; look under ${AUTOMODEL_ROOT}/recipes/ or .../examples/
# after bootstrapping):
#   AUTOMODEL_ENTRYPOINT     Training entrypoint script, relative to AUTOMODEL_ROOT.
#   AUTOMODEL_BASE_RECIPE    Base recipe YAML (relative to AUTOMODEL_ROOT)
#                            to smoke-test; pick the smallest/fastest one
#                            your checkout ships.
#
# Overridable env vars:
#   AUTOMODEL_HF_MODEL   HF model id for the smoke test (default: a small
#                        public, non-gated model — override for your recipe
#                        if it expects a specific model)
#
# Usage:
#   AUTOMODEL_ENTRYPOINT=recipes/llm/finetune.py \
#   AUTOMODEL_BASE_RECIPE=recipes/llm/llama3_2_1b.yaml \
#     sbatch --nodes=2 stages/03_distributed_training/04_nemo_automodel_distributed.slurm
# =============================================================================

set -euo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="03_distributed_training-04_nemo_automodel_distributed"

if [ ! -d "${AUTOMODEL_ROOT}" ]; then
  error "AUTOMODEL_ROOT (${AUTOMODEL_ROOT}) does not exist. Run:"
  error "  sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm"
  error "to clone and set it up automatically, or set AUTOMODEL_ROOT to an existing checkout."
  record_result "$STAGE" FAIL "AUTOMODEL_ROOT (${AUTOMODEL_ROOT}) does not exist"
  exit 1
fi

for var in AUTOMODEL_ENTRYPOINT AUTOMODEL_BASE_RECIPE; do
  if [ -z "${!var:-}" ]; then
    error "${var} is required — see this script's header comment for what it should point to."
    record_result "$STAGE" FAIL "${var} not set"
    exit 1
  fi
done

AUTOMODEL_HF_MODEL="${AUTOMODEL_HF_MODEL:-HuggingFaceTB/SmolLM2-135M}"
DISTRIBUTED_OVERRIDE="${SUITE_ROOT}/stages/03_distributed_training/automodel_smoke_distributed.yaml"
NNODES="${SLURM_NNODES}"
torch_dist_env

banner "NeMo AutoModel distributed smoke test — job ${SLURM_JOB_ID}"
echo " Nodes: ${NNODES}  Entrypoint: ${AUTOMODEL_ENTRYPOINT}  Base recipe: ${AUTOMODEL_BASE_RECIPE}"
echo " Model: ${AUTOMODEL_HF_MODEL}"

LOG_PATH="${LOG_ROOT}/nemo_automodel_${SLURM_JOB_ID}.log"
mkdir -p "${LOG_ROOT}"

srun --ntasks="${NNODES}" --ntasks-per-node=1 \
  --container-image="${MEGATRON_IMAGE}" \
  --container-name="${MEGATRON_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${AUTOMODEL_ROOT}:${AUTOMODEL_ROOT},${DISTRIBUTED_OVERRIDE}:${DISTRIBUTED_OVERRIDE}" \
  bash -c '
    set -euo pipefail
    cd "'"${AUTOMODEL_ROOT}"'"
    NODE_RANK=${SLURM_NODEID}
    uv run python -m torch.distributed.run \
      --nnodes='"${NNODES}"' \
      --nproc-per-node='"${GPUS_PER_NODE}"' \
      --node-rank=${NODE_RANK} \
      --master-addr='"${MASTER_ADDR}"' \
      --master-port='"${MASTER_PORT}"' \
      '"${AUTOMODEL_ENTRYPOINT}"' \
        --config '"${AUTOMODEL_BASE_RECIPE}"' \
        --config-overrides '"${DISTRIBUTED_OVERRIDE}"' \
        model.pretrained_model_name_or_path='"${AUTOMODEL_HF_MODEL}"'
  ' 2>&1 | tee "$LOG_PATH"
RC=${PIPESTATUS[0]}

if [ "$RC" -ne 0 ]; then
  error "NeMo AutoModel smoke test failed (exit ${RC}). Verification per the skill: exit 0,"
  error "finite loss, no NCCL timeout, log output matching the expected TP/PP/CP/EP sizes"
  error "(this smoke test expects all of them =1, dp_size=world_size). See ${LOG_PATH}."
  record_result "$STAGE" FAIL "training exited ${RC} — see ${LOG_PATH}"
  exit "$RC"
fi

record_result "$STAGE" PASS "recipe '${AUTOMODEL_BASE_RECIPE}' completed across ${NNODES} nodes — see ${LOG_PATH}"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
