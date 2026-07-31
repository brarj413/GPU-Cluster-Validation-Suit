#!/bin/bash
#SBATCH --job-name=val-03-bootstrap-checkouts
#SBATCH --partition=slinky
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:45:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 03 — Bootstrap training framework checkouts (Megatron-LM,
# Megatron-Bridge, NeMo AutoModel)
#
# Run automatically by run_all.sh before stages 03–05 unless
# --no-auto-install is passed. It can also be submitted directly:
#
#   sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm
#
# After it completes, MEGATRON_LM_ROOT / MEGATRON_BRIDGE_ROOT / AUTOMODEL_ROOT
# (env/paths.env, default under CHECKOUTS_ROOT) point at real, dependency-
# synced checkouts, and every script in stages 03/04/05 that uses them will
# find them with ZERO manual configuration -- no more per-run
# MEGATRON_LM_ROOT=... exports needed unless you want to override.
#
# Clones are idempotent. Successful dependency syncs leave a local marker and
# are skipped on later runs; set FORCE_BOOTSTRAP_SYNC=1 to resync.
#   - MEGATRON_LM_ROOT      <- https://github.com/NVIDIA/Megatron-LM
#   - MEGATRON_BRIDGE_ROOT  <- https://github.com/NVIDIA-NeMo/Megatron-Bridge
#   - AUTOMODEL_ROOT        <- https://github.com/NVIDIA-NeMo/Automodel
#
# Does NOT set AUTOMODEL_ENTRYPOINT or AUTOMODEL_BASE_RECIPE for you --
# those name a SPECIFIC recipe script/config inside the Automodel checkout
# and genuinely can't be guessed; after this runs, look under
# ${AUTOMODEL_ROOT}/recipes/ or .../examples/ and set them yourself (see
# stages/03_distributed_training/04_nemo_automodel_distributed.slurm's header).
#
# Override MEGATRON_LM_REPO_URL / MEGATRON_BRIDGE_REPO_URL / AUTOMODEL_REPO_URL
# to clone from a fork or an internal mirror instead.
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="03_distributed_training-00_bootstrap_checkouts"

MEGATRON_LM_REPO_URL="${MEGATRON_LM_REPO_URL:-https://github.com/NVIDIA/Megatron-LM.git}"
MEGATRON_BRIDGE_REPO_URL="${MEGATRON_BRIDGE_REPO_URL:-https://github.com/NVIDIA-NeMo/Megatron-Bridge.git}"
AUTOMODEL_REPO_URL="${AUTOMODEL_REPO_URL:-https://github.com/NVIDIA-NeMo/Automodel.git}"

banner "Bootstrapping training framework checkouts — job ${SLURM_JOB_ID:-manual}"
echo " Megatron-LM:     ${MEGATRON_LM_ROOT}  <-  ${MEGATRON_LM_REPO_URL}"
echo " Megatron-Bridge: ${MEGATRON_BRIDGE_ROOT}  <-  ${MEGATRON_BRIDGE_REPO_URL}"
echo " Automodel:       ${AUTOMODEL_ROOT}  <-  ${AUTOMODEL_REPO_URL}"

mkdir -p "${CHECKOUTS_ROOT}"
FAIL_COUNT=0

# --- Clone step (runs directly, on whichever node the batch script lands on;
# needs outbound network/git access -- same assumption install_dependencies
# already makes for apt/dnf/yum repo access). -------------------------------
clone_if_missing() {
  local dir="$1" url="$2" name="$3"
  if [ -d "$dir" ] && [ -n "$(ls -A "$dir" 2>/dev/null)" ]; then
    ok "${name}: ${dir} already exists, skipping clone"
    return 0
  fi
  log "${name}: cloning ${url} -> ${dir}"
  if git clone --depth 1 "$url" "$dir"; then
    ok "${name}: cloned"
    return 0
  else
    error "${name}: git clone failed — confirm outbound network/git access from this node"
    error "and that ${url} is reachable, or set the matching *_REPO_URL to a mirror."
    return 1
  fi
}

clone_if_missing "$MEGATRON_LM_ROOT" "$MEGATRON_LM_REPO_URL" "Megatron-LM" || FAIL_COUNT=$((FAIL_COUNT + 1))
clone_if_missing "$MEGATRON_BRIDGE_ROOT" "$MEGATRON_BRIDGE_REPO_URL" "Megatron-Bridge" || FAIL_COUNT=$((FAIL_COUNT + 1))
clone_if_missing "$AUTOMODEL_ROOT" "$AUTOMODEL_REPO_URL" "Automodel" || FAIL_COUNT=$((FAIL_COUNT + 1))

if [ "$FAIL_COUNT" -gt 0 ]; then
  error "One or more clones failed — skipping dependency sync for the missing checkout(s)."
fi

# --- Dependency sync, inside the training container -------------------------
# Each checkout's own required extras/sync command, per the skills this
# suite's other scripts already follow (mcore-run-on-slurm: `uv sync --extra
# training`; nemo-mbridge-multi-node-slurm: plain `uv sync`). Automodel's own
# README documents a plain `pip3 install -e .`; try `uv sync` first for
# consistency with how 04_nemo_automodel_distributed.slurm launches it, and
# fall back to pip if the checkout has no uv-compatible lockfile.
sync_payload() {
  local dir="$1" cmd="$2"
  [ ! -d "$dir" ] && return 1
  srun --overlap --ntasks=1 \
    --container-image="${MEGATRON_IMAGE}" \
    --container-name="${MEGATRON_CONTAINER_NAME}" \
    --container-mounts="${CONTAINER_MOUNTS},${dir}:${dir}" \
    bash -c "cd '${dir}' && ${cmd}"
}

sync_needed() {
  [ "${FORCE_BOOTSTRAP_SYNC:-0}" = 1 ] || [ ! -f "$1/.gpu-validation-suite-sync-ok" ]
}

mark_synced() {
  touch "$1/.gpu-validation-suite-sync-ok"
}

if [ -d "$MEGATRON_LM_ROOT" ] && sync_needed "$MEGATRON_LM_ROOT"; then
  log "Syncing Megatron-LM dependencies (uv sync --extra training)..."
  sync_payload "$MEGATRON_LM_ROOT" "uv sync --extra training" \
    && { mark_synced "$MEGATRON_LM_ROOT"; ok "Megatron-LM deps synced"; } \
    || { error "Megatron-LM uv sync failed — see output above"; FAIL_COUNT=$((FAIL_COUNT + 1)); }
elif [ -d "$MEGATRON_LM_ROOT" ]; then
  ok "Megatron-LM dependencies already synced"
fi

if [ -d "$MEGATRON_BRIDGE_ROOT" ] && sync_needed "$MEGATRON_BRIDGE_ROOT"; then
  log "Syncing Megatron-Bridge dependencies (uv sync)..."
  sync_payload "$MEGATRON_BRIDGE_ROOT" "uv sync" \
    && { mark_synced "$MEGATRON_BRIDGE_ROOT"; ok "Megatron-Bridge deps synced"; } \
    || { error "Megatron-Bridge uv sync failed — see output above"; FAIL_COUNT=$((FAIL_COUNT + 1)); }
elif [ -d "$MEGATRON_BRIDGE_ROOT" ]; then
  ok "Megatron-Bridge dependencies already synced"
fi

if [ -d "$AUTOMODEL_ROOT" ] && sync_needed "$AUTOMODEL_ROOT"; then
  log "Syncing Automodel dependencies (uv sync, falling back to pip3 install -e .)..."
  sync_payload "$AUTOMODEL_ROOT" "uv sync || pip3 install -e ." \
    && { mark_synced "$AUTOMODEL_ROOT"; ok "Automodel deps synced"; } \
    || { error "Automodel dependency sync failed — see output above"; FAIL_COUNT=$((FAIL_COUNT + 1)); }
elif [ -d "$AUTOMODEL_ROOT" ]; then
  ok "Automodel dependencies already synced"
fi

banner "Bootstrap summary"
if [ "$FAIL_COUNT" -gt 0 ]; then
  error "${FAIL_COUNT} step(s) failed — see output above."
  record_result "$STAGE" FAIL "${FAIL_COUNT} clone/sync step(s) failed — see job log"
  exit 1
fi

ok "All three checkouts present and dependency-synced."
echo
echo "Still required before running 04_nemo_automodel_distributed.slurm:"
echo "  Look under ${AUTOMODEL_ROOT}/recipes/ or .../examples/ and set"
echo "  AUTOMODEL_ENTRYPOINT and AUTOMODEL_BASE_RECIPE yourself (see that"
echo "  script's header comment) -- these name a specific recipe and can't"
echo "  be guessed."
record_result "$STAGE" PASS "Megatron-LM, Megatron-Bridge, and Automodel checked out and synced"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
