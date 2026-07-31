#!/bin/bash
#SBATCH --job-name=val-00-check-deps
#SBATCH --partition=slinky
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --time=00:05:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 00 / TEST 0 — Host tool dependency check
#
# Runs FIRST in this stage (and should run first in the whole suite): confirms
# every host binary the rest of stage 00 depends on is actually installed on
# every allocated node, with a concrete "what package to install" hint,
# BEFORE any of those scripts fail confusingly deep into a run because a
# tool was silently missing.
#
# This is exactly the failure mode that motivated this script: a missing
# `ibstat` on a node made 04_ib_port_link_check.slurm report every HCA as
# CRITICAL (unknown/0 Gb/s) even on a perfectly healthy fabric, because the
# "command not found" error was swallowed by 2>/dev/null deep inside that
# script's per-HCA loop. A tool-presence check up front turns that into a
# clear "ibstat missing on slinky-6 — install infiniband-diags" instead.
#
# Usage:
#   SUITE_ROOT=/path/to/GPU-Cluster-Validation-Suit sbatch --nodes=<N> \
#     stages/00_ground_zero/00_check_dependencies.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="00_ground_zero-00_check_dependencies"
banner "Host tool dependency check — job ${SLURM_JOB_ID:-manual}"
echo " Nodes: ${SLURM_JOB_NODELIST:-?}"

REPORT="${LOG_ROOT}/check_dependencies_ground_zero_${SLURM_JOB_ID:-manual}.tsv"
mkdir -p "${LOG_ROOT}"
echo -e "node\ttool\tfound\trequired\tused_by\tinstall_hint" > "${REPORT}"

# Payload written to a script file (rather than inlined as a `bash -c "..."`
# string) to avoid nested-quoting fragility -- the tool list below has
# parentheses and other punctuation that gets error-prone to escape through
# two layers of shell string interpolation. srun executes this file directly
# with a login shell (-l) so PATH is set up the same way an interactive
# session would see it (see the header comment on why that matters).
PAYLOAD_SCRIPT="${LOG_ROOT}/check_deps_ground_zero_payload.sh"
cat > "$PAYLOAD_SCRIPT" <<'INNEREOF'
#!/bin/bash
HOST=$(hostname -s)

# name|required(yes/no)|used by test|install hint
# required=no tools degrade gracefully in the scripts that use them (they
# report "skipped"/"n/a" rather than a false failure) but are still worth
# flagging so a WARN doesn't come as a surprise later.
TOOLS=(
  "nvidia-smi|yes|01,02,03|Ships with the NVIDIA driver itself, not a separate package -- reinstall/verify the driver install"
  "ibstat|yes|04|infiniband-diags -- run stages/00_ground_zero/00_install_dependencies.slurm to auto-install"
  "timeout|yes|01-04|coreutils -- installed automatically by run_all.sh"
  "grep|yes|00-04|grep -- installed automatically by run_all.sh"
  "ip|yes|cluster discovery|iproute2/iproute -- installed automatically by run_all.sh"
  "ibv_devinfo|no|04 (indirect)|rdma-core or libibverbs-utils (varies by distro, NOT infiniband-diags) -- run stages/00_ground_zero/00_install_dependencies.slurm to auto-install"
  "dcgmi|no|02|datacenter-gpu-manager (NVIDIA DCGM) -- driver-version-sensitive, manual install guidance printed by stages/00_ground_zero/00_install_dependencies.slurm"
  "systemctl|no|03|Part of systemd; expected missing on containerized/k8s-backed nodes (handled gracefully as n/a-no-systemd)"
  "nvidia-fabricmanager|no|03|nvidia-fabricmanager package matching your driver version -- manual install guidance printed by stages/00_ground_zero/00_install_dependencies.slurm"
  "column|no|00-05 report formatting|util-linux (present on almost every distro by default)"
)

for entry in "${TOOLS[@]}"; do
  IFS='|' read -r name required used_by hint <<< "$entry"
  if command -v "$name" >/dev/null 2>&1; then
    found=yes
  else
    found=no
  fi
  echo -e "${HOST}\t${name}\t${found}\t${required}\t${used_by}\t${hint}"
done
INNEREOF
chmod +x "$PAYLOAD_SCRIPT"

srun --ntasks="${SLURM_NNODES:-1}" --ntasks-per-node=1 bash -l "$PAYLOAD_SCRIPT" | tee -a "${REPORT}"

banner "Dependency check summary"
column -t -s $'\t' "${REPORT}" 2>/dev/null || cat "${REPORT}"

MISSING_REQUIRED=$(awk -F'\t' 'NR>1 && $3=="no" && $4=="yes"' "${REPORT}")
MISSING_OPTIONAL=$(awk -F'\t' 'NR>1 && $3=="no" && $4=="no"' "${REPORT}")
MISSING_REQUIRED_COUNT=$(echo "$MISSING_REQUIRED" | grep -c . || true)
MISSING_OPTIONAL_COUNT=$(echo "$MISSING_OPTIONAL" | grep -c . || true)

if [ "$MISSING_REQUIRED_COUNT" -gt 0 ]; then
  error "$MISSING_REQUIRED_COUNT required tool(s) missing:"
  echo "$MISSING_REQUIRED" | awk -F'\t' '{print "  "$1": "$2" missing (used by test "$5") -> install "$6}'
  record_result "$STAGE" FAIL "${MISSING_REQUIRED_COUNT} required tool(s) missing — see ${REPORT}"
  exit 1
fi

if [ "$MISSING_OPTIONAL_COUNT" -gt 0 ]; then
  warn "$MISSING_OPTIONAL_COUNT optional tool(s) missing (later tests will WARN/skip, not fail):"
  echo "$MISSING_OPTIONAL" | awk -F'\t' '{print "  "$1": "$2" missing (used by test "$5") -> install "$6}'
  record_result "$STAGE" WARN "${MISSING_OPTIONAL_COUNT} optional tool(s) missing — see ${REPORT}"
else
  record_result "$STAGE" PASS "all required and optional tools present on every node"
fi

echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
