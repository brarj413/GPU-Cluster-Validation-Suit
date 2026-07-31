#!/bin/bash
#SBATCH --job-name=val-03-install-deps
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err

# Installs only safe host tools needed to bootstrap shared framework checkouts.
# Slurm, Pyxis/Enroot, PMIx, drivers, and container contents are deliberately
# outside this installer because they require cluster-administrator policy.

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="03_distributed_training-00_install_dependencies"
banner "Installing training bootstrap host dependencies — job ${SLURM_JOB_ID:-manual}"

srun --ntasks=1 --ntasks-per-node=1 \
  bash -l "${SUITE_ROOT}/common/install_host_dependencies.sh" \
  "git|git|yes|framework checkout bootstrap" \
  "python3|python3|yes|host-side performance recommendation"
RC=$?

if [ "$RC" -ne 0 ]; then
  record_result "$STAGE" FAIL "git could not be installed/verified — see job log"
  exit "$RC"
fi

ok "Training bootstrap host dependencies are present."
record_result "$STAGE" PASS "git installed/verified"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
