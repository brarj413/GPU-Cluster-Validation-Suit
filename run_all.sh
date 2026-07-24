#!/bin/bash
# =============================================================================
# run_all.sh — staged orchestrator for the NVIDIA GPU multi-node training
# validation suite.
#
# Submits each stage's scripts in order via `sbatch --wait` (so this process
# blocks until each job finishes and inherits its exit code), and stops at
# the first failing script unless --continue-on-fail is given. Every script
# in this suite also writes a one-line status to results/<stage>.status via
# common/00_common.sh's record_result() — this orchestrator surfaces that
# file's content in its final summary, but gates purely on each job's exit
# code (PASS -> exit 0, WARN -> exit 0, FAIL -> exit 1, by convention).
#
# Usage:
#   ./run_all.sh                        # run every stage in order
#   ./run_all.sh --stage 02_network      # run only one stage
#   ./run_all.sh --continue-on-fail      # don't stop at the first failure
#   ./run_all.sh --dry-run               # print the sbatch commands, don't submit
#
# Run this from SUITE_ROOT (this script's own directory) so the relative
# --output/--error paths in each .slurm file resolve correctly.
# =============================================================================

set -uo pipefail

SUITE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SUITE_ROOT
source "${SUITE_ROOT}/common/00_common.sh"

# stage_dir:script1.slurm script2.slurm ...  (space-separated, in run order)
STAGES=(
  "00_ground_zero:00_check_dependencies.slurm 01_node_inventory.slurm 02_gpu_driver_dcgm_check.slurm 03_fabric_manager_check.slurm 04_ib_port_link_check.slurm"
  "01_compute:00_check_dependencies.slurm 01_gpu_connectivity.slurm 02_mamf_matmul_flops.slurm 03_gemm_fleet_wide.slurm 04_gpu_clock_stability.slurm"
  "02_network:00_check_dependencies.slurm 01_ib_write_bw.slurm 02_ib_write_lat.slurm 03_doca_gpunetio_ib_write_bw.slurm 04_doca_gpunetio_ib_write_lat.slurm 05_nccl_allreduce.slurm 06_nccl_collectives_sweep.slurm 07_dynamo_interconnect_check.slurm"
  "03_distributed_training:00_check_dependencies.slurm 01_mcore_smoke_test.slurm 02_mcore_testing_suite.slurm 03_nemo_mbridge_multi_node.slurm 04_nemo_automodel_distributed.slurm"
  "04_resiliency:00_check_dependencies.slurm 01_nemo_mbridge_resiliency.slurm"
  "05_performance:00_check_dependencies.slurm 01_parallelism_strategy_recommendation.slurm 02_tp_dp_comm_overlap.slurm 03_memory_tuning.slurm"
)

DRY_RUN=0
CONTINUE_ON_FAIL=0
ONLY_STAGE=""
RAN_ANY=()
FAILED_ANY=()

usage() {
  cat <<'EOF'
Usage: ./run_all.sh [--stage <stage_dir>] [--continue-on-fail] [--dry-run] [-h|--help]

  --stage <dir>        Run only this stage (e.g. 02_network), not the whole suite.
  --continue-on-fail   Keep running subsequent scripts/stages after a failure
                        instead of stopping at the first one.
  --dry-run            Print the sbatch commands that would run; submit nothing.
  -h, --help           Show this help.

Any additional sbatch flags (e.g. --nodes=4, --exclude=node03) are NOT passed
through by this wrapper — set them per-script by editing that .slurm file's
#SBATCH directives, or submit that one script directly with sbatch overrides.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --continue-on-fail) CONTINUE_ON_FAIL=1; shift ;;
    --stage) ONLY_STAGE="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

print_summary() {
  banner "Validation suite summary"
  if [ ! -d "${LOG_ROOT}" ] || [ -z "$(ls -A "${LOG_ROOT}"/*.status 2>/dev/null)" ]; then
    echo " No results/*.status files found yet."
    return
  fi
  printf "%-55s %-8s %-12s %s\n" "STAGE" "STATUS" "JOB_ID" "DETAIL"
  for f in "${LOG_ROOT}"/*.status; do
    name=$(basename "$f" .status)
    IFS=$'\t' read -r _ts status jobid detail < "$f"
    printf "%-55s %-8s %-12s %s\n" "$name" "$status" "$jobid" "$detail"
  done
}

banner "NVIDIA GPU Validation Suite — run_all.sh"
echo " SUITE_ROOT: ${SUITE_ROOT}"
echo " Dry run:    $([ "$DRY_RUN" -eq 1 ] && echo yes || echo no)"
echo " Only stage: ${ONLY_STAGE:-<all>}"

OVERALL_FAIL=0

for entry in "${STAGES[@]}"; do
  stage="${entry%%:*}"
  scripts="${entry#*:}"

  if [[ -n "$ONLY_STAGE" && "$stage" != "$ONLY_STAGE" ]]; then
    continue
  fi

  banner "Stage: ${stage}"

  for script in $scripts; do
    path="stages/${stage}/${script}"

    if [ ! -f "${SUITE_ROOT}/${path}" ]; then
      error "Missing script: ${path} (skipping)"
      continue
    fi

    if [ "$DRY_RUN" -eq 1 ]; then
      echo "[dry-run] (cd ${SUITE_ROOT} && sbatch --wait ${path})"
      continue
    fi

    log "Submitting ${path} (blocking on sbatch --wait)..."
    RAN_ANY+=("${stage}/${script}")

    if (cd "${SUITE_ROOT}" && sbatch --wait "${path}"); then
      ok "${script} PASSED"
    else
      rc=$?
      error "${script} FAILED (sbatch exit ${rc})"
      FAILED_ANY+=("${stage}/${script}")
      OVERALL_FAIL=1
      if [ "$CONTINUE_ON_FAIL" -ne 1 ]; then
        error "Stopping at first failure (pass --continue-on-fail to keep going)."
        print_summary
        exit 1
      fi
    fi
  done
done

print_summary

echo
echo "Ran ${#RAN_ANY[@]} script(s); ${#FAILED_ANY[@]} failed."
if [ "${#FAILED_ANY[@]}" -gt 0 ]; then
  printf '  FAILED: %s\n' "${FAILED_ANY[@]}"
fi

[ "$OVERALL_FAIL" -eq 1 ] && exit 1
exit 0
