#!/bin/bash
#SBATCH --job-name=val-02-check-deps
#SBATCH --partition=slinky
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 02 / TEST 0 — Host tool + container image dependency check
#
# Runs FIRST in this stage. Two halves:
#   1. Bare-host tools: ib_write_bw/ib_write_lat (perftest) and ibdev2netdev
#      are called directly on the host by 01_ib_write_bw.slurm/
#      02_ib_write_lat.slurm; python3 is called directly by
#      07_dynamo_interconnect_check.slurm's node-local check_interconnect.py.
#      Missing any of these fails those scripts confusingly deep into a run
#      (or, per the bash -c vs bash -lc PATH lesson from ground-zero, can
#      even silently misreport rather than fail outright).
#   2. Container images: IB_BENCHMARK_IMAGE (nccl-tests) and DOCA_IMAGE
#      (GPUNetIO tools) actually pull and start.
#
# Usage:
#   SUITE_ROOT=/path/to/GPU-Cluster-Validation-Suit sbatch --nodes=<N> \
#     stages/02_network/00_check_dependencies.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="02_network-00_check_dependencies"
banner "Host tool + container image dependency check — job ${SLURM_JOB_ID:-manual}"
echo " Nodes: ${SLURM_JOB_NODELIST:-?}"

REPORT="${LOG_ROOT}/check_dependencies_network_${SLURM_JOB_ID:-manual}.tsv"
mkdir -p "${LOG_ROOT}"
echo -e "node\ttool\tfound\trequired\tused_by\tinstall_hint" > "${REPORT}"

PAYLOAD_SCRIPT="${LOG_ROOT}/check_deps_network_payload.sh"
cat > "$PAYLOAD_SCRIPT" <<'INNEREOF'
#!/bin/bash
HOST=$(hostname -s)

TOOLS=(
  "ib_write_bw|yes|01|perftest -- run stages/02_network/00_install_dependencies.slurm to auto-install"
  "ib_write_lat|yes|02|perftest -- run stages/02_network/00_install_dependencies.slurm to auto-install"
  "ibdev2netdev|yes|01,02 (server IP resolution)|infiniband-diags -- run stages/02_network/00_install_dependencies.slurm to auto-install"
  "ibv_devinfo|no|07 (indirect)|rdma-core or libibverbs-utils (varies by distro) -- run stages/02_network/00_install_dependencies.slurm to auto-install"
  "lsmod|no|07 (GPUDirect RDMA module check)|kmod -- run stages/02_network/00_install_dependencies.slurm to auto-install"
  "python3|yes|07|base OS package python3"
  "timeout|yes|01-04|coreutils -- installed automatically by run_all.sh"
  "pkill|yes|01,02 server cleanup|procps/procps-ng -- installed automatically by run_all.sh"
  "ip|yes|network discovery|iproute2/iproute -- installed automatically by run_all.sh"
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

banner "Host tool summary"
column -t -s $'\t' "${REPORT}" 2>/dev/null || cat "${REPORT}"

MISSING_REQUIRED=$(awk -F'\t' 'NR>1 && $3=="no" && $4=="yes"' "${REPORT}")
MISSING_REQUIRED_COUNT=$(echo "$MISSING_REQUIRED" | grep -c . || true)

FAIL_COUNT=0
if [ "$MISSING_REQUIRED_COUNT" -gt 0 ]; then
  error "$MISSING_REQUIRED_COUNT required host tool(s) missing:"
  echo "$MISSING_REQUIRED" | awk -F'\t' '{print "  "$1": "$2" missing (used by test "$5") -> install "$6}'
  FAIL_COUNT=$((FAIL_COUNT + MISSING_REQUIRED_COUNT))
fi

if srun --mpi=list 2>&1 | grep -qi pmix; then
  ok "Slurm advertises PMIx support required by NCCL container launchers"
else
  error "Slurm does not advertise PMIx support ('srun --mpi=list')."
  error "An administrator must configure Slurm PMIx; this is not safe for the suite to install."
  FAIL_COUNT=$((FAIL_COUNT + 1))
fi

# --- Container images: do they actually start? ------------------------------
# Parallel arrays, not a colon-delimited "label:image:name" string -- image
# references themselves contain colons (the :tag part, e.g.
# nvcr.io/nvidia/hpc-benchmarks:25.09), which would corrupt an IFS=':' split
# and silently truncate the tag off the image reference.
banner "Container image checks"
IMAGE_LABELS=(IB_BENCHMARK_IMAGE DOCA_IMAGE)
IMAGE_REFS=("${IB_BENCHMARK_IMAGE}" "${DOCA_IMAGE}")
IMAGE_CNAMES=("${IB_BENCHMARK_CONTAINER_NAME}" "${DOCA_CONTAINER_NAME}")

for i in "${!IMAGE_LABELS[@]}"; do
  label="${IMAGE_LABELS[$i]}"
  image="${IMAGE_REFS[$i]}"
  cname="${IMAGE_CNAMES[$i]}"
  CHECK_LOG="${LOG_ROOT}/check_deps_${label}_${SLURM_JOB_ID:-manual}.log"
  if [ "$label" = IB_BENCHMARK_IMAGE ]; then
    image_check='test -x /workspace/microbenchmarks/nccl_tests.sh && echo CONTAINER_READY'
  else
    image_check="command -v meson >/dev/null &&
      test -d '${DOCA_TOOLS_ROOT}/gpunetio_ib_write_bw' &&
      test -d '${DOCA_TOOLS_ROOT}/gpunetio_ib_write_lat' &&
      echo CONTAINER_READY"
  fi
  if srun --overlap --ntasks=1 --nodes=1 \
      --container-image="${image}" \
      --container-name="${cname}" \
      --container-mounts="${CONTAINER_MOUNTS}" \
      bash -c "$image_check" > "$CHECK_LOG" 2>&1 && grep -q CONTAINER_READY "$CHECK_LOG"; then
    ok "${label} (${image}) starts and contains the required tools"
  else
    error "${label} (${image}) failed to start or lacks required tools. Confirm"
    error "the image/tag and tool paths in env/containers.env. See ${CHECK_LOG}."
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
done

banner "Dependency check summary"
if [ "$FAIL_COUNT" -gt 0 ]; then
  record_result "$STAGE" FAIL "${FAIL_COUNT} dependency check(s) failed — see ${LOG_ROOT}"
  exit 1
fi

record_result "$STAGE" PASS "all required host tools present, both container images start cleanly"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
