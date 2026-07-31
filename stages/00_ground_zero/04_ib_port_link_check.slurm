#!/bin/bash
#SBATCH --job-name=val-00-ib-port-link
#SBATCH --partition=slinky
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 00 / TEST 4 — IB/RoCE port link-state check
#
# Read-only per-node, per-HCA check of every device listed in IB_HCA_LIST
# (env/cluster.env): is the port physically Up, and is it negotiated at the
# expected rate (IB_EXPECTED_RATE_GBPS)? This is the cheapest possible
# network check — it catches a down or half-speed port BEFORE spending time
# on ib_write_bw/lat or NCCL bandwidth tests in stage 02_network, where a
# single down rail on one node silently drops the whole fleet to N-1 rails
# rather than erroring outright.
#
# Usage:
#   SUITE_ROOT=/path/to/NVIDIA-Validation-Suit sbatch --nodes=<N> \
#     stages/00_ground_zero/04_ib_port_link_check.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="00_ground_zero-04_ib_port_link_check"
banner "IB/RoCE port link-state check — job ${SLURM_JOB_ID:-manual}"
echo " Nodes:          ${SLURM_JOB_NODELIST:-?}"
echo " HCAs checked:   ${IB_HCA_LIST}"
echo " Expected rate:  ${IB_EXPECTED_RATE_GBPS} Gb/s"

REPORT="${LOG_ROOT}/ib_port_link_${SLURM_JOB_ID:-manual}.tsv"
mkdir -p "${LOG_ROOT}"
echo -e "node\thca\tphys_state\tport_state\trate_gbps\tstatus" > "${REPORT}"

# IB_HCA_LIST entries are "device:port" (e.g. mlx5_0:1) -- the NCCL_IB_HCA
# convention. The device directory under /sys/class/infiniband is named
# WITHOUT the port suffix (e.g. mlx5_0), and `ibstat` takes the CA name and
# port number as two separate arguments -- passing "mlx5_0:1" as a single CA
# name to either always reports MISSING/fails, even on a perfectly healthy
# port. Split each entry into its CA name and port number before using it.
srun --ntasks="${SLURM_NNODES:-1}" --ntasks-per-node=1 bash -lc "
  HOST=\$(hostname -s)
  IFS=',' read -ra DEVICES <<< '${IB_HCA_LIST}'
  for dev in \"\${DEVICES[@]}\"; do
    ca=\"\${dev%%:*}\"
    port=\"\${dev#*:}\"
    [ \"\$port\" = \"\$dev\" ] && port=1

    if ! [ -d \"/sys/class/infiniband/\$ca\" ]; then
      echo -e \"\${HOST}\t\${dev}\tMISSING\tMISSING\t0\tCRITICAL\"
      continue
    fi

    STAT=\$(ibstat \"\$ca\" \"\$port\" 2>/dev/null)
    PHYS=\$(echo \"\$STAT\" | grep -oP 'Physical state:\s*\K.*' | tr -d '[:space:]')
    PORT_STATE=\$(echo \"\$STAT\" | grep -oP '^\s*State:\s*\K.*' | tr -d '[:space:]')
    RATE_RAW=\$(echo \"\$STAT\" | grep -oP 'Rate:\s*\K[0-9]+')
    [ -z \"\$PHYS\" ] && PHYS=unknown
    [ -z \"\$PORT_STATE\" ] && PORT_STATE=unknown
    [ -z \"\$RATE_RAW\" ] && RATE_RAW=0

    if [ \"\$PHYS\" = 'LinkUp' ] && [ \"\$PORT_STATE\" = 'Active' ] && [ \"\$RATE_RAW\" -eq '${IB_EXPECTED_RATE_GBPS}' ] 2>/dev/null; then
      STATUS=OK
    else
      STATUS=CRITICAL
    fi

    echo -e \"\${HOST}\t\${dev}\t\${PHYS}\t\${PORT_STATE}\t\${RATE_RAW}\t\${STATUS}\"
  done
" | tee -a "${REPORT}"

banner "IB port link-state summary"
column -t -s $'\t' "${REPORT}" || cat "${REPORT}"

CRITICAL_COUNT=$(awk -F'\t' 'NR>1 && $6=="CRITICAL"' "${REPORT}" | wc -l)

if [ "$CRITICAL_COUNT" -gt 0 ]; then
  error "$CRITICAL_COUNT HCA(s) down, degraded, or missing:"
  awk -F'\t' 'NR>1 && $6=="CRITICAL" {print "  " $1, $2, "phys="$3, "port="$4, "rate="$5"Gb/s"}' "${REPORT}"
  echo "  A down rail will NOT necessarily error out NCCL — it commonly drops that"
  echo "  node to N-1 rails silently. Fix or exclude the affected node(s) before"
  echo "  running stage 02_network's bandwidth/latency tests."
  record_result "$STAGE" FAIL "${CRITICAL_COUNT} HCA(s) critical — see ${REPORT}"
  exit 1
fi

record_result "$STAGE" PASS "all HCAs LinkUp/Active at exactly ${IB_EXPECTED_RATE_GBPS} Gb/s"
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
