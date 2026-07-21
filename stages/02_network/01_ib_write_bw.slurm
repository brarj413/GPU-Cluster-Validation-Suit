#!/bin/bash
#SBATCH --job-name=val-02-ib-write-bw
#SBATCH --partition=slinky
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 02 / TEST 1 — ib_write_bw point-to-point RDMA bandwidth
#
# Pairs up allocated nodes (node0<->node1, node2<->node3, ...) and runs
# perftest's ib_write_bw between each pair, once per HCA in IB_HCA_LIST.
# Runs bare-host (no container) since this exercises the host's own perftest
# install and RDMA stack directly — the same posture as the ground-zero
# fabric/port checks.
#
# Options (all also settable as env vars before sbatch):
#   -d <devices>    Comma-separated IB devices (default: $IB_HCA_LIST)
#   -p <port>       Base TCP control port (default: 18515)
#   -o <directory>  Results directory (default: $LOG_ROOT/ib_write_bw/<job>)
#   -t <threshold>  Peak bandwidth threshold in Gb/s (default: $IB_EXPECTED_RATE_GBPS)
#   -a <arguments>  Additional ib_write_bw arguments (default: "-a -F --report_gbits")
#
# Node pairing: node0<->node1, node2<->node3, ...
#
# Usage:
#   sbatch --nodes=4 stages/02_network/01_ib_write_bw.slurm -d mlx5_0,mlx5_1
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="02_network-01_ib_write_bw"

DEVICES_ARG="${DEVICES:-$IB_HCA_LIST}"
BASE_PORT="${BASE_PORT:-18515}"
BW_THRESHOLD="${BW_THRESHOLD:-$IB_EXPECTED_RATE_GBPS}"
OUT_DIR="${OUT_DIR:-${LOG_ROOT}/ib_write_bw/run-${SLURM_JOB_ID:-manual}}"
IB_WRITE_BW_ARGS="${IB_WRITE_BW_ARGS:--a -F --report_gbits}"

while getopts ":d:p:o:t:a:h" opt; do
  case "$opt" in
    d) DEVICES_ARG="$OPTARG" ;;
    p) BASE_PORT="$OPTARG" ;;
    o) OUT_DIR="$OPTARG" ;;
    t) BW_THRESHOLD="$OPTARG" ;;
    a) IB_WRITE_BW_ARGS="$OPTARG" ;;
    h) echo "See header comment for usage."; exit 0 ;;
    :) error "Option -$OPTARG requires an argument."; exit 1 ;;
    \?) error "Unknown option: -$OPTARG"; exit 1 ;;
  esac
done

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  error "Run this script using sbatch."
  exit 1
fi

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
IFS=',' read -ra DEVICES <<< "$DEVICES_ARG"
DEVICES=("${DEVICES[@]// /}")
# IB_HCA_LIST (the default source of DEVICES_ARG) is in device:port form, the
# NCCL_IB_HCA convention (e.g. mlx5_0:1) -- ib_write_bw's -d flag and the
# /sys/class/infiniband/<dev> path both want the bare device name, so strip
# any :<port> suffix. A no-op if -d was given bare device names directly.
DEVICES=("${DEVICES[@]%%:*}")

NUM_NODES="${#NODES[@]}"
NUM_DEVICES="${#DEVICES[@]}"

if ((NUM_NODES < 2)); then
  error "At least two allocated Slurm nodes are required."
  exit 1
fi

mkdir -p "$OUT_DIR"
TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
SUMMARY_FILE="$OUT_DIR/summary_${TIMESTAMP}.txt"
TOTAL_PASS=0
TOTAL_FAIL=0
TOTAL_SKIP=0

cleanup() {
  log "Cleaning ib_write_bw processes..."
  for node in "${NODES[@]}"; do
    srun --overlap --nodes=1 --ntasks=1 --nodelist="$node" \
      bash -lc "pkill -f '[i]b_write_bw' 2>/dev/null || true" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT INT TERM

banner "ib_write_bw test — job ${SLURM_JOB_ID}"
log "Nodes        : ${NODES[*]}"
log "Devices      : ${DEVICES[*]}"
log "Threshold    : ${BW_THRESHOLD} Gb/s"
log "Output       : $OUT_DIR"

header() { echo -e "\n${BOLD}${CYAN}$*${NC}"; }

header "Pre-flight checks"
VALID_NODES=()
for node in "${NODES[@]}"; do
  CHECK_OUTPUT="$(srun --overlap --nodes=1 --ntasks=1 --nodelist="$node" bash -lc '
    echo "hostname=$(hostname)"
    command -v ib_write_bw >/dev/null 2>&1 && echo "ib_write_bw=found" || echo "ib_write_bw=missing"
  ' 2>&1)"
  if grep -q "ib_write_bw=found" <<< "$CHECK_OUTPUT"; then
    ok "$node: ib_write_bw found"
    VALID_NODES+=("$node")
  else
    error "$node: ib_write_bw not found"
    echo "$CHECK_OUTPUT" | sed 's/^/    /'
  fi
done
NODES=("${VALID_NODES[@]}")
NUM_NODES="${#NODES[@]}"

if ((NUM_NODES < 2)); then
  error "Fewer than two usable nodes remain."
  record_result "$STAGE" FAIL "fewer than 2 nodes have ib_write_bw installed"
  exit 1
fi

header "Checking IB devices"
DEVICE_CHECK_FAILED=0
for node in "${NODES[@]}"; do
  for device in "${DEVICES[@]}"; do
    if srun --overlap --nodes=1 --ntasks=1 --nodelist="$node" \
      bash -lc "test -d '/sys/class/infiniband/$device'" >/dev/null 2>&1; then
      ok "$node: $device found"
    else
      error "$node: $device does not exist"
      DEVICE_CHECK_FAILED=1
    fi
  done
done

if ((DEVICE_CHECK_FAILED != 0)); then
  error "One or more requested IB devices are missing."
  record_result "$STAGE" FAIL "one or more requested IB devices missing"
  exit 1
fi

if ((NUM_NODES % 2 != 0)); then
  LAST_INDEX=$((NUM_NODES - 1))
  LAST_NODE="${NODES[$LAST_INDEX]}"
  warn "Odd number of nodes allocated. Skipping last node: $LAST_NODE"
  NODES=("${NODES[@]:0:$LAST_INDEX}")
  NUM_NODES="${#NODES[@]}"
  ((TOTAL_SKIP += NUM_DEVICES)) || true
fi

NUM_PAIRS=$((NUM_NODES / 2))
TOTAL_TESTS=$((NUM_PAIRS * NUM_DEVICES))

{
  echo "ib_write_bw Test Summary"
  echo "========================="
  echo "Date        : $(date)"
  echo "Job ID      : $SLURM_JOB_ID"
  echo "Nodes       : ${NODES[*]}"
  echo "Devices     : ${DEVICES[*]}"
  echo "Threshold   : ${BW_THRESHOLD} Gb/s"
  echo "Pairs       : $NUM_PAIRS"
  echo "Total tests : $TOTAL_TESTS"
  echo
  printf "%-12s %-24s %-24s %-16s %-16s %s\n" "DEVICE" "SERVER" "CLIENT" "BW_PEAK(Gb/s)" "BW_AVG(Gb/s)" "STATUS"
  printf '%*s\n' 125 '' | tr ' ' '-'
} | tee "$SUMMARY_FILE"

get_device_ip() {
  local node="$1" device="$2"
  srun --overlap --nodes=1 --ntasks=1 --nodelist="$node" bash -s -- "$device" <<'REMOTE_SCRIPT'
DEVICE="$1"
NETDEV=""
if command -v ibdev2netdev >/dev/null 2>&1; then
  NETDEV="$(ibdev2netdev 2>/dev/null | awk -v device="$DEVICE" '
    $1 == device { for (i=1;i<=NF;i++) if ($i=="==>") { print $(i+1); exit } }')"
fi
if [[ -z "$NETDEV" ]] && [[ -d "/sys/class/infiniband/$DEVICE/device/net" ]]; then
  NETDEV="$(find "/sys/class/infiniband/$DEVICE/device/net" -mindepth 1 -maxdepth 1 -printf "%f\n" 2>/dev/null | head -1)"
fi
if [[ -n "$NETDEV" ]]; then
  ip -o -4 addr show dev "$NETDEV" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1
fi
REMOTE_SCRIPT
}

for ((di = 0; di < NUM_DEVICES; di++)); do
  DEVICE="${DEVICES[$di]}"
  PORT=$((BASE_PORT + di))
  header "Device: $DEVICE | Port: $PORT"
  DEVICE_PASS=0
  DEVICE_FAIL=0

  for ((i = 0; i < NUM_NODES; i += 2)); do
    SERVER="${NODES[$i]}"
    CLIENT="${NODES[$((i + 1))]}"
    PAIR_NUMBER=$((i / 2 + 1))
    SAFE_SERVER="${SERVER//[^a-zA-Z0-9_.-]/_}"
    SAFE_CLIENT="${CLIENT//[^a-zA-Z0-9_.-]/_}"
    SAFE_DEVICE="${DEVICE//[^a-zA-Z0-9_.-]/_}"
    PAIR_LOG="$OUT_DIR/${SAFE_DEVICE}_${SAFE_SERVER}_${SAFE_CLIENT}_${TIMESTAMP}.log"
    SERVER_LOG="$OUT_DIR/server_${SAFE_DEVICE}_${SAFE_SERVER}_${PORT}_${TIMESTAMP}.log"

    log "Pair $PAIR_NUMBER/$NUM_PAIRS: Server=$SERVER Client=$CLIENT"
    SERVER_IP="$(get_device_ip "$SERVER" "$DEVICE" | tail -1)"
    if [[ -z "$SERVER_IP" ]]; then
      warn "No IPv4 address found for $DEVICE on $SERVER. Using hostname: $SERVER"
      SERVER_IP="$SERVER"
    fi

    srun --overlap --nodes=1 --ntasks=1 --nodelist="$SERVER" bash -lc "pkill -f '[i]b_write_bw' 2>/dev/null || true" >/dev/null 2>&1 || true
    srun --overlap --nodes=1 --ntasks=1 --nodelist="$CLIENT" bash -lc "pkill -f '[i]b_write_bw' 2>/dev/null || true" >/dev/null 2>&1 || true

    srun --overlap --nodes=1 --ntasks=1 --nodelist="$SERVER" --job-name="ib-server-${DEVICE}" \
      bash -lc "exec ib_write_bw -d '$DEVICE' $IB_WRITE_BW_ARGS -p '$PORT'" \
      >"$SERVER_LOG" 2>&1 &
    SERVER_STEP_PID=$!
    sleep 3

    if ! kill -0 "$SERVER_STEP_PID" 2>/dev/null; then
      error "Server failed to start on $SERVER"
      [[ -s "$SERVER_LOG" ]] && tail -30 "$SERVER_LOG" | sed 's/^/    /'
      wait "$SERVER_STEP_PID" 2>/dev/null || true
      printf "%-12s %-24s %-24s %-16s %-16s %s\n" "$DEVICE" "$SERVER" "$CLIENT" "N/A" "N/A" "FAIL (server)" | tee -a "$SUMMARY_FILE"
      ((DEVICE_FAIL += 1)) || true
      echo
      continue
    fi
    log "Server started on $SERVER"

    CLIENT_RC=0
    srun --overlap --nodes=1 --ntasks=1 --nodelist="$CLIENT" --job-name="ib-client-${DEVICE}" \
      bash -lc "exec ib_write_bw -d '$DEVICE' $IB_WRITE_BW_ARGS -p '$PORT' '$SERVER_IP'" \
      >"$PAIR_LOG" 2>&1 || CLIENT_RC=$?

    srun --overlap --nodes=1 --ntasks=1 --nodelist="$SERVER" bash -lc "pkill -f '[i]b_write_bw' 2>/dev/null || true" >/dev/null 2>&1 || true
    wait "$SERVER_STEP_PID" 2>/dev/null || true

    if ((CLIENT_RC == 0)); then
      RESULT_ROW="$(grep -E '^[[:space:]]*[0-9]+[[:space:]]+[0-9]+' "$PAIR_LOG" | tail -1)"
      BW_PEAK="$(awk '{print $3}' <<< "$RESULT_ROW")"
      BW_AVG="$(awk '{print $4}' <<< "$RESULT_ROW")"
      [[ -z "$BW_PEAK" ]] && BW_PEAK="N/A"
      [[ -z "$BW_AVG" ]] && BW_AVG="N/A"

      BW_OK=0
      if [[ "$BW_PEAK" != "N/A" ]] && awk -v bw="$BW_PEAK" -v threshold="$BW_THRESHOLD" 'BEGIN { exit !(bw >= threshold) }'; then
        BW_OK=1
      fi

      if ((BW_OK == 1)); then
        ok "$SERVER <-> $CLIENT: Peak ${BW_PEAK} Gb/s | Average ${BW_AVG} Gb/s"
        printf "%-12s %-24s %-24s %-16s %-16s %s\n" "$DEVICE" "$SERVER" "$CLIENT" "$BW_PEAK" "$BW_AVG" "PASS" | tee -a "$SUMMARY_FILE"
        ((DEVICE_PASS += 1)) || true
      else
        error "$SERVER <-> $CLIENT: Peak ${BW_PEAK} Gb/s below ${BW_THRESHOLD} Gb/s"
        printf "%-12s %-24s %-24s %-16s %-16s %s\n" "$DEVICE" "$SERVER" "$CLIENT" "$BW_PEAK" "$BW_AVG" "FAIL (< threshold)" | tee -a "$SUMMARY_FILE"
        ((DEVICE_FAIL += 1)) || true
      fi
    else
      error "Client failed with exit code $CLIENT_RC"
      [[ -s "$PAIR_LOG" ]] && tail -30 "$PAIR_LOG" | sed 's/^/    /'
      printf "%-12s %-24s %-24s %-16s %-16s %s\n" "$DEVICE" "$SERVER" "$CLIENT" "N/A" "N/A" "FAIL (client rc=$CLIENT_RC)" | tee -a "$SUMMARY_FILE"
      ((DEVICE_FAIL += 1)) || true
    fi
    echo
  done

  log "$DEVICE complete: PASS=$DEVICE_PASS FAIL=$DEVICE_FAIL"
  ((TOTAL_PASS += DEVICE_PASS)) || true
  ((TOTAL_FAIL += DEVICE_FAIL)) || true
done

trap - EXIT INT TERM
cleanup

{
  echo
  printf '%*s\n' 125 '' | tr ' ' '-'
  printf "%-22s %s\n" "Total tests:" "$TOTAL_TESTS"
  printf "%-22s %s\n" "Total passed:" "$TOTAL_PASS"
  printf "%-22s %s\n" "Total failed:" "$TOTAL_FAIL"
  printf "%-22s %s\n" "Total skipped:" "$TOTAL_SKIP"
  printf "%-22s %s\n" "Threshold:" "${BW_THRESHOLD} Gb/s"
  printf "%-22s %s\n" "Summary:" "$SUMMARY_FILE"
} | tee -a "$SUMMARY_FILE"

if ((TOTAL_FAIL == 0)); then
  ok "All $TOTAL_PASS tests passed."
  record_result "$STAGE" PASS "${TOTAL_PASS}/${TOTAL_TESTS} pairs passed at >= ${BW_THRESHOLD} Gb/s"
  exit 0
else
  error "$TOTAL_FAIL test(s) failed."
  record_result "$STAGE" FAIL "${TOTAL_FAIL}/${TOTAL_TESTS} pairs failed — see ${SUMMARY_FILE}"
  exit 1
fi
