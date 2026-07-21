#!/bin/bash
#SBATCH --job-name=val-02-ib-write-lat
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
# STAGE 02 / TEST 2 — ib_write_lat point-to-point RDMA latency
#
# Same node-pairing/device-sweep pattern as 01_ib_write_bw.slurm, using
# perftest's ib_write_lat instead. Lower is better here: a pair FAILS if its
# average write latency exceeds LAT_THRESHOLD_USEC (default 10us — generous
# for a healthy single-hop IB/RoCE fabric; tighten per your topology).
#
# Options (all also settable as env vars before sbatch):
#   -d <devices>    Comma-separated IB devices (default: $IB_HCA_LIST)
#   -p <port>       Base TCP control port (default: 18620)
#   -o <directory>  Results directory (default: $LOG_ROOT/ib_write_lat/<job>)
#   -t <threshold>  Max average latency in microseconds (default: 10)
#   -a <arguments>  Additional ib_write_lat arguments (default: "-a -F")
#
# Usage:
#   sbatch --nodes=4 stages/02_network/02_ib_write_lat.slurm -t 8
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="02_network-02_ib_write_lat"

DEVICES_ARG="${DEVICES:-$IB_HCA_LIST}"
BASE_PORT="${BASE_PORT:-18620}"
LAT_THRESHOLD_USEC="${LAT_THRESHOLD_USEC:-10}"
OUT_DIR="${OUT_DIR:-${LOG_ROOT}/ib_write_lat/run-${SLURM_JOB_ID:-manual}}"
IB_WRITE_LAT_ARGS="${IB_WRITE_LAT_ARGS:--a -F}"

while getopts ":d:p:o:t:a:h" opt; do
  case "$opt" in
    d) DEVICES_ARG="$OPTARG" ;;
    p) BASE_PORT="$OPTARG" ;;
    o) OUT_DIR="$OPTARG" ;;
    t) LAT_THRESHOLD_USEC="$OPTARG" ;;
    a) IB_WRITE_LAT_ARGS="$OPTARG" ;;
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
# NCCL_IB_HCA convention (e.g. mlx5_0:1) -- ib_write_lat's -d flag wants the
# bare device name, so strip any :<port> suffix. A no-op if -d was given bare
# device names directly.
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
  log "Cleaning ib_write_lat processes..."
  for node in "${NODES[@]}"; do
    srun --overlap --nodes=1 --ntasks=1 --nodelist="$node" \
      bash -lc "pkill -f '[i]b_write_lat' 2>/dev/null || true" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT INT TERM

header() { echo -e "\n${BOLD}${CYAN}$*${NC}"; }

banner "ib_write_lat test — job ${SLURM_JOB_ID}"
log "Nodes        : ${NODES[*]}"
log "Devices      : ${DEVICES[*]}"
log "Threshold    : ${LAT_THRESHOLD_USEC} usec (avg, lower is better)"
log "Output       : $OUT_DIR"

header "Pre-flight checks"
VALID_NODES=()
for node in "${NODES[@]}"; do
  CHECK_OUTPUT="$(srun --overlap --nodes=1 --ntasks=1 --nodelist="$node" bash -lc '
    command -v ib_write_lat >/dev/null 2>&1 && echo "ib_write_lat=found" || echo "ib_write_lat=missing"
  ' 2>&1)"
  if grep -q "ib_write_lat=found" <<< "$CHECK_OUTPUT"; then
    ok "$node: ib_write_lat found"
    VALID_NODES+=("$node")
  else
    error "$node: ib_write_lat not found"
  fi
done
NODES=("${VALID_NODES[@]}")
NUM_NODES="${#NODES[@]}"

if ((NUM_NODES < 2)); then
  error "Fewer than two usable nodes remain."
  record_result "$STAGE" FAIL "fewer than 2 nodes have ib_write_lat installed"
  exit 1
fi

if ((NUM_NODES % 2 != 0)); then
  LAST_INDEX=$((NUM_NODES - 1))
  warn "Odd number of nodes allocated. Skipping last node: ${NODES[$LAST_INDEX]}"
  NODES=("${NODES[@]:0:$LAST_INDEX}")
  NUM_NODES="${#NODES[@]}"
  ((TOTAL_SKIP += NUM_DEVICES)) || true
fi

NUM_PAIRS=$((NUM_NODES / 2))
TOTAL_TESTS=$((NUM_PAIRS * NUM_DEVICES))

{
  echo "ib_write_lat Test Summary"
  echo "=========================="
  echo "Date        : $(date)"
  echo "Job ID      : $SLURM_JOB_ID"
  echo "Nodes       : ${NODES[*]}"
  echo "Devices     : ${DEVICES[*]}"
  echo "Threshold   : ${LAT_THRESHOLD_USEC} usec"
  echo "Pairs       : $NUM_PAIRS"
  echo "Total tests : $TOTAL_TESTS"
  echo
  printf "%-12s %-24s %-24s %-16s %s\n" "DEVICE" "SERVER" "CLIENT" "AVG_LAT(usec)" "STATUS"
  printf '%*s\n' 100 '' | tr ' ' '-'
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
    SAFE_SERVER="${SERVER//[^a-zA-Z0-9_.-]/_}"
    SAFE_CLIENT="${CLIENT//[^a-zA-Z0-9_.-]/_}"
    SAFE_DEVICE="${DEVICE//[^a-zA-Z0-9_.-]/_}"
    PAIR_LOG="$OUT_DIR/${SAFE_DEVICE}_${SAFE_SERVER}_${SAFE_CLIENT}_${TIMESTAMP}.log"
    SERVER_LOG="$OUT_DIR/server_${SAFE_DEVICE}_${SAFE_SERVER}_${PORT}_${TIMESTAMP}.log"

    log "Pair: Server=$SERVER Client=$CLIENT"
    SERVER_IP="$(get_device_ip "$SERVER" "$DEVICE" | tail -1)"
    [[ -z "$SERVER_IP" ]] && SERVER_IP="$SERVER"

    srun --overlap --nodes=1 --ntasks=1 --nodelist="$SERVER" bash -lc "pkill -f '[i]b_write_lat' 2>/dev/null || true" >/dev/null 2>&1 || true
    srun --overlap --nodes=1 --ntasks=1 --nodelist="$CLIENT" bash -lc "pkill -f '[i]b_write_lat' 2>/dev/null || true" >/dev/null 2>&1 || true

    srun --overlap --nodes=1 --ntasks=1 --nodelist="$SERVER" --job-name="ib-lat-server-${DEVICE}" \
      bash -lc "exec ib_write_lat -d '$DEVICE' $IB_WRITE_LAT_ARGS -p '$PORT'" \
      >"$SERVER_LOG" 2>&1 &
    SERVER_STEP_PID=$!
    sleep 3

    if ! kill -0 "$SERVER_STEP_PID" 2>/dev/null; then
      error "Server failed to start on $SERVER"
      wait "$SERVER_STEP_PID" 2>/dev/null || true
      printf "%-12s %-24s %-24s %-16s %s\n" "$DEVICE" "$SERVER" "$CLIENT" "N/A" "FAIL (server)" | tee -a "$SUMMARY_FILE"
      ((DEVICE_FAIL += 1)) || true
      echo
      continue
    fi

    CLIENT_RC=0
    srun --overlap --nodes=1 --ntasks=1 --nodelist="$CLIENT" --job-name="ib-lat-client-${DEVICE}" \
      bash -lc "exec ib_write_lat -d '$DEVICE' $IB_WRITE_LAT_ARGS -p '$PORT' '$SERVER_IP'" \
      >"$PAIR_LOG" 2>&1 || CLIENT_RC=$?

    srun --overlap --nodes=1 --ntasks=1 --nodelist="$SERVER" bash -lc "pkill -f '[i]b_write_lat' 2>/dev/null || true" >/dev/null 2>&1 || true
    wait "$SERVER_STEP_PID" 2>/dev/null || true

    if ((CLIENT_RC == 0)); then
      # ib_write_lat's data row: #bytes #iterations t_min t_max t_typical t_avg t_stdev 99% 99.9%
      RESULT_ROW="$(grep -E '^[[:space:]]*[0-9]+[[:space:]]+[0-9]+' "$PAIR_LOG" | tail -1)"
      AVG_LAT="$(awk '{print $6}' <<< "$RESULT_ROW")"
      [[ -z "$AVG_LAT" ]] && AVG_LAT="N/A"

      LAT_OK=0
      if [[ "$AVG_LAT" != "N/A" ]] && awk -v lat="$AVG_LAT" -v threshold="$LAT_THRESHOLD_USEC" 'BEGIN { exit !(lat <= threshold) }'; then
        LAT_OK=1
      fi

      if ((LAT_OK == 1)); then
        ok "$SERVER <-> $CLIENT: avg latency ${AVG_LAT} usec"
        printf "%-12s %-24s %-24s %-16s %s\n" "$DEVICE" "$SERVER" "$CLIENT" "$AVG_LAT" "PASS" | tee -a "$SUMMARY_FILE"
        ((DEVICE_PASS += 1)) || true
      else
        error "$SERVER <-> $CLIENT: avg latency ${AVG_LAT} usec above ${LAT_THRESHOLD_USEC} usec threshold"
        printf "%-12s %-24s %-24s %-16s %s\n" "$DEVICE" "$SERVER" "$CLIENT" "$AVG_LAT" "FAIL (> threshold)" | tee -a "$SUMMARY_FILE"
        ((DEVICE_FAIL += 1)) || true
      fi
    else
      error "Client failed with exit code $CLIENT_RC"
      printf "%-12s %-24s %-24s %-16s %s\n" "$DEVICE" "$SERVER" "$CLIENT" "N/A" "FAIL (client rc=$CLIENT_RC)" | tee -a "$SUMMARY_FILE"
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
  printf "%-22s %s\n" "Total tests:" "$TOTAL_TESTS"
  printf "%-22s %s\n" "Total passed:" "$TOTAL_PASS"
  printf "%-22s %s\n" "Total failed:" "$TOTAL_FAIL"
  printf "%-22s %s\n" "Threshold:" "${LAT_THRESHOLD_USEC} usec"
  printf "%-22s %s\n" "Summary:" "$SUMMARY_FILE"
} | tee -a "$SUMMARY_FILE"

if ((TOTAL_FAIL == 0)); then
  ok "All $TOTAL_PASS tests passed."
  record_result "$STAGE" PASS "${TOTAL_PASS}/${TOTAL_TESTS} pairs passed at <= ${LAT_THRESHOLD_USEC} usec"
  exit 0
else
  error "$TOTAL_FAIL test(s) failed."
  record_result "$STAGE" FAIL "${TOTAL_FAIL}/${TOTAL_TESTS} pairs failed — see ${SUMMARY_FILE}"
  exit 1
fi
