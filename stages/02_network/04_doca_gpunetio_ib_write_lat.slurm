#!/bin/bash
#SBATCH --job-name=val-02-doca-gpunetio-lat
#SBATCH --partition=slinky
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 02 / TEST 4 — DOCA GPUNetIO IB write latency
#
# Latency analog of 03_doca_gpunetio_ib_write_bw.slurm: measures the latency
# of an RDMA WRITE work request posted from a CUDA kernel through the
# doca-gpunetio device-side surface, in a ping-pong cadence. Same tool
# family, same build pattern, different binary tree:
#
#   /opt/mellanox/doca/tools/gpunetio_ib_write_lat/{client/,server/,common/}
#
# built via `meson setup <build-dir> ...` + `meson compile -C <build-dir>`
# against the installed DOCA. Same GPU-NIC pairing precondition, same
# server-first-then-client bring-up, same -d/--gpu/--gid-index/-c flag
# surface as the bandwidth tool — confirm against `--help` on the installed
# binaries since the exact flag set is version-specific.
#
# The tool reports half-iter / full-iter / CUDA-side usec columns; quote
# the median (or p99 for a tail-latency-sensitive workload) alongside
# jitter, not a single number in isolation.
#
# Env vars (set before sbatch, or edit env/containers.env / env/cluster.env):
#   DOCA_TOOLS_ROOT       DOCA install's tools root (env/containers.env, default: /opt/mellanox/doca/tools)
#   DOCA_GPU_PCI_ADDR     GPU PCIe bus ID to bind, e.g. 0000:CA:00.0 (optional --
#                         auto-detected per node as a GPU on the same PCIe
#                         NUMA node as DOCA_IB_DEVICE if not set; set this to
#                         override the auto-detected pairing on both nodes)
#   DOCA_IB_DEVICE        IB device on the SAME PCIe root complex as the GPU (default: first of $IB_HCA_LIST)
#   DOCA_GID_INDEX        GID index, must match on client+server (default: $IB_GID_INDEX)
#   DOCA_LAT_THRESHOLD_USEC  Pass/fail latency gate in usec, lower=better (default: 0 = report only)
#
# Usage:
#   sbatch --nodes=2 stages/02_network/04_doca_gpunetio_ib_write_lat.slurm           # auto-detect GPU pairing
#   DOCA_GPU_PCI_ADDR=0000:CA:00.0 sbatch --nodes=2 \
#     stages/02_network/04_doca_gpunetio_ib_write_lat.slurm                         # force a specific GPU
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="02_network-04_doca_gpunetio_ib_write_lat"
TOOL_DIR="${DOCA_TOOLS_ROOT}/gpunetio_ib_write_lat"
# IB_HCA_LIST is in device:port form (e.g. mlx5_0:1); the DOCA -d flag wants
# the bare device name, so strip the port suffix off the first list entry.
DOCA_IB_DEVICE="${DOCA_IB_DEVICE:-$(FIRST="${IB_HCA_LIST%%,*}"; echo "${FIRST%%:*}")}"
DOCA_GID_INDEX="${DOCA_GID_INDEX:-$IB_GID_INDEX}"
DOCA_LAT_THRESHOLD_USEC="${DOCA_LAT_THRESHOLD_USEC:-0}"

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
if [ "${#NODES[@]}" -lt 2 ]; then
  error "At least two allocated Slurm nodes are required."
  record_result "$STAGE" FAIL "fewer than 2 nodes allocated"
  exit 1
fi
SERVER="${NODES[0]}"
CLIENT="${NODES[1]}"

# --- GPU-NIC pairing: use DOCA_GPU_PCI_ADDR if set, else auto-detect per node
if [ -n "${DOCA_GPU_PCI_ADDR:-}" ]; then
  SERVER_GPU_PCI_ADDR="$DOCA_GPU_PCI_ADDR"
  CLIENT_GPU_PCI_ADDR="$DOCA_GPU_PCI_ADDR"
else
  log "DOCA_GPU_PCI_ADDR not set — auto-detecting a GPU on the same PCIe NUMA node as ${DOCA_IB_DEVICE} on each node..."
  SERVER_GPU_PCI_ADDR="$(detect_gpu_pci_for_ib_device "$SERVER" "$DOCA_IB_DEVICE")"
  CLIENT_GPU_PCI_ADDR="$(detect_gpu_pci_for_ib_device "$CLIENT" "$DOCA_IB_DEVICE")"

  if [ -z "$SERVER_GPU_PCI_ADDR" ] || [ -z "$CLIENT_GPU_PCI_ADDR" ]; then
    error "Could not auto-detect a GPU on the same PCIe NUMA node as ${DOCA_IB_DEVICE} on"
    [ -z "$SERVER_GPU_PCI_ADDR" ] && error "  ${SERVER} (server)"
    [ -z "$CLIENT_GPU_PCI_ADDR" ] && error "  ${CLIENT} (client)"
    error "GPU-NIC pairing is a real hardware precondition, not something to guess wrong."
    error "Confirm manually ('nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader' and"
    error "'cat /sys/class/infiniband/${DOCA_IB_DEVICE}/device/numa_node' on that node) and set"
    error "DOCA_GPU_PCI_ADDR explicitly, e.g.: DOCA_GPU_PCI_ADDR=0000:CA:00.0 sbatch ..."
    record_result "$STAGE" FAIL "GPU-NIC pairing auto-detection failed — see above"
    exit 1
  fi
  log "Auto-detected: server=${SERVER_GPU_PCI_ADDR}  client=${CLIENT_GPU_PCI_ADDR}"
fi

OUT_DIR="${LOG_ROOT}/doca_gpunetio_lat/run-${SLURM_JOB_ID}"
mkdir -p "$OUT_DIR"

banner "DOCA GPUNetIO ib_write_lat — job ${SLURM_JOB_ID}"
log "Server: $SERVER (GPU ${SERVER_GPU_PCI_ADDR})   Client: $CLIENT (GPU ${CLIENT_GPU_PCI_ADDR})"
log "IB device: ${DOCA_IB_DEVICE}   GID index: ${DOCA_GID_INDEX}"

# --- Build (idempotent: skip if binaries already exist) ---------------------
BUILD_STEP='
  set -e
  TOOL_DIR="'"${TOOL_DIR}"'"
  if [ ! -d "$TOOL_DIR" ]; then
    echo "FATAL: $TOOL_DIR not found. Confirm DOCA_TOOLS_ROOT and that this DOCA install ships gpunetio_ib_write_lat." >&2
    exit 2
  fi
  BUILD_DIR="$TOOL_DIR/build"
  if [ ! -x "$BUILD_DIR/client/gpunetio_ib_write_lat_client" ] || [ ! -x "$BUILD_DIR/server/gpunetio_ib_write_lat_server" ]; then
    echo "Building gpunetio_ib_write_lat (binaries not found under $BUILD_DIR)..."
    meson setup "$BUILD_DIR" "$TOOL_DIR" --reconfigure 2>&1 || meson setup "$BUILD_DIR" "$TOOL_DIR"
    meson compile -C "$BUILD_DIR"
  fi
  "$BUILD_DIR/client/gpunetio_ib_write_lat_client" --help >/dev/null || echo "WARN: client --help failed, binary may not have built cleanly" >&2
  "$BUILD_DIR/server/gpunetio_ib_write_lat_server" --help >/dev/null || echo "WARN: server --help failed, binary may not have built cleanly" >&2
'

for node in "$SERVER" "$CLIENT"; do
  srun --overlap --nodes=1 --ntasks=1 --nodelist="$node" \
    --container-image="${DOCA_IMAGE}" \
    --container-name="${DOCA_CONTAINER_NAME}" \
    --container-mounts="${CONTAINER_MOUNTS}" \
    bash -c "$BUILD_STEP" 2>&1 | tee "${OUT_DIR}/build_${node}.log"
done

# --- Run: server first, then client -----------------------------------------
SERVER_LOG="${OUT_DIR}/server.log"
CLIENT_LOG="${OUT_DIR}/client.log"

srun --overlap --nodes=1 --ntasks=1 --nodelist="$SERVER" \
  --container-image="${DOCA_IMAGE}" \
  --container-name="${DOCA_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  bash -c "
    exec ${TOOL_DIR}/build/server/gpunetio_ib_write_lat_server \
      -d '${DOCA_IB_DEVICE}' --gpu '${SERVER_GPU_PCI_ADDR}' --gid-index '${DOCA_GID_INDEX}'
  " > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
sleep 5

if ! kill -0 "$SERVER_PID" 2>/dev/null; then
  error "Server failed to start on $SERVER — see ${SERVER_LOG}"
  tail -30 "$SERVER_LOG" | sed 's/^/    /'
  record_result "$STAGE" FAIL "server failed to start — see ${SERVER_LOG}"
  exit 1
fi

srun --overlap --nodes=1 --ntasks=1 --nodelist="$CLIENT" \
  --container-image="${DOCA_IMAGE}" \
  --container-name="${DOCA_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  bash -c "
    exec ${TOOL_DIR}/build/client/gpunetio_ib_write_lat_client \
      -c '${SERVER}' -d '${DOCA_IB_DEVICE}' --gpu '${CLIENT_GPU_PCI_ADDR}' --gid-index '${DOCA_GID_INDEX}'
  " > "$CLIENT_LOG" 2>&1
CLIENT_RC=$?

kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true

banner "DOCA GPUNetIO ib_write_lat result"
cat "$CLIENT_LOG"

if [ "$CLIENT_RC" -ne 0 ]; then
  error "Client exited ${CLIENT_RC} — see ${CLIENT_LOG} and ${SERVER_LOG}"
  record_result "$STAGE" FAIL "client exited ${CLIENT_RC} — see ${OUT_DIR}"
  exit 1
fi

# Output format (half-iter/full-iter/CUDA-side usec columns) is version-
# specific; look for a usec figure rather than assuming fixed columns.
# Quote median (or p99 for tail-sensitive workloads) alongside jitter, not
# a single number in isolation — see the doca-gpunetio-ib-write-lat skill's
# median/p99/jitter reporting taxonomy before treating this as final.
LAT_LINE=$(grep -iE 'usec|latency|median' "$CLIENT_LOG" | tail -1)
LAT_VALUE=$(echo "$LAT_LINE" | grep -oE '[0-9]+\.?[0-9]*' | head -1)

log "Parsed latency line: ${LAT_LINE:-none found}"

if [ -n "$LAT_VALUE" ] && [ "$DOCA_LAT_THRESHOLD_USEC" != "0" ]; then
  if awk -v lat="$LAT_VALUE" -v t="$DOCA_LAT_THRESHOLD_USEC" 'BEGIN{exit !(lat<=t)}'; then
    record_result "$STAGE" PASS "${LAT_VALUE} usec <= threshold ${DOCA_LAT_THRESHOLD_USEC} usec — see ${OUT_DIR}"
  else
    record_result "$STAGE" FAIL "${LAT_VALUE} usec > threshold ${DOCA_LAT_THRESHOLD_USEC} usec — see ${OUT_DIR}"
    exit 1
  fi
else
  record_result "$STAGE" PASS "completed, reported '${LAT_VALUE:-unknown}' usec (no threshold set) — see ${OUT_DIR}"
fi

echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
