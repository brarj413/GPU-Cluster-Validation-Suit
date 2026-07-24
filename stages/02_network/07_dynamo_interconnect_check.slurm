#!/bin/bash
#SBATCH --job-name=val-02-dynamo-interconnect
#SBATCH --partition=slinky
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 02 / TEST 7 — UCX/NIXL/NCCL/RDMA interconnect readiness (pre-deployment)
#
# Uses the `node` subcommand of the dynamo-interconnect-check skill's
# check_interconnect.py (vendored in lib/) in its LOCAL-HOST mode — no
# --pod/--namespace, since this is a pre-deployment Slurm gate on bare
# nodes, not a check against an already-running Dynamo/Kubernetes worker.
# Run standalone (no kubectl needed), it read-only-probes on each node:
#   - /dev/infiniband device nodes + `ibv_devinfo -l`
#   - `ibstat` port link state (flags "no Active IB port")
#   - GPUDirect RDMA (`nvidia_peermem`/`nv_peer_mem` kernel module loaded)
#   - GDRCopy device node
#   - NVLink presence in `nvidia-smi topo -m`
#
# This complements (does not replace) 00_ground_zero/04_ib_port_link_check
# (rate/width) and 00_ground_zero/03_fabric_manager_check (NVSwitch fabric):
# this test's unique value is confirming the GPUDirect RDMA and GDRCopy
# kernel modules that NIXL/UCX-based transports (and Dynamo disaggregated
# serving, if this cluster runs it later) depend on to avoid falling back
# to a slow staged-copy path.
#
# Each probe reports ok/warn/skipped (skipped = tool not present, treat as
# inconclusive, not a pass) per node; this wrapper additionally checks that
# NCCL can initialize over IB across the WHOLE allocation as the
# cross-node reachability half of "interconnect readiness" that a
# single-node probe cannot see.
#
# Usage:
#   sbatch --nodes=<N> stages/02_network/07_dynamo_interconnect_check.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="02_network-07_dynamo_interconnect_check"
CHECK_SCRIPT="${SUITE_ROOT}/stages/02_network/lib/check_interconnect.py"

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")

banner "UCX/NIXL/NCCL/RDMA interconnect readiness — job ${SLURM_JOB_ID}"
echo " Nodes: ${NODES[*]}"

OUT_DIR="${LOG_ROOT}/dynamo_interconnect/run-${SLURM_JOB_ID}"
mkdir -p "$OUT_DIR"

ANY_WARN=0
ANY_SKIPPED=0
ANY_NO_ACTIVE_IB=0

for node in "${NODES[@]}"; do
  JSON_OUT="${OUT_DIR}/${node}.json"
  srun --overlap --nodes=1 --ntasks=1 --nodelist="$node" \
    python3 "${CHECK_SCRIPT}" node > "${JSON_OUT}" 2>"${OUT_DIR}/${node}.err"

  if ! python3 -c "import json,sys; json.load(open('${JSON_OUT}'))" 2>/dev/null; then
    error "$node: check_interconnect.py did not return valid JSON — see ${OUT_DIR}/${node}.err"
    ANY_WARN=1
    continue
  fi

  echo "--- ${node} ---"
  python3 -c "
import json
d = json.load(open('${JSON_OUT}'))
for c in d['checks']:
    print(f\"  {c['name']:<20} {c['status']:<8} {c['detail'][:100]}\")
print(f\"  verdict: {d['verdict']}\")
"

  NODE_FAIL=$(python3 -c "import json; d=json.load(open('${JSON_OUT}')); print(d['counts']['fail'])")
  NODE_WARN=$(python3 -c "import json; d=json.load(open('${JSON_OUT}')); print(d['counts']['warn'])")
  NODE_SKIP=$(python3 -c "import json; d=json.load(open('${JSON_OUT}')); print(sum(1 for c in d['checks'] if c['status']=='skipped'))")
  # Only status=='warn' means ibstat actually ran and found no Active port --
  # a real, FAIL-worthy transport blocker. status=='skipped' means ibstat
  # isn't installed on this node at all (see check_interconnect.py's
  # RETURNCODE_COMMAND_NOT_FOUND handling) -- that's inconclusive, already
  # counted via ANY_SKIPPED below, and must NOT be treated as "link is down".
  NODE_NO_IB=$(python3 -c "
import json
d = json.load(open('${JSON_OUT}'))
print(1 if any(c['name']=='ib-link' and c['status']=='warn' for c in d['checks']) else 0)
")

  [ "$NODE_WARN" -gt 0 ] && ANY_WARN=1
  [ "$NODE_SKIP" -gt 0 ] && ANY_SKIPPED=1
  [ "$NODE_NO_IB" -eq 1 ] && ANY_NO_ACTIVE_IB=1
done

# --- Cross-node half: NCCL init over IB across the WHOLE allocation ---------
# A single-node probe cannot see whether nodes can actually reach each other;
# reuse the same all-reduce sanity check as 01_compute/01_gpu_connectivity.
banner "NCCL cross-node reachability (all-reduce over IB)"
NCCL_LOG="${OUT_DIR}/nccl_reachability.log"
NNODES="${SLURM_NNODES}"
torch_dist_env

srun --wait=60 --kill-on-bad-exit=1 --ntasks="${NNODES}" --ntasks-per-node=1 \
  --container-image="${COMPUTE_PREFLIGHT_IMAGE}" \
  --container-name="${COMPUTE_PREFLIGHT_CONTAINER_NAME}" \
  --container-mounts="${CONTAINER_MOUNTS},${SUITE_ROOT}:${SUITE_ROOT}" \
  bash -c "python3 -u -m torch.distributed.run --nproc_per_node 1 --nnodes ${NNODES} \
    --rdzv_endpoint ${MASTER_ADDR}:${MASTER_PORT} --rdzv_backend c10d --max_restarts 0 \
    ${SUITE_ROOT}/stages/01_compute/01_gpu_connectivity.py" \
  > "$NCCL_LOG" 2>&1
NCCL_RC=$?

if [ "$NCCL_RC" -ne 0 ]; then
  error "NCCL cross-node reachability check failed (exit ${NCCL_RC}) — see ${NCCL_LOG}"
fi

banner "Dynamo interconnect readiness summary"
if [ "$ANY_NO_ACTIVE_IB" -eq 1 ] || [ "$NCCL_RC" -ne 0 ]; then
  error "Transport blockers found — disaggregated serving / multi-node collectives will not be correct."
  record_result "$STAGE" FAIL "no-active-IB=${ANY_NO_ACTIVE_IB} nccl_rc=${NCCL_RC} — see ${OUT_DIR}"
  exit 1
elif [ "$ANY_WARN" -eq 1 ] || [ "$ANY_SKIPPED" -eq 1 ]; then
  warn "Potential transport gaps or inconclusive (skipped) probes — verify before trusting disagg/NIXL transport."
  record_result "$STAGE" WARN "warn=${ANY_WARN} skipped=${ANY_SKIPPED} — see ${OUT_DIR}"
else
  ok "No transport gaps detected by read-only checks; NCCL reachable across the allocation."
  record_result "$STAGE" PASS "all node probes ok, NCCL cross-node reachable — see ${OUT_DIR}"
fi

echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
