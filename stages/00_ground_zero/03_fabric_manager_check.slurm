#!/bin/bash
#SBATCH --job-name=val-00-fabric-manager
#SBATCH --partition=slinky
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --time=00:15:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
# NOTE: --output/--error above are relative to the sbatch submission
# directory — run `sbatch` from SUITE_ROOT, or override with an absolute path.

# =============================================================================
# STAGE 00 / TEST 3 — NVIDIA Fabric Manager / NVLink-NVSwitch fabric health
#
# Ported from a standalone check_fabric_manager.sh into this suite's Slurm
# convention. Closes a real coverage gap: a per-GPU DCGM/tensor-stress check
# can pass cleanly on every GPU while `nvidia-fabricmanager` — the service
# that manages the NVLink/NVSwitch interconnect fabric on HGX 8-GPU boards —
# is not running at all. DCGM's tensor/thermal tests stress each GPU
# independently; they do not prove the 8-GPU NVLink fabric linking them
# together is correctly configured.
#
# Two independent signals, in order of reliability:
#   1. `nvidia-smi -q`'s own per-GPU "Fabric" section (State/Status) --
#      driver-reported directly from the GPU, so it works even when this
#      Slurm node is itself a Kubernetes pod with no real systemd/host
#      /run visible (confirmed on this cluster: `systemctl is-active` and
#      the /run/nvidia-fabricmanager/socket check both report "unknown" in
#      that environment even when the fabric is genuinely fine). This is
#      the PRIMARY, authoritative signal when present.
#   2. `systemctl`/socket-file/`nvidia-fabricmanager --version` -- true
#      host-level signals, meaningful on bare-metal nodes but unreliable
#      inside a container/pod's mount+PID namespace. Kept as a secondary,
#      best-effort signal: only escalates to CRITICAL on its own if the
#      nvidia-smi Fabric section is absent (e.g. non-NVSwitch hardware or
#      an older driver without this field) or inconclusive.
#
# Why this runs on the bare host, not inside a container: /run/nvidia-
# fabricmanager and `systemctl` are host-level. A container's mount/PID
# namespace will not reliably show either even when the host is genuinely
# healthy, so this does NOT pass --container-image; it runs directly via
# bare `srun --overlap` on the host.
#
# This is diagnose-only — it does not `systemctl restart` anything. Fabric
# Manager governs an interconnect GPUs already in use may depend on;
# restarting it out from under a running multi-GPU job needs a human to
# confirm the node is actually idle first, not a background health check.
#
# Usage:
#   SUITE_ROOT=/path/to/NVIDIA-Validation-Suit sbatch --nodes=<N> \
#     stages/00_ground_zero/03_fabric_manager_check.slurm
# =============================================================================

set -uo pipefail

SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
source "${SUITE_ROOT}/common/00_common.sh"

STAGE="00_ground_zero-03_fabric_manager_check"
TIMEOUT_SECS="${TIMEOUT_SECS:-20}"

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")

banner "NVIDIA Fabric Manager / NVLink Fabric Health Check — job ${SLURM_JOB_ID:-manual}"
echo " Nodes checked:      ${#NODES[@]}"
echo " Expected GPUs/node: ${GPUS_PER_NODE}"

REPORT="${LOG_ROOT}/fabric_manager_${SLURM_JOB_ID:-manual}.tsv"
mkdir -p "${LOG_ROOT}"
printf "%-14s %-14s %-10s %-8s %-14s %-14s %-8s %-16s %-9s\n" \
  "NODE" "FABRIC_STATE" "FM_ACTIVE" "SOCKET" "DRIVER_VER" "FM_VER" "VER_OK" "NVLINK" "CRITICAL" | tee "${REPORT}"

# Payload written to a script file (rather than inlined as a single-quoted
# srun argument) so the nvidia-smi -q parsing below can use normal quoting
# without fighting the outer shell's escaping.
PAYLOAD_SCRIPT="${LOG_ROOT}/fabric_manager_payload.sh"
cat > "$PAYLOAD_SCRIPT" <<'INNEREOF'
#!/bin/bash
GPUS_PER_NODE="$1"

if command -v systemctl >/dev/null 2>&1; then
  fm_active=$(systemctl is-active nvidia-fabricmanager 2>/dev/null || echo unknown)
else
  # Containerized/k8s-backed nodes have no host systemd in this PID
  # namespace; nvidia-smi's own Fabric section (see below) is the
  # authoritative signal here instead.
  fm_active="n/a-no-systemd"
fi

if [ -S /run/nvidia-fabricmanager/socket ]; then socket=yes; else socket=no; fi

driver_ver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
[ -z "$driver_ver" ] && driver_ver="unknown"

fm_ver=$(nvidia-fabricmanager --version 2>/dev/null | grep -oE "[0-9]+\.[0-9]+\.[0-9]+" | head -1)
if [ -z "$fm_ver" ]; then
  fm_ver=$(dpkg -l 2>/dev/null | grep -i fabricmanager | grep -oE "[0-9]+\.[0-9]+\.[0-9]+" | head -1)
fi
[ -z "$fm_ver" ] && fm_ver="unknown"

ngpu=$(nvidia-smi -L 2>/dev/null | wc -l)

nv_pairs=0
if [ "${ngpu:-0}" -ge 2 ] 2>/dev/null; then
  nv_pairs=$(nvidia-smi topo -m 2>/dev/null \
    | awk '/^GPU[0-9]/ {for (i=2;i<=NF;i++) if ($i ~ /^NV[0-9]+$/) c++} END{print c+0}')
fi

# nvidia-smi -q's per-GPU "Fabric" section (State/Status), present on
# NVSwitch-based systems (e.g. HGX 8-GPU boards) with a driver new enough to
# report it. Driver-reported directly from the GPU, so it works regardless
# of whether this node's systemd/host /run is visible from here. Collapses
# all GPUs on the node into one summary: "n/a" if the section is absent
# entirely (older driver / non-NVSwitch hardware), "ok" if every GPU
# reports Status=Success, otherwise the first non-Success status seen.
fabric_state=$(nvidia-smi -q 2>/dev/null | awk '
  BEGIN { seen = 0; bad = "" }
  /^[[:space:]]*Fabric[[:space:]]*$/ { infab = 1; next }
  infab && /Status[[:space:]]*:/ {
    seen = 1
    split($0, parts, ":")
    val = parts[2]
    gsub(/^[[:space:]]+|[[:space:]]+$/, "", val)
    if (val != "Success" && bad == "") bad = val
    infab = 0
  }
  END {
    if (seen == 0) print "n/a"
    else if (bad == "") print "ok"
    else print bad
  }
')

echo "FABRIC_STATE=${fabric_state}|FM_ACTIVE=${fm_active}|SOCKET=${socket}|DRIVER_VER=${driver_ver}|FM_VER=${fm_ver}|NGPU=${ngpu:-0}|NV_PAIRS=${nv_pairs:-0}"
INNEREOF
chmod +x "$PAYLOAD_SCRIPT"

any_critical=0
any_skipped=0

for node in "${NODES[@]}"; do
  out=$(timeout "$TIMEOUT_SECS" srun --overlap --nodelist="$node" --ntasks=1 --gres="gpu:${GPUS_PER_NODE}" --time=00:01:00 \
    bash -l "$PAYLOAD_SCRIPT" "$GPUS_PER_NODE" 2>/dev/null)
  rc=$?

  if [ "$rc" -ne 0 ] || [ -z "$out" ]; then
    printf "%-14s %-14s %-10s %-8s %-14s %-14s %-8s %-16s %-9s\n" "$node" "-" "SKIPPED" "-" "-" "-" "-" "-" "-" | tee -a "${REPORT}"
    any_skipped=1
    continue
  fi

  fabric_state=$(echo "$out" | grep -oP 'FABRIC_STATE=\K[^|]*')
  fm_active=$(echo "$out" | grep -oP 'FM_ACTIVE=\K[^|]*')
  socket=$(echo "$out" | grep -oP 'SOCKET=\K[^|]*')
  driver_ver=$(echo "$out" | grep -oP 'DRIVER_VER=\K[^|]*')
  fm_ver=$(echo "$out" | grep -oP 'FM_VER=\K[^|]*')
  ngpu=$(echo "$out" | grep -oP 'NGPU=\K[^|]*')
  nv_pairs=$(echo "$out" | grep -oP 'NV_PAIRS=\K[^|]*')

  # Version check compares the leading MAJOR component only — a heuristic,
  # not an authoritative compatibility matrix. A MAJOR mismatch is a strong
  # "definitely broken" signal; matching majors does not guarantee full
  # compatibility. Always cross-check NVIDIA's driver/FM compatibility table
  # for the exact branch in use before treating "yes" as a full guarantee.
  ver_ok="unknown"
  if [ "$driver_ver" != "unknown" ] && [ "$fm_ver" != "unknown" ]; then
    d_major=$(echo "$driver_ver" | cut -d. -f1)
    f_major=$(echo "$fm_ver" | cut -d. -f1)
    if [ -n "$d_major" ] && [ "$d_major" = "$f_major" ]; then ver_ok="yes"; else ver_ok="NO"; fi
  fi

  # NVLink fabric check: on a fully NVSwitch-connected node, every GPU-GPU
  # pair should show an "NVx" link in `nvidia-smi topo -m`'s matrix — expect
  # ngpu*(ngpu-1) NV-tagged cells. Only evaluated when this node shows the
  # expected GPU count, to avoid false positives on a partial allocation.
  nvlink_status="n/a"
  if [ "$ngpu" = "$GPUS_PER_NODE" ]; then
    expected_pairs=$(( ngpu * (ngpu - 1) ))
    if [ "${nv_pairs:-0}" -ge "$expected_pairs" ] 2>/dev/null; then
      nvlink_status="ok"
    else
      nvlink_status="DEGRADED(${nv_pairs:-0}/${expected_pairs})"
    fi
  fi

  # Critical determination: nvidia-smi's own Fabric State/Status is the
  # authoritative signal when present -- an explicit "ok" there means the
  # GPUs successfully joined the NVLink fabric, which overrides the
  # host-level systemctl/socket checks (unreliable in a pod/container
  # context, per this script's header comment). Only fall back to those
  # host-level signals for the critical determination when nvidia-smi's
  # Fabric section is absent ("n/a" -- older driver or non-NVSwitch
  # hardware) rather than a real reported failure.
  critical="no"
  if [ "$fabric_state" != "n/a" ] && [ "$fabric_state" != "ok" ]; then
    critical="YES"
  elif [ "$fabric_state" = "n/a" ]; then
    if [ "$fm_active" != "n/a-no-systemd" ] && [ "$fm_active" != "active" ] && [ "$fm_active" != "unknown" ]; then critical="YES"; fi
    [ "$socket" = "no" ] && critical="YES"
  fi
  [ "$ver_ok" = "NO" ] && critical="YES"
  case "$nvlink_status" in DEGRADED*) critical="YES" ;; esac

  printf "%-14s %-14s %-10s %-8s %-14s %-14s %-8s %-16s %-9s\n" \
    "$node" "$fabric_state" "$fm_active" "$socket" "$driver_ver" "$fm_ver" "$ver_ok" "$nvlink_status" "$critical" | tee -a "${REPORT}"

  [ "$critical" = "YES" ] && any_critical=1
done

banner "Fabric Manager result"
if [ "$any_critical" -eq 1 ]; then
  error "One or more nodes have a reported Fabric failure, Fabric Manager inactive, its socket"
  error "missing, a driver/FM major-version mismatch, or a degraded NVLink mesh. Multi-GPU"
  error "NCCL/CUDA jobs spanning these nodes may fail, hang, or silently fall back to PCIe."
  echo "  Check the FABRIC_STATE column first (nvidia-smi -q's own per-GPU report) -- if it"
  echo "  says anything other than ok/n/a, that's the authoritative signal. Otherwise, on the"
  echo "  affected node (as a human, on the HOST, not in a container):"
  echo "    systemctl status nvidia-fabricmanager && journalctl -u nvidia-fabricmanager -e"
  echo "    nvidia-smi --query-gpu=driver_version --format=csv,noheader"
  echo "    nvidia-fabricmanager --version && nvidia-smi -q && nvidia-smi topo -m"
  echo "  If the service is down and versions match: systemctl enable --now nvidia-fabricmanager"
  echo "  Exclude affected nodes from later stages: sbatch --exclude=<node1>,<node2>,..."
  record_result "$STAGE" FAIL "one or more nodes CRITICAL — see ${REPORT}"
  exit 1
elif [ "$any_skipped" -eq 1 ]; then
  warn "No critical issues on checked nodes, but some nodes were busy/unreachable and skipped."
  record_result "$STAGE" WARN "some nodes skipped — see ${REPORT}"
else
  ok "Fabric healthy (nvidia-smi -q and/or host-level signals), full NVLink mesh confirmed."
  record_result "$STAGE" PASS "all nodes healthy"
fi
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
