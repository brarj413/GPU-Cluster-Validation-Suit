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
# What "missing socket" means: when nvidia-fabricmanager starts successfully
# it creates a Unix socket at /run/nvidia-fabricmanager/socket. If that
# socket is absent, Fabric Manager is not running (or never started
# successfully) on that node — the package may be missing, the service may
# have crashed or not started after a reboot/driver upgrade, or the FM
# package version may not match the GPU driver version (NVIDIA ties FM
# releases to specific driver branches).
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
printf "%-14s %-10s %-8s %-14s %-14s %-8s %-16s %-9s\n" \
  "NODE" "FM_ACTIVE" "SOCKET" "DRIVER_VER" "FM_VER" "VER_OK" "NVLINK" "CRITICAL" | tee "${REPORT}"

any_critical=0
any_skipped=0

for node in "${NODES[@]}"; do
  out=$(timeout "$TIMEOUT_SECS" srun --overlap --nodelist="$node" --ntasks=1 --gres="gpu:${GPUS_PER_NODE}" --time=00:01:00 bash -lc '
    if command -v systemctl >/dev/null 2>&1; then
      fm_active=$(systemctl is-active nvidia-fabricmanager 2>/dev/null || echo unknown)
    else
      # Containerized/k8s-backed nodes have no host systemd in this PID
      # namespace; socket + NVLink mesh below are the only host-FM signals
      # visible from here.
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
        | awk "/^GPU[0-9]/ {for (i=2;i<=NF;i++) if (\$i ~ /^NV[0-9]+\$/) c++} END{print c+0}")
    fi

    echo "FM_ACTIVE=${fm_active}|SOCKET=${socket}|DRIVER_VER=${driver_ver}|FM_VER=${fm_ver}|NGPU=${ngpu:-0}|NV_PAIRS=${nv_pairs:-0}"
  ' 2>/dev/null)
  rc=$?

  if [ "$rc" -ne 0 ] || [ -z "$out" ]; then
    printf "%-14s %-10s %-8s %-14s %-14s %-8s %-16s %-9s\n" "$node" "SKIPPED" "-" "-" "-" "-" "-" "-" | tee -a "${REPORT}"
    any_skipped=1
    continue
  fi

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

  critical="no"
  if [ "$fm_active" != "n/a-no-systemd" ] && [ "$fm_active" != "active" ]; then critical="YES"; fi
  [ "$socket" != "yes" ] && critical="YES"
  [ "$ver_ok" = "NO" ] && critical="YES"
  case "$nvlink_status" in DEGRADED*) critical="YES" ;; esac

  printf "%-14s %-10s %-8s %-14s %-14s %-8s %-16s %-9s\n" \
    "$node" "$fm_active" "$socket" "$driver_ver" "$fm_ver" "$ver_ok" "$nvlink_status" "$critical" | tee -a "${REPORT}"

  [ "$critical" = "YES" ] && any_critical=1
done

banner "Fabric Manager result"
if [ "$any_critical" -eq 1 ]; then
  error "One or more nodes have Fabric Manager inactive, its socket missing, a driver/FM"
  error "major-version mismatch, or a degraded NVLink mesh. Multi-GPU NCCL/CUDA jobs"
  error "spanning these nodes may fail, hang, or silently fall back to a slower PCIe path."
  echo "  On the affected node (as a human, on the HOST, not in a container):"
  echo "    systemctl status nvidia-fabricmanager && journalctl -u nvidia-fabricmanager -e"
  echo "    nvidia-smi --query-gpu=driver_version --format=csv,noheader"
  echo "    nvidia-fabricmanager --version && nvidia-smi topo -m"
  echo "  If the service is down and versions match: systemctl enable --now nvidia-fabricmanager"
  echo "  Exclude affected nodes from later stages: sbatch --exclude=<node1>,<node2>,..."
  record_result "$STAGE" FAIL "one or more nodes CRITICAL — see ${REPORT}"
  exit 1
elif [ "$any_skipped" -eq 1 ]; then
  warn "No critical issues on checked nodes, but some nodes were busy/unreachable and skipped."
  record_result "$STAGE" WARN "some nodes skipped — see ${REPORT}"
else
  ok "Fabric Manager active with a live socket, driver/FM major versions match, full NVLink mesh."
  record_result "$STAGE" PASS "all nodes healthy"
fi
echo "FINISHED $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
