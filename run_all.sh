#!/bin/bash
# Staged, topology-aware orchestrator for the GPU cluster validation suite.

set -uo pipefail

SUITE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SUITE_ROOT
source "${SUITE_ROOT}/common/00_common.sh"
source "${SUITE_ROOT}/common/cluster_discovery.sh"

# stage_dir:script1.slurm script2.slurm ... (in run order)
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
AUTO_DETECT=1
AUTO_INSTALL=1
INSTALL_ONLY=0
DISCOVER_ONLY=0
LIST_STAGES=0
NODE_SCOPE=auto
ONLY_STAGES=""
SKIP_STAGES=""
RESUME_FROM=""
CLI_PARTITION=""
CLI_NODES=""
CLI_NODELIST=""
CLI_EXCLUDE=""
CLI_GPUS=""
CLI_IB_HCAS=""
CLI_IB_RATE=""
CLI_GID_INDEX=""
CLI_NETWORK_IFACE=""
CLI_PROBE_NODE=""
DISCOVERY_TIME="00:05:00"
RAN_ANY=()
FAILED_ANY=()
EXTRA_SBATCH_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  ./run_all.sh [selection] [discovery overrides] [run controls] [-- <sbatch args>]

Zero-configuration run:
  ./run_all.sh
    Detects a GPU Slurm partition, usable node count/list, GPUs per node,
    CPU count, bootstrap interface, and Active/LinkUp 400 Gb/s InfiniBand
    ports. The detected device:port list is exported to IB_HCA_LIST,
    NCCL_IB_HCA, and UCX_NET_DEVICES.

Selection:
  --stage NAME[,NAME...]   Run only named stages; may be repeated.
  --skip-stage NAME[...]   Skip named stages; may be repeated.
  --resume-from NAME       Start at this stage and continue to the end.
  --list-stages            List stage names and scripts, then exit.

Auto-discovery and overrides:
  --partition NAME         Slurm partition (otherwise prefer default GPU partition).
  --nodes N|all            Node count for scalable jobs (default: all usable nodes).
  --nodelist HOSTLIST      Restrict jobs to this Slurm hostlist.
  --exclude HOSTLIST       Exclude nodes from every submitted job.
  --gpus-per-node N        Physical GPU count per node.
  --ib-hcas DEV:PORT,...   Skip fabric probing and use this exact HCA list.
  --ib-rate GBPS           Required IB rate; exact match, default: 400.
  --gid-index N            NCCL/DOCA GID index, default: 0 for InfiniBand.
  --network-iface NAME     TCP/bootstrap interface (auto-detected otherwise).
  --probe-node NAME        Compute node used for ibstat/ibstatus probing.
  --discovery-time HH:MM:SS
                           Time limit for the one-node discovery srun.
  --no-auto-detect         Require all topology values from flags/env files.
  --discover-only          Print detected configuration and submit no tests.

Run controls:
  --auto-install           Install safe missing host packages and bootstrap
                           framework checkouts before their stages (default).
  --no-auto-install        Check only; never install packages or clone/sync.
  --install-only           Run automatic setup for selected stages, no tests.
  --node-scope MODE        auto (fleet tests use all nodes), all (every test
                           uses all nodes), or min (keep each script minimum).
  --continue-on-fail       Continue after failed jobs.
  --dry-run                Print sbatch commands without submitting tests.
                           Discovery still runs when Slurm is available.
  -h, --help               Show this help.
  -- <sbatch args>         Forward remaining arguments to every sbatch call.
                           These are appended last and override generated flags.

Environment overrides:
  SLURM_PARTITION, CLUSTER_NODE_COUNT, CLUSTER_NODELIST, GPUS_PER_NODE,
  NETWORK_IFNAME, IB_HCA_LIST, IB_EXPECTED_RATE_GBPS, IB_GID_INDEX,
  NCCL_IB_HCA, UCX_NET_DEVICES, SUITE_ROOT, LOG_ROOT and all image/path
  variables documented under env/.

Examples:
  ./run_all.sh
  ./run_all.sh --discover-only
  ./run_all.sh --stage 00_ground_zero,02_network --continue-on-fail
  ./run_all.sh --partition gpu --nodes 8 --exclude gpu-[09-10]
  ./run_all.sh --ib-rate 400 --probe-node b200-01
  ./run_all.sh --ib-hcas mlx5_0:1,mlx5_3:1,mlx5_4:1,mlx5_5:1
  ./run_all.sh --node-scope min --stage 03_distributed_training
  ./run_all.sh --install-only --stage 00_ground_zero,02_network
  ./run_all.sh --no-auto-install --stage 01_compute
  ./run_all.sh --dry-run -- --qos=validation --account=ml-team

Automatic setup safety:
  The suite installs ordinary user-space packages with apt/dnf/yum when
  root or passwordless sudo is available, and clones/syncs framework
  checkouts. It never installs or upgrades NVIDIA drivers, Fabric Manager,
  DCGM, firmware, Slurm, Pyxis/Enroot, PMIx, or kernel modules; those remain
  explicit failures with administrator guidance.
EOF
}

die_usage() {
  echo "ERROR: $*" >&2
  echo "Run './run_all.sh --help' for usage." >&2
  exit 2
}

take_value() {
  local option="$1" value="${2:-}"
  [ -n "$value" ] || die_usage "${option} requires a value"
}

append_csv() {
  local current="$1" addition="$2"
  if [ -n "$current" ]; then
    printf '%s,%s\n' "$current" "$addition"
  else
    printf '%s\n' "$addition"
  fi
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --stage|--stages)
      take_value "$1" "${2:-}"; ONLY_STAGES=$(append_csv "$ONLY_STAGES" "$2"); shift 2 ;;
    --skip-stage)
      take_value "$1" "${2:-}"; SKIP_STAGES=$(append_csv "$SKIP_STAGES" "$2"); shift 2 ;;
    --resume-from)
      take_value "$1" "${2:-}"; RESUME_FROM="$2"; shift 2 ;;
    --list-stages) LIST_STAGES=1; shift ;;
    --partition|-p)
      take_value "$1" "${2:-}"; CLI_PARTITION="$2"; shift 2 ;;
    --nodes|-N)
      take_value "$1" "${2:-}"; CLI_NODES="$2"; shift 2 ;;
    --nodelist|-w)
      take_value "$1" "${2:-}"; CLI_NODELIST="$2"; shift 2 ;;
    --exclude)
      take_value "$1" "${2:-}"; CLI_EXCLUDE="$2"; shift 2 ;;
    --gpus-per-node)
      take_value "$1" "${2:-}"; CLI_GPUS="$2"; shift 2 ;;
    --ib-hcas)
      take_value "$1" "${2:-}"; CLI_IB_HCAS="$2"; shift 2 ;;
    --ib-rate)
      take_value "$1" "${2:-}"; CLI_IB_RATE="$2"; shift 2 ;;
    --gid-index)
      take_value "$1" "${2:-}"; CLI_GID_INDEX="$2"; shift 2 ;;
    --network-iface)
      take_value "$1" "${2:-}"; CLI_NETWORK_IFACE="$2"; shift 2 ;;
    --probe-node)
      take_value "$1" "${2:-}"; CLI_PROBE_NODE="$2"; shift 2 ;;
    --discovery-time)
      take_value "$1" "${2:-}"; DISCOVERY_TIME="$2"; shift 2 ;;
    --node-scope)
      take_value "$1" "${2:-}"; NODE_SCOPE="$2"; shift 2 ;;
    --no-auto-detect) AUTO_DETECT=0; shift ;;
    --auto-install) AUTO_INSTALL=1; shift ;;
    --no-auto-install) AUTO_INSTALL=0; shift ;;
    --install-only) AUTO_INSTALL=1; INSTALL_ONLY=1; shift ;;
    --discover-only|--show-config) DISCOVER_ONLY=1; shift ;;
    --continue-on-fail) CONTINUE_ON_FAIL=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_SBATCH_ARGS=("$@"); break ;;
    *) die_usage "unknown argument: $1" ;;
  esac
done

case "$NODE_SCOPE" in auto|all|min) ;; *) die_usage "--node-scope must be auto, all, or min" ;; esac
case "$CLI_NODES" in ""|all) ;; *[!0-9]*|0) die_usage "--nodes must be a positive integer or 'all'" ;; esac
case "$CLI_GPUS" in ""|*[!0-9]*|0) [ -z "$CLI_GPUS" ] || die_usage "--gpus-per-node must be a positive integer" ;; esac
case "${CLI_IB_RATE:-${IB_EXPECTED_RATE_GBPS:-400}}" in *[!0-9]*|"") die_usage "--ib-rate must be an integer" ;; esac

if [ "$LIST_STAGES" -eq 1 ]; then
  for entry in "${STAGES[@]}"; do
    printf '%-28s %s\n' "${entry%%:*}" "${entry#*:}"
  done
  exit 0
fi

stage_exists() {
  local wanted="$1" entry
  for entry in "${STAGES[@]}"; do
    [ "${entry%%:*}" = "$wanted" ] && return 0
  done
  return 1
}

validate_stage_csv() {
  local values="$1" option="$2" value
  [ -n "$values" ] || return 0
  IFS=',' read -ra _stage_values <<< "$values"
  for value in "${_stage_values[@]}"; do
    stage_exists "$value" || die_usage "${option}: unknown stage '${value}'"
  done
}

validate_stage_csv "$ONLY_STAGES" "--stage"
validate_stage_csv "$SKIP_STAGES" "--skip-stage"
[ -z "$RESUME_FROM" ] || stage_exists "$RESUME_FROM" || die_usage "--resume-from: unknown stage '${RESUME_FROM}'"

csv_contains() {
  local csv="$1" wanted="$2" value
  IFS=',' read -ra _csv_values <<< "$csv"
  for value in "${_csv_values[@]}"; do
    [ "$value" = "$wanted" ] && return 0
  done
  return 1
}

fallback_or_fail() {
  local variable="$1" fallback="$2" message="$3"
  if [ "$DRY_RUN" -eq 1 ]; then
    warn "${message}; using dry-run placeholder '${fallback}'."
    printf -v "$variable" '%s' "$fallback"
  else
    error "$message"
    exit 1
  fi
}

discover_configuration() {
  local detected_nodes="" node_lines="" probe_output="" detected_gpu="" detected_cpu=""
  local configured_node_count="${CLUSTER_NODE_COUNT:-}" expanded_nodes="" expanded_excludes=""
  local effective_nodes="" effective_count=0 node

  SLURM_PARTITION="${CLI_PARTITION:-${SLURM_PARTITION:-}}"
  CLUSTER_NODE_COUNT="${CLI_NODES:-${CLUSTER_NODE_COUNT:-}}"
  [ "$CLUSTER_NODE_COUNT" = "all" ] && CLUSTER_NODE_COUNT=""
  CLUSTER_NODELIST="${CLI_NODELIST:-${CLUSTER_NODELIST:-}}"
  GPUS_PER_NODE="${CLI_GPUS:-${GPUS_PER_NODE:-}}"
  IB_HCA_LIST="${CLI_IB_HCAS:-${IB_HCA_LIST:-}}"
  IB_EXPECTED_RATE_GBPS="${CLI_IB_RATE:-${IB_EXPECTED_RATE_GBPS:-400}}"
  IB_GID_INDEX="${CLI_GID_INDEX:-${IB_GID_INDEX:-0}}"
  NETWORK_IFNAME="${CLI_NETWORK_IFACE:-${NETWORK_IFNAME:-}}"
  PROBE_NODE="${CLI_PROBE_NODE:-}"

  if [ "$AUTO_DETECT" -eq 1 ]; then
    if [ -z "$SLURM_PARTITION" ]; then
      SLURM_PARTITION=$(detect_slurm_partition || true)
      [ -n "$SLURM_PARTITION" ] ||
        fallback_or_fail SLURM_PARTITION "<auto-gpu-partition>" \
          "could not detect a usable Slurm partition with sinfo"
    fi

    if [[ "$SLURM_PARTITION" != \<* ]]; then
      node_lines=$(detect_partition_nodes "$SLURM_PARTITION" || true)
      if [ -z "$CLUSTER_NODELIST" ] && [ -n "$node_lines" ]; then
        CLUSTER_NODELIST=$(printf '%s\n' "$node_lines" | paste -sd, -)
      fi
      if [ -z "$CLUSTER_NODE_COUNT" ]; then
        detected_nodes=$(detect_partition_node_count "$SLURM_PARTITION" || true)
        CLUSTER_NODE_COUNT="$detected_nodes"
      fi
      if [ -z "$PROBE_NODE" ]; then
        PROBE_NODE=$(detect_probe_node "$SLURM_PARTITION" || true)
      fi
    fi

    # Do not auto-probe a node the operator explicitly excluded.
    if [ -z "$CLI_PROBE_NODE" ] && [ -n "$CLI_EXCLUDE" ] &&
       [ -n "$PROBE_NODE" ] && command -v scontrol >/dev/null 2>&1; then
      expanded_excludes=$(scontrol show hostnames "$CLI_EXCLUDE" 2>/dev/null || true)
      if printf '%s\n' "$expanded_excludes" | grep -Fqx "$PROBE_NODE"; then
        PROBE_NODE=""
        while IFS= read -r node; do
          [ -n "$node" ] || continue
          if ! printf '%s\n' "$expanded_excludes" | grep -Fqx "$node"; then
            PROBE_NODE="$node"
            break
          fi
        done <<< "$node_lines"
      fi
    fi

    [ -n "$CLUSTER_NODE_COUNT" ] ||
      fallback_or_fail CLUSTER_NODE_COUNT 2 \
        "could not determine the usable node count for partition '${SLURM_PARTITION}'"
    [ -n "$PROBE_NODE" ] ||
      fallback_or_fail PROBE_NODE "<auto-probe-node>" \
        "could not choose a compute node for topology discovery"

    if [[ "$PROBE_NODE" != \<* ]]; then
      if [ -z "$GPUS_PER_NODE" ]; then
        detected_gpu=$(detect_node_gpu_count "$PROBE_NODE" || true)
        GPUS_PER_NODE="$detected_gpu"
      fi
      detected_cpu=$(detect_node_cpu_count "$PROBE_NODE" || true)
    fi
    [ -n "$GPUS_PER_NODE" ] ||
      fallback_or_fail GPUS_PER_NODE 8 \
        "could not determine GPUs per node from Slurm CfgTRES on '${PROBE_NODE}'"
    NODE_CPU_COUNT="${detected_cpu:-${NODE_CPU_COUNT:-}}"

    if [ -z "$IB_HCA_LIST" ] || [ -z "$NETWORK_IFNAME" ]; then
      if [[ "$PROBE_NODE" != \<* ]]; then
        log "Probing ${PROBE_NODE} with ibstat/ibstatus/sysfs for exact ${IB_EXPECTED_RATE_GBPS} Gb/s InfiniBand ports..."
        probe_output=$(probe_cluster_fabric "$SUITE_ROOT" "$SLURM_PARTITION" "$PROBE_NODE" \
          "$IB_EXPECTED_RATE_GBPS" "$DISCOVERY_TIME" 2>&1)
        probe_rc=$?
        if [ "$probe_rc" -eq 0 ]; then
          [ -n "$IB_HCA_LIST" ] ||
            IB_HCA_LIST=$(printf '%s\n' "$probe_output" | awk -F= '$1=="IB_HCA_LIST" {sub(/^[^=]*=/, ""); print; exit}')
          [ -n "$NETWORK_IFNAME" ] ||
            NETWORK_IFNAME=$(printf '%s\n' "$probe_output" | awk -F= '$1=="NETWORK_IFNAME" {sub(/^[^=]*=/, ""); print; exit}')
          PROBE_TOOL=$(printf '%s\n' "$probe_output" | awk -F= '$1=="PROBE_TOOL" {print $2; exit}')
        else
          warn "Fabric probe failed on ${PROBE_NODE}: ${probe_output//$'\n'/; }"
        fi
      fi
    fi
  fi

  # Resolve explicit hostlists and exclusions before finalizing the node
  # count. Otherwise `--nodelist=gpu-[01-04]` on a 32-node partition would
  # incorrectly request 32 nodes from a four-node candidate set, and
  # `--exclude` could make an all-node job impossible to schedule.
  if [ -n "$CLUSTER_NODELIST" ] && [[ "$CLUSTER_NODELIST" != \<* ]] &&
     command -v scontrol >/dev/null 2>&1; then
    expanded_nodes=$(scontrol show hostnames "$CLUSTER_NODELIST" 2>/dev/null || true)
    if [ -n "$CLI_EXCLUDE" ]; then
      expanded_excludes=$(scontrol show hostnames "$CLI_EXCLUDE" 2>/dev/null || true)
    fi
    while IFS= read -r node; do
      [ -n "$node" ] || continue
      if [ -n "$expanded_excludes" ] &&
         printf '%s\n' "$expanded_excludes" | grep -Fqx "$node"; then
        continue
      fi
      effective_nodes=$(append_csv "$effective_nodes" "$node")
      effective_count=$((effective_count + 1))
    done <<< "$expanded_nodes"

    [ -n "$effective_nodes" ] ||
      fallback_or_fail CLUSTER_NODELIST "<eligible-node-list>" \
        "the requested nodelist is empty after applying --exclude"
    if [ -n "$effective_nodes" ]; then
      CLUSTER_NODELIST="$effective_nodes"
    fi
    if [[ "$CLI_NODES" =~ ^[0-9]+$ ]] && [ "$CLI_NODES" -gt "$effective_count" ]; then
      error "--nodes=${CLI_NODES} exceeds the ${effective_count} nodes left by --nodelist/--exclude"
      exit 1
    elif [ "$CLI_NODES" = "all" ]; then
      CLUSTER_NODE_COUNT="$effective_count"
    elif [[ "$configured_node_count" =~ ^[0-9]+$ ]] &&
         [ "$configured_node_count" -gt "$effective_count" ]; then
      warn "Capping CLUSTER_NODE_COUNT=${configured_node_count} to ${effective_count} eligible nodes."
      CLUSTER_NODE_COUNT="$effective_count"
    elif [ -z "$CLI_NODES" ] && [ -z "$configured_node_count" ]; then
      CLUSTER_NODE_COUNT="$effective_count"
    fi
  fi

  [ -n "$SLURM_PARTITION" ] ||
    fallback_or_fail SLURM_PARTITION "<set-partition>" \
      "SLURM_PARTITION is required when auto-detection is disabled"
  [ -n "$CLUSTER_NODE_COUNT" ] ||
    fallback_or_fail CLUSTER_NODE_COUNT 2 \
      "CLUSTER_NODE_COUNT is required when auto-detection is disabled"
  [ -n "$GPUS_PER_NODE" ] ||
    fallback_or_fail GPUS_PER_NODE 8 \
      "GPUS_PER_NODE is required when auto-detection is disabled"
  [ -n "$IB_HCA_LIST" ] ||
    fallback_or_fail IB_HCA_LIST "<active-${IB_EXPECTED_RATE_GBPS}g-ib-device:port>" \
      "no Active/LinkUp InfiniBand port at exactly ${IB_EXPECTED_RATE_GBPS} Gb/s was detected; use --ib-hcas to override"
  [ -n "$NETWORK_IFNAME" ] ||
    fallback_or_fail NETWORK_IFNAME "<bootstrap-interface>" \
      "could not detect NETWORK_IFNAME; use --network-iface to override"

  CPUS_PER_TASK="${CPUS_PER_TASK:-${NODE_CPU_COUNT:-}}"
  NCCL_SOCKET_IFNAME="${CLI_NETWORK_IFACE:-${NCCL_SOCKET_IFNAME:-$NETWORK_IFNAME}}"
  [ -n "$NCCL_SOCKET_IFNAME" ] || NCCL_SOCKET_IFNAME="$NETWORK_IFNAME"
  if [ "${NCCL_BASELINE:-0}" != "1" ]; then
    NCCL_IB_HCA="${CLI_IB_HCAS:-${NCCL_IB_HCA:-$IB_HCA_LIST}}"
    [ -n "$NCCL_IB_HCA" ] || NCCL_IB_HCA="$IB_HCA_LIST"
  fi
  UCX_NET_DEVICES="${CLI_IB_HCAS:-${UCX_NET_DEVICES:-$IB_HCA_LIST}}"
  [ -n "$UCX_NET_DEVICES" ] || UCX_NET_DEVICES="$IB_HCA_LIST"
  NCCL_IB_GID_INDEX="${CLI_GID_INDEX:-${NCCL_IB_GID_INDEX:-$IB_GID_INDEX}}"

  export SLURM_PARTITION CLUSTER_NODE_COUNT CLUSTER_NODELIST GPUS_PER_NODE
  export CPUS_PER_TASK NODE_CPU_COUNT NETWORK_IFNAME IB_HCA_LIST
  export IB_EXPECTED_RATE_GBPS IB_GID_INDEX NCCL_SOCKET_IFNAME
  export NCCL_IB_HCA UCX_NET_DEVICES NCCL_IB_GID_INDEX
}

discover_configuration

print_configuration() {
  banner "Detected cluster configuration"
  printf ' %-22s %s\n' \
    "Partition:" "$SLURM_PARTITION" \
    "Usable nodes:" "$CLUSTER_NODE_COUNT" \
    "Node list:" "${CLUSTER_NODELIST:-<scheduler-selected>}" \
    "Probe node:" "${PROBE_NODE:-<none>}" \
    "GPUs per node:" "$GPUS_PER_NODE" \
    "CPUs per node:" "${NODE_CPU_COUNT:-<unknown>}" \
    "Bootstrap interface:" "$NETWORK_IFNAME" \
    "IB selection rule:" "InfiniBand + Active + LinkUp + exactly ${IB_EXPECTED_RATE_GBPS} Gb/s" \
    "IB/UCX devices:" "$IB_HCA_LIST" \
    "NCCL_IB_HCA:" "${NCCL_IB_HCA:-<baseline/unset>}" \
    "UCX_NET_DEVICES:" "$UCX_NET_DEVICES" \
    "GID index:" "$IB_GID_INDEX" \
    "Probe source:" "${PROBE_TOOL:-override/not-probed}"
}

print_configuration
[ "$DISCOVER_ONLY" -eq 1 ] && exit 0

if [ "$DRY_RUN" -ne 1 ] && ! command -v sbatch >/dev/null 2>&1; then
  error "sbatch is not available. Run this entry point on a Slurm login node."
  exit 1
fi

native_sbatch_value() {
  local path="$1" option="$2"
  sed -n "s/^#SBATCH --${option}=//p" "${SUITE_ROOT}/${path}" | head -1
}

node_count_for_script() {
  local path="$1" native
  native=$(native_sbatch_value "$path" nodes)
  native="${native:-1}"

  [ -n "$CLI_NODES" ] && [ "$CLI_NODES" != "all" ] && { echo "$CLUSTER_NODE_COUNT"; return; }
  [ "$NODE_SCOPE" = "all" ] && { echo "$CLUSTER_NODE_COUNT"; return; }
  [ "$NODE_SCOPE" = "min" ] && { echo "$native"; return; }

  case "$path" in
    stages/00_ground_zero/*)
      echo "$CLUSTER_NODE_COUNT" ;;
    stages/01_compute/01_gpu_connectivity.slurm|\
    stages/01_compute/03_gemm_fleet_wide.slurm|\
    stages/01_compute/04_gpu_clock_stability.slurm)
      echo "$CLUSTER_NODE_COUNT" ;;
    stages/02_network/01_ib_write_bw.slurm|\
    stages/02_network/02_ib_write_lat.slurm|\
    stages/02_network/00_install_dependencies.slurm|\
    stages/02_network/05_nccl_allreduce.slurm|\
    stages/02_network/06_nccl_collectives_sweep.slurm|\
    stages/02_network/07_dynamo_interconnect_check.slurm)
      echo "$CLUSTER_NODE_COUNT" ;;
    stages/03_distributed_training/01_mcore_smoke_test.slurm|\
    stages/03_distributed_training/03_nemo_mbridge_multi_node.slurm|\
    stages/03_distributed_training/04_nemo_automodel_distributed.slurm|\
    stages/04_resiliency/01_nemo_mbridge_resiliency.slurm|\
    stages/05_performance/01_parallelism_strategy_recommendation.slurm)
      echo "$CLUSTER_NODE_COUNT" ;;
    *) echo "$native" ;;
  esac
}

build_sbatch_args() {
  local path="$1" forced_node="${2:-}" nodes native_gpus native_tasks native_cpus cpus
  GENERATED_SBATCH_ARGS=(--wait "--partition=${SLURM_PARTITION}")
  nodes=$(node_count_for_script "$path")
  GENERATED_SBATCH_ARGS+=("--nodes=${nodes}")

  if [ -n "$forced_node" ]; then
    GENERATED_SBATCH_ARGS+=("--nodelist=${forced_node}" "--array=0")
  elif [ -n "$CLUSTER_NODELIST" ]; then
    GENERATED_SBATCH_ARGS+=("--nodelist=${CLUSTER_NODELIST}")
  fi
  [ -z "$CLI_EXCLUDE" ] || GENERATED_SBATCH_ARGS+=("--exclude=${CLI_EXCLUDE}")

  native_gpus=$(native_sbatch_value "$path" gpus-per-node)
  native_tasks=$(native_sbatch_value "$path" ntasks-per-node)
  native_cpus=$(native_sbatch_value "$path" cpus-per-task)

  if [[ "$native_gpus" =~ ^[0-9]+$ ]] && [ "$native_gpus" -gt 1 ]; then
    GENERATED_SBATCH_ARGS+=("--gpus-per-node=${GPUS_PER_NODE}")
  fi
  if [[ "$native_tasks" =~ ^[0-9]+$ ]] && [ "$native_tasks" -gt 1 ] &&
     [[ "$native_gpus" =~ ^[0-9]+$ ]] && [ "$native_tasks" -eq "$native_gpus" ]; then
    GENERATED_SBATCH_ARGS+=("--ntasks-per-node=${GPUS_PER_NODE}")
  fi
  if [[ "$native_cpus" =~ ^[0-9]+$ ]] && [[ "${NODE_CPU_COUNT:-}" =~ ^[0-9]+$ ]]; then
    cpus="$native_cpus"
    if [[ "$native_tasks" =~ ^[0-9]+$ ]] && [ "$native_tasks" -gt 1 ]; then
      cpus=$((NODE_CPU_COUNT / GPUS_PER_NODE))
      [ "$cpus" -gt 0 ] || cpus=1
    elif [ "$cpus" -gt "$NODE_CPU_COUNT" ]; then
      cpus="$NODE_CPU_COUNT"
    fi
    GENERATED_SBATCH_ARGS+=("--cpus-per-task=${cpus}")
  fi
  if [ "${#EXTRA_SBATCH_ARGS[@]}" -gt 0 ]; then
    GENERATED_SBATCH_ARGS+=("${EXTRA_SBATCH_ARGS[@]}")
  fi
}

render_command() {
  printf '[dry-run] (cd %q && sbatch ' "$SUITE_ROOT"
  printf '%q ' "${GENERATED_SBATCH_ARGS[@]}"
  printf '%q)\n' "$1"
}

print_summary() {
  banner "Validation suite summary"
  if [ ! -d "${LOG_ROOT}" ] || ! compgen -G "${LOG_ROOT}/*.status" >/dev/null; then
    echo " No results/*.status files found yet."
    return
  fi
  printf "%-55s %-8s %-12s %s\n" "STAGE" "STATUS" "JOB_ID" "DETAIL"
  local f name status jobid detail _ts
  for f in "${LOG_ROOT}"/*.status; do
    name=$(basename "$f" .status)
    IFS=$'\t' read -r _ts status jobid detail < "$f"
    printf "%-55s %-8s %-12s %s\n" "$name" "$status" "$jobid" "$detail"
  done
}

handle_failure() {
  local label="$1" rc="$2"
  error "${label} FAILED (sbatch exit ${rc})"
  FAILED_ANY+=("$label")
  OVERALL_FAIL=1
  if [ "$CONTINUE_ON_FAIL" -ne 1 ]; then
    error "Stopping at first failure (pass --continue-on-fail to keep running)."
    print_summary
    exit 1
  fi
}

submit_script() {
  local path="$1" label="$2" forced_node="${3:-}" rc
  build_sbatch_args "$path" "$forced_node"
  RAN_ANY+=("$label")

  if [ "$DRY_RUN" -eq 1 ]; then
    render_command "$path"
    return 0
  fi

  log "Submitting ${label} (blocking on sbatch --wait)..."
  if (cd "$SUITE_ROOT" && sbatch "${GENERATED_SBATCH_ARGS[@]}" "$path"); then
    ok "${label} PASSED"
  else
    rc=$?
    handle_failure "$label" "$rc"
  fi
}

TRAINING_BOOTSTRAPPED=0
run_stage_setup() {
  local stage="$1"
  [ "$AUTO_INSTALL" -eq 1 ] || return 0

  case "$stage" in
    00_ground_zero)
      submit_script "stages/00_ground_zero/00_install_dependencies.slurm" \
        "${stage}/automatic-host-dependency-install"
      ;;
    02_network)
      submit_script "stages/02_network/00_install_dependencies.slurm" \
        "${stage}/automatic-host-dependency-install"
      ;;
    03_distributed_training|04_resiliency|05_performance)
      if [ "$TRAINING_BOOTSTRAPPED" -eq 0 ]; then
        submit_script "stages/03_distributed_training/00_install_dependencies.slurm" \
          "03_distributed_training/automatic-host-dependency-install"
        submit_script "stages/03_distributed_training/00_bootstrap_checkouts.slurm" \
          "03_distributed_training/automatic-checkout-bootstrap"
        TRAINING_BOOTSTRAPPED=1
      fi
      ;;
  esac
}

banner "NVIDIA GPU Validation Suite"
printf ' Dry run:              %s\n' "$([ "$DRY_RUN" -eq 1 ] && echo yes || echo no)"
printf ' Automatic setup:      %s\n' "$([ "$AUTO_INSTALL" -eq 1 ] && echo enabled || echo disabled)"
printf ' Install only:         %s\n' "$([ "$INSTALL_ONLY" -eq 1 ] && echo yes || echo no)"
printf ' Node scope:           %s\n' "$NODE_SCOPE"
printf ' Selected stages:      %s\n' "${ONLY_STAGES:-<all>}"
printf ' Skipped stages:       %s\n' "${SKIP_STAGES:-<none>}"
printf ' Extra sbatch args:    %s\n' "${EXTRA_SBATCH_ARGS[*]:-<none>}"

OVERALL_FAIL=0
RESUME_REACHED=0
[ -z "$RESUME_FROM" ] && RESUME_REACHED=1

for entry in "${STAGES[@]}"; do
  stage="${entry%%:*}"
  scripts="${entry#*:}"

  [ "$stage" = "$RESUME_FROM" ] && RESUME_REACHED=1
  [ "$RESUME_REACHED" -eq 1 ] || continue
  [ -z "$ONLY_STAGES" ] || csv_contains "$ONLY_STAGES" "$stage" || continue
  [ -z "$SKIP_STAGES" ] || ! csv_contains "$SKIP_STAGES" "$stage" || continue

  banner "Stage: ${stage}"
  run_stage_setup "$stage"
  [ "$INSTALL_ONLY" -eq 1 ] && continue
  for script in $scripts; do
    path="stages/${stage}/${script}"
    if [ ! -f "${SUITE_ROOT}/${path}" ]; then
      handle_failure "${stage}/${script}" 127
      continue
    fi

    # MAMF is one node per job. Submit one pinned job per detected node so
    # every node is tested exactly once; a plain Slurm array can schedule
    # multiple elements on the same node and silently miss part of a fleet.
    if [ "$NODE_SCOPE" = "auto" ] &&
       [ "$path" = "stages/01_compute/02_mamf_matmul_flops.slurm" ] &&
       [ -n "$CLUSTER_NODELIST" ] && [ -z "$CLI_NODES" ]; then
      while IFS= read -r mamf_node; do
        [ -n "$mamf_node" ] || continue
        submit_script "$path" "${stage}/${script}@${mamf_node}" "$mamf_node"
      done < <(scontrol show hostnames "$CLUSTER_NODELIST" 2>/dev/null || printf '%s\n' "$CLUSTER_NODELIST" | tr ',' '\n')
    else
      submit_script "$path" "${stage}/${script}"
    fi
  done
done

print_summary
echo
echo "Submitted ${#RAN_ANY[@]} job(s); ${#FAILED_ANY[@]} failed."
if [ "${#FAILED_ANY[@]}" -gt 0 ]; then
  printf '  FAILED: %s\n' "${FAILED_ANY[@]}"
fi

[ "$OVERALL_FAIL" -eq 1 ] && exit 1
exit 0
