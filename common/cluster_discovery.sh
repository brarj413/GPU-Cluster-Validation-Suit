#!/bin/bash
# Cluster discovery helpers for run_all.sh.
#
# This file is both sourced by the orchestrator and executed on one compute
# node with `--probe-local`. Keep the probe output machine-readable.

_slurm_state_is_usable() {
  local normalized
  normalized=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
  case "$normalized" in
    *down*|*drain*|*fail*|*maint*|*unknown*|*future*|*power_down*) return 1 ;;
    *) return 0 ;;
  esac
}

select_partition_from_sinfo() {
  awk -F'|' '
    {
      name=$1
      is_default=(name ~ /\*$/)
      sub(/\*$/, "", name)
      avail=tolower($2)
      nodes=$3+0
      gres=tolower($4)
      if (name == "" || avail != "up" || nodes < 1) next
      total[name] += nodes
      if (is_default) def[name]=1
      if (gres ~ /(^|[,[:space:]])gpu([:=,[:space:]]|$)/) gpu[name]=1
    }
    END {
      best=""; best_score=-1
      for (name in total) {
        score=(gpu[name] ? 1000000000 : 0) + (def[name] ? 100000000 : 0) + total[name]
        if (score > best_score || (score == best_score && name < best)) {
          best=name
          best_score=score
        }
      }
      if (best != "") print best
    }
  '
}

detect_slurm_partition() {
  command -v sinfo >/dev/null 2>&1 || return 1
  sinfo -h -o '%P|%a|%D|%G' 2>/dev/null | select_partition_from_sinfo
}

usable_node_count_from_sinfo() {
  local count state total=0
  while IFS='|' read -r count state; do
    [[ "$count" =~ ^[0-9]+$ ]] || continue
    if _slurm_state_is_usable "$state"; then
      total=$((total + count))
    fi
  done
  [ "$total" -gt 0 ] || return 1
  printf '%s\n' "$total"
}

detect_partition_node_count() {
  local partition="$1"
  command -v sinfo >/dev/null 2>&1 || return 1
  sinfo -h -p "$partition" -o '%D|%T' 2>/dev/null | usable_node_count_from_sinfo
}

detect_partition_nodes() {
  local partition="$1"
  command -v sinfo >/dev/null 2>&1 || return 1
  sinfo -N -h -p "$partition" -o '%N|%T' 2>/dev/null |
    while IFS='|' read -r node state; do
      [ -n "$node" ] || continue
      _slurm_state_is_usable "$state" && printf '%s\n' "$node"
    done |
    sort -u
}

detect_probe_node() {
  local partition="$1" node
  node=$(sinfo -N -h -p "$partition" -t idle,mix -o '%N' 2>/dev/null | awk 'NF {print; exit}')
  if [ -z "$node" ]; then
    node=$(detect_partition_nodes "$partition" | head -1)
  fi
  [ -n "$node" ] || return 1
  printf '%s\n' "$node"
}

cfg_tres_value() {
  local resource="$1"
  awk -v wanted="$resource" '
    {
      if (!match($0, /CfgTRES=[^ ]+/)) next
      value=substr($0, RSTART+8, RLENGTH-8)
      n=split(value, items, ",")
      typed_max=0
      for (i=1; i<=n; i++) {
        split(items[i], pair, "=")
        if (pair[1] == wanted) {
          print pair[2]+0
          exit
        }
        if (index(pair[1], wanted ":") == 1 && pair[2]+0 > typed_max) {
          typed_max=pair[2]+0
        }
      }
      if (typed_max > 0) {
        print typed_max
        exit
      }
    }
  '
}

detect_node_gpu_count() {
  local node="$1"
  command -v scontrol >/dev/null 2>&1 || return 1
  scontrol show node "$node" -o 2>/dev/null | cfg_tres_value 'gres/gpu'
}

detect_node_cpu_count() {
  local node="$1"
  command -v scontrol >/dev/null 2>&1 || return 1
  scontrol show node "$node" -o 2>/dev/null |
    awk 'match($0, /CPUTot=[0-9]+/) {print substr($0, RSTART+7, RLENGTH-7); exit}'
}

parse_ibstat_400_ports() {
  local expected_rate="${1:-400}"
  awk -v expected="$expected_rate" '
    function emit() {
      if (dev != "" && port != "" && state == "Active" && phys == "LinkUp" &&
          rate == expected && layer == "InfiniBand") {
        print dev ":" port
      }
    }
    /^CA / {
      emit()
      dev=$2
      gsub(/\047/, "", dev)
      port=state=phys=rate=layer=""
      next
    }
    /^[[:space:]]*Port[[:space:]]+[0-9]+:/ {
      emit()
      port=$2
      sub(/:$/, "", port)
      state=phys=rate=layer=""
      next
    }
    /^[[:space:]]*State:/ {
      state=$0
      sub(/^[^:]*:[[:space:]]*/, "", state)
      sub(/[[:space:]].*$/, "", state)
      next
    }
    /^[[:space:]]*Physical state:/ {
      phys=$0
      sub(/^[^:]*:[[:space:]]*/, "", phys)
      sub(/[[:space:]].*$/, "", phys)
      next
    }
    /^[[:space:]]*Rate:/ {
      value=$0
      sub(/^[^:]*:[[:space:]]*/, "", value)
      if (match(value, /^[0-9]+/)) rate=substr(value, RSTART, RLENGTH)+0
      next
    }
    /^[[:space:]]*Link layer:/ {
      layer=$0
      sub(/^[^:]*:[[:space:]]*/, "", layer)
      sub(/[[:space:]]+$/, "", layer)
      next
    }
    END { emit() }
  '
}

parse_ibstatus_400_ports() {
  local expected_rate="${1:-400}"
  awk -v expected="$expected_rate" '
    function emit() {
      if (dev != "" && port != "" && state ~ /ACTIVE/ && phys ~ /LinkUp/ &&
          rate == expected && layer == "InfiniBand") {
        print dev ":" port
      }
    }
    /^Infiniband device / {
      emit()
      dev=$3
      gsub(/\047/, "", dev)
      port=$5
      state=phys=rate=layer=""
      next
    }
    /^[[:space:]]*state:/ { state=$0; next }
    /^[[:space:]]*phys state:/ { phys=$0; next }
    /^[[:space:]]*rate:/ {
      value=$0
      sub(/^[^:]*:[[:space:]]*/, "", value)
      if (match(value, /^[0-9]+/)) rate=substr(value, RSTART, RLENGTH)+0
      next
    }
    /^[[:space:]]*link_layer:/ {
      layer=$0
      sub(/^[^:]*:[[:space:]]*/, "", layer)
      sub(/[[:space:]]+$/, "", layer)
      next
    }
    END { emit() }
  '
}

probe_sysfs_ib_ports() {
  local expected_rate="${1:-400}" sysfs_root="${2:-/sys/class/infiniband}"
  local device port_dir port state phys rate layer

  [ -d "$sysfs_root" ] || return 1
  for device in "$sysfs_root"/*; do
    [ -d "$device/ports" ] || continue
    for port_dir in "$device"/ports/*; do
      [ -d "$port_dir" ] || continue
      port="${port_dir##*/}"
      state=$(cat "$port_dir/state" 2>/dev/null || true)
      phys=$(cat "$port_dir/phys_state" 2>/dev/null || true)
      rate=$(awk '{print $1+0; exit}' "$port_dir/rate" 2>/dev/null || true)
      layer=$(cat "$port_dir/link_layer" 2>/dev/null || true)
      if [[ "$state" == *ACTIVE* ]] && [[ "$phys" == *LinkUp* ]] &&
         [ "$rate" = "$expected_rate" ] && [ "$layer" = "InfiniBand" ]; then
        printf '%s:%s\n' "${device##*/}" "$port"
      fi
    done
  done
}

detect_local_network_iface() {
  local iface="" candidate
  if command -v ip >/dev/null 2>&1; then
    iface=$(ip -o -4 route show default 2>/dev/null |
      awk '{for (i=1; i<=NF; i++) if ($i=="dev") {print $(i+1); exit}}')
    if [ -z "$iface" ]; then
      iface=$(ip -o link show up 2>/dev/null |
        awk -F': ' '$2 !~ /^lo(@|$)/ {sub(/@.*/, "", $2); print $2; exit}')
    fi
  fi
  if [ -z "$iface" ] && [ -r /proc/net/route ]; then
    iface=$(awk '$2=="00000000" && $4 ~ /0003/ {print $1; exit}' /proc/net/route)
  fi
  if [ -z "$iface" ] && [ -d /sys/class/net ]; then
    for candidate in /sys/class/net/*; do
      [ "${candidate##*/}" = lo ] || { iface="${candidate##*/}"; break; }
    done
  fi
  printf '%s\n' "$iface"
}

probe_local_fabric() {
  local expected_rate="${1:-400}" raw hcas iface source_tool
  raw=$(mktemp "${TMPDIR:-/tmp}/gpu-validation-ib.XXXXXX") || return 1

  hcas=""
  if command -v ibstat >/dev/null 2>&1 && ibstat >"$raw" 2>/dev/null; then
    hcas=$(parse_ibstat_400_ports "$expected_rate" <"$raw" | sort -V -u | paste -sd, -)
    source_tool=ibstat
  fi
  if [ -z "$hcas" ] &&
     command -v ibstatus >/dev/null 2>&1 && ibstatus >"$raw" 2>/dev/null; then
    hcas=$(parse_ibstatus_400_ports "$expected_rate" <"$raw" | sort -V -u | paste -sd, -)
    source_tool=ibstatus
  fi
  if [ -z "$hcas" ]; then
    hcas=$(probe_sysfs_ib_ports "$expected_rate" | sort -V -u | paste -sd, -)
    source_tool=sysfs
  fi
  rm -f "$raw"

  iface=$(detect_local_network_iface)

  printf 'PROBE_HOST=%s\n' "$(hostname -s)"
  printf 'PROBE_TOOL=%s\n' "$source_tool"
  printf 'IB_HCA_LIST=%s\n' "$hcas"
  printf 'NETWORK_IFNAME=%s\n' "$iface"
  [ -n "$hcas" ]
}

probe_cluster_fabric() {
  local suite_root="$1" partition="$2" node="$3" expected_rate="$4" time_limit="$5"
  command -v srun >/dev/null 2>&1 || return 1
  srun --partition="$partition" --nodes=1 --ntasks=1 --nodelist="$node" \
    --time="$time_limit" \
    bash -l "${suite_root}/common/cluster_discovery.sh" --probe-local "$expected_rate"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  case "${1:-}" in
    --probe-local) probe_local_fabric "${2:-400}" ;;
    *)
      echo "Usage: cluster_discovery.sh --probe-local [expected-rate-gbps]" >&2
      exit 2
      ;;
  esac
fi
