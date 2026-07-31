#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/common/cluster_discovery.sh"

assert_eq() {
  local expected="$1" actual="$2" label="$3"
  if [ "$expected" != "$actual" ]; then
    printf 'FAIL: %s\n  expected: %q\n  actual:   %q\n' "$label" "$expected" "$actual" >&2
    exit 1
  fi
  printf 'PASS: %s\n' "$label"
}

partition=$(select_partition_from_sinfo <<'EOF'
cpu|up|20|(null)
gpu-a|up|8|gpu:a100:8
gpu-b*|up|4|gpu:b200:8
gpu-down|down|99|gpu:h100:8
EOF
)
assert_eq "gpu-b" "$partition" "default GPU partition is preferred"

nodes=$(usable_node_count_from_sinfo <<'EOF'
4|idle
3|allocated
2|drain
1|down*
EOF
)
assert_eq "7" "$nodes" "unusable Slurm nodes are excluded"

gpu_count=$(cfg_tres_value gres/gpu <<'EOF'
NodeName=b200-01 CfgTRES=cpu=224,mem=2064000M,billing=224,gres/gpu=8,gres/gpu:b200=8
EOF
)
assert_eq "8" "$gpu_count" "generic GPU TRES count is parsed"

ibstat_ports=$(parse_ibstat_400_ports 400 <<'EOF'
CA 'mlx5_0'
        CA type: MT4129
        Number of ports: 1
        Port 1:
                State: Active
                Physical state: LinkUp
                Rate: 400
                Link layer: InfiniBand
CA 'mlx5_1'
        Number of ports: 1
        Port 1:
                State: Active
                Physical state: LinkUp
                Rate: 200
                Link layer: InfiniBand
CA 'mlx5_2'
        Number of ports: 1
        Port 1:
                State: Active
                Physical state: LinkUp
                Rate: 400
                Link layer: Ethernet
CA 'mlx5_3'
        Number of ports: 1
        Port 1:
                State: Down
                Physical state: Polling
                Rate: 400
                Link layer: InfiniBand
EOF
)
assert_eq "mlx5_0:1" "$ibstat_ports" "ibstat keeps only active 400G InfiniBand ports"

ibstatus_ports=$(parse_ibstatus_400_ports 400 <<'EOF'
Infiniband device 'mlx5_10' port 1 status:
        state:          4: ACTIVE
        phys state:     5: LinkUp
        rate:           400 Gb/sec (4X NDR)
        link_layer:     InfiniBand
Infiniband device 'mlx5_11' port 1 status:
        state:          4: ACTIVE
        phys state:     5: LinkUp
        rate:           200 Gb/sec (4X HDR)
        link_layer:     InfiniBand
EOF
)
assert_eq "mlx5_10:1" "$ibstatus_ports" "ibstatus fallback keeps only active 400G InfiniBand ports"

mock_dir=$(mktemp -d "${TMPDIR:-/tmp}/gpu-validation-mocks.XXXXXX")
trap 'rm -rf "$mock_dir"' EXIT

cat >"${mock_dir}/sinfo" <<'EOF'
#!/bin/bash
case "$*" in
  *"%P|%a|%D|%G"*) printf 'cpu|up|2|(null)\ngpu*|up|4|gpu:b200:8\n' ;;
  *"%D|%T"*) printf '3|idle\n1|allocated\n' ;;
  *"%N|%T"*) printf 'gpu-01|idle\ngpu-02|idle\ngpu-03|idle\ngpu-04|allocated\n' ;;
  *"-t idle,mix"*) printf 'gpu-01\n' ;;
  *) exit 1 ;;
esac
EOF

cat >"${mock_dir}/scontrol" <<'EOF'
#!/bin/bash
if [ "$1 $2" = "show node" ]; then
  echo "NodeName=$3 CPUTot=224 CfgTRES=cpu=224,mem=1M,gres/gpu=8,gres/gpu:b200=8"
elif [ "$1 $2" = "show hostnames" ]; then
  case "$3" in
    gpu-01,gpu-02,gpu-03,gpu-04) printf 'gpu-01\ngpu-02\ngpu-03\ngpu-04\n' ;;
    gpu-01|gpu-04) printf '%s\n' "$3" ;;
    *) printf '%s\n' "$3" | tr ',' '\n' ;;
  esac
else
  exit 1
fi
EOF

cat >"${mock_dir}/srun" <<'EOF'
#!/bin/bash
cat <<'OUT'
PROBE_HOST=gpu-01
PROBE_TOOL=ibstat
IB_HCA_LIST=mlx5_0:1,mlx5_3:1,mlx5_4:1,mlx5_5:1
NETWORK_IFNAME=bond0
OUT
EOF
chmod +x "${mock_dir}/sinfo" "${mock_dir}/scontrol" "${mock_dir}/srun"

integration_output=$(PATH="${mock_dir}:$PATH" "${ROOT}/run_all.sh" \
  --discover-only --exclude gpu-01)
printf '%s\n' "$integration_output" | grep -Fq "Partition:             gpu"
printf '%s\n' "$integration_output" | grep -Fq "Usable nodes:          3"
printf '%s\n' "$integration_output" | grep -Fq "Node list:             gpu-02,gpu-03,gpu-04"
printf '%s\n' "$integration_output" | grep -Fq "Probe node:            gpu-02"
printf '%s\n' "$integration_output" | grep -Fq "GPUs per node:         8"
printf '%s\n' "$integration_output" | grep -Fq "IB/UCX devices:        mlx5_0:1,mlx5_3:1,mlx5_4:1,mlx5_5:1"
printf 'PASS: end-to-end discovery applies hostlist exclusions and fabric probe\n'

dry_run_output=$(PATH="${mock_dir}:$PATH" "${ROOT}/run_all.sh" \
  --dry-run --stage 01_compute --exclude gpu-01)
mamf_jobs=$(printf '%s\n' "$dry_run_output" |
  grep -c '02_mamf_matmul_flops.slurm)' || true)
assert_eq "3" "$mamf_jobs" "MAMF is pinned once to each eligible node"
printf '%s\n' "$dry_run_output" |
  grep '01_gpu_connectivity.slurm)' |
  grep -Fq -- '--nodes=3'
printf '%s\n' "$dry_run_output" |
  grep '03_gemm_fleet_wide.slurm)' |
  grep -Fq -- '--ntasks-per-node=8'
printf 'PASS: generated sbatch commands scale fleet-capable compute checks\n'

echo "All cluster discovery tests passed."
