#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

required=(
  common/install_host_dependencies.sh
  stages/00_ground_zero/00_install_dependencies.slurm
  stages/02_network/00_install_dependencies.slurm
  stages/03_distributed_training/00_install_dependencies.slurm
  stages/03_distributed_training/00_bootstrap_checkouts.slurm
)

for path in "${required[@]}"; do
  test -f "${ROOT}/${path}" || {
    echo "FAIL: required setup file is missing: ${path}" >&2
    exit 1
  }
done

for stage_dir in "${ROOT}"/stages/*; do
  test -f "${stage_dir}/00_check_dependencies.slurm" || {
    echo "FAIL: stage is missing 00_check_dependencies.slurm: ${stage_dir}" >&2
    exit 1
  }
done

while IFS= read -r script; do
  bash -n "$script"
done < <(find "$ROOT" -type f \( -name '*.sh' -o -name '*.slurm' \) -not -path '*/.git/*' | sort)

while IFS= read -r script; do
  python3 -m py_compile "$script"
done < <(find "$ROOT" -type f -name '*.py' -not -path '*/.git/*' | sort)

if grep -R -n -E 'OPT-IN.*NOT run automatically|test_comm_overlap.py did not report >=26' \
  "${ROOT}/stages" >/dev/null; then
  echo "FAIL: stale setup or hard-coded upstream test-count logic remains" >&2
  exit 1
fi

echo "All suite structure and syntax checks passed."
