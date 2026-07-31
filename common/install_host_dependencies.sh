#!/bin/bash
# Idempotent node-local package installer used by Slurm remediation jobs.
#
# Requirement syntax:
#   binary|comma-separated-package-candidates|required|description

set -uo pipefail

HOST=$(hostname -s)
REQUIREMENTS=("$@")
MISSING=()
FAIL=0

for requirement in "${REQUIREMENTS[@]}"; do
  IFS='|' read -r binary _packages _required _description <<< "$requirement"
  if command -v "$binary" >/dev/null 2>&1; then
    echo "[${HOST}] ${binary}: already present"
  else
    MISSING+=("$requirement")
  fi
done

[ "${#MISSING[@]}" -gt 0 ] || exit 0

PRIV=()
if [ "${EUID:-$(id -u)}" -ne 0 ]; then
  if command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then
    PRIV=(sudo -n)
  else
    echo "[${HOST}] FATAL: packages are missing, but this job is neither root nor allowed passwordless sudo." >&2
    echo "[${HOST}] Ask an administrator to install the packages listed below, or run with --no-auto-install." >&2
    for requirement in "${MISSING[@]}"; do
      printf '[%s]   %s\n' "$HOST" "$requirement" >&2
    done
    exit 3
  fi
fi

if command -v apt-get >/dev/null 2>&1; then
  PKG_MGR=apt
  export DEBIAN_FRONTEND=noninteractive
  "${PRIV[@]}" apt-get update -qq ||
    echo "[${HOST}] WARNING: apt metadata update failed; trying cached metadata." >&2
elif command -v dnf >/dev/null 2>&1; then
  PKG_MGR=dnf
elif command -v yum >/dev/null 2>&1; then
  PKG_MGR=yum
else
  echo "[${HOST}] FATAL: no supported package manager (apt-get/dnf/yum) found." >&2
  exit 2
fi
echo "[${HOST}] package manager: ${PKG_MGR}"

install_package() {
  local package="$1"
  case "$PKG_MGR" in
    apt) "${PRIV[@]}" apt-get install -y -qq "$package" ;;
    dnf) "${PRIV[@]}" dnf install -y -q "$package" ;;
    yum) "${PRIV[@]}" yum install -y -q "$package" ;;
  esac
}

for requirement in "${MISSING[@]}"; do
  IFS='|' read -r binary packages required description <<< "$requirement"
  IFS=',' read -ra candidates <<< "$packages"
  echo "[${HOST}] ${binary} missing (${description}); trying packages: ${packages}"
  for package in "${candidates[@]}"; do
    install_package "$package" || true
    command -v "$binary" >/dev/null 2>&1 && break
  done

  if command -v "$binary" >/dev/null 2>&1; then
    echo "[${HOST}] ${binary}: installed"
  elif [ "$required" = yes ]; then
    echo "[${HOST}] FATAL: ${binary} is still missing after trying ${packages}." >&2
    FAIL=1
  else
    echo "[${HOST}] WARNING: optional ${binary} is still missing." >&2
  fi
done

exit "$FAIL"
