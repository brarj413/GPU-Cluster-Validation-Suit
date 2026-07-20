# GPU-Cluster-Validation-Suit

[![Shell Check](https://img.shields.io/badge/scripts-bash%20%2B%20slurm-4EAA25?logo=gnubash&logoColor=white)](#)
[![Issues](https://img.shields.io/github/issues/brarj413/NVIDIA-Validation-Suit)](https://github.com/brarj413/NVIDIA-Validation-Suit/issues)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

A Slurm-native validation suite for multi-node NVIDIA GPU distributed training
clusters — checks everything from ground-zero node health through NCCL/IB
bandwidth and latency to real multi-node training, fault-tolerance, and
performance-tuning validation, before you trust a cluster with a real
training run.

## Table of contents

- [Stages](#stages)
- [Layout](#layout)
- [Before you run anything: edit `env/`](#before-you-run-anything-edit-env)
- [Running](#running)
- [Skills used to build this suite](#skills-used-to-build-this-suite)
- [Verification status](#verification-status)
- [Contributing](#contributing)
- [License](#license)

## Stages

Run in this order (each stage assumes the previous one passed):

| # | Stage | What it checks |
|---|-------|-----------------|
| 00 | [`stages/00_ground_zero/`](stages/00_ground_zero) | Node inventory, driver/DCGM consistency, NVIDIA Fabric Manager / NVLink fabric health, IB/RoCE port link state — the cheapest checks, run first |
| 01 | [`stages/01_compute/`](stages/01_compute) | GPU-to-GPU NCCL connectivity across the fleet, per-GPU peak matmul FLOPS (MAMF), fleet-wide GEMM outlier detection, sustained-load clock/thermal stability |
| 02 | [`stages/02_network/`](stages/02_network) | `ib_write_bw`/`ib_write_lat` (CPU-initiated RDMA), DOCA GPUNetIO `ib_write_bw`/`ib_write_lat` (GPU-initiated RDMA), NCCL all-reduce + full collectives sweep, UCX/NIXL/RDMA interconnect readiness |
| 03 | [`stages/03_distributed_training/`](stages/03_distributed_training) | Real multi-node training smoke tests across three frameworks: Megatron-Core, NeMo Megatron-Bridge, and NeMo AutoModel — plus Megatron-Core's own unit test suite |
| 04 | [`stages/04_resiliency/`](stages/04_resiliency) | Checkpoint save/resume and a simulated mid-training rank failure, confirming the cluster/framework actually survives a fault |
| 05 | [`stages/05_performance/`](stages/05_performance) | TP/PP/CP/DP parallelism sizing recommendation + sanity check, TP/DP communication-overlap validation, GPU memory-tuning validation |

## Layout

```
env/            Separate, sourced env files — EDIT these for your cluster
common/         Shared helpers (00_common.sh), sourced by every stage script
stages/         The actual .slurm (and companion .py) scripts, by stage
run_all.sh      Staged orchestrator: submits every stage in order via `sbatch --wait`
results/        Created at runtime: per-run logs, CSVs, and results/<stage>.status files
```

Every `.slurm` script sources `common/00_common.sh`, which in turn sources all
four `env/*.env` files — nothing is hardcoded in a script that should instead
live in `env/`.

## Before you run anything: edit `env/`

| File | What to set |
|------|-------------|
| [`env/cluster.env`](env/cluster.env) | Slurm partition, node count, GPUs/node, **IB_HCA_LIST** (confirm with `ibstat -l`), GID index, expected link rate |
| [`env/containers.env`](env/containers.env) | Container images per workload category (defaults match a validated reference cluster — confirm tags for yours) |
| [`env/nccl.env`](env/nccl.env) | NCCL tuning defaults (IB HCA/GID pulled from `cluster.env`, NVLS disabled by default — see the file's comments before enabling) |
| [`env/paths.env`](env/paths.env) | `SUITE_ROOT` (must match wherever you deploy this repo on shared storage), `LOG_ROOT`, optional shared venv, optional W&B (never hardcode `WANDB_API_KEY`) |

Every `.slurm` script also expects `SUITE_ROOT` as an environment variable at
submission time (Slurm copies scripts to an ephemeral spool dir on the
compute node, so a script can't find its own location on shared storage any
other way):

```bash
export SUITE_ROOT=/path/to/NVIDIA-Validation-Suit
```

Stage 03 (distributed training), 04 (resiliency), and 05 (performance) also
require you to point at real framework checkouts on shared storage —
`MEGATRON_LM_ROOT`, `MEGATRON_BRIDGE_ROOT`, `AUTOMODEL_ROOT` — and, for the
Megatron-Bridge/AutoModel scripts, a recipe name from your checkout
(`MBRIDGE_RECIPE`, `AUTOMODEL_BASE_RECIPE`). These are deliberately **not**
defaulted — see each script's header comment for what's required.

## Running

Single stage, single script:

```bash
export SUITE_ROOT=/path/to/NVIDIA-Validation-Suit
sbatch --nodes=2 stages/02_network/01_ib_write_bw.slurm
```

The whole suite, in order, stopping at the first failure:

```bash
./run_all.sh
```

Just one stage, or keep going past failures:

```bash
./run_all.sh --stage 02_network
./run_all.sh --continue-on-fail
./run_all.sh --dry-run   # print the sbatch commands without submitting
```

Every script writes a one-line PASS/WARN/FAIL status to
`results/<stage>.status` (via `common/00_common.sh`'s `record_result()`),
which `run_all.sh` surfaces in its final summary table.

## Skills used to build this suite

Most stages were hand-ported from validated reference scripts for this
cluster. The distributed-training, resiliency, and performance stages were
generated with the corresponding NVIDIA skill for that framework:
`mcore-run-on-slurm`, `mcore-testing`, `nemo-mbridge-multi-node-slurm`,
`nemo-mbridge-resiliency`, `nemo-mbridge-perf-parallelism-strategies`,
`nemo-mbridge-perf-tp-dp-comm-overlap`, `nemo-mbridge-perf-memory-tuning`,
`nemo-automodel-distributed-training`, `dynamo-interconnect-check`,
`doca-gpunetio-ib-write-bw`, and `doca-gpunetio-ib-write-lat` (the last one's
`check_interconnect.py` helper is vendored under
`stages/02_network/lib/`, Apache-2.0 licensed — see file header).
`cupynumeric-migration-readiness` was left out — it's a NumPy-to-cuPyNumeric
porting readiness check, unrelated to training cluster validation.

## Verification status

This suite was built and statically verified (`bash -n` / `python3 -m
py_compile` on every script, plus a `run_all.sh --dry-run` dry run) in an
environment with no attached Slurm cluster. It has **not** been exercised
against a live `sbatch` submission. Before relying on it:

- Confirm every value in `env/cluster.env` (HCA list, expected link rate,
  partition name) against your actual fabric.
- Confirm the container image tags in `env/containers.env` match what's
  available on your cluster.
- Confirm the DOCA GPUNetIO tool paths/binary names in stage 02's DOCA
  scripts against your actual DOCA install (`ls /opt/mellanox/doca/tools/`)
  — these are version-specific.
- Supply real `MEGATRON_LM_ROOT` / `MEGATRON_BRIDGE_ROOT` / `AUTOMODEL_ROOT`
  checkouts and a real recipe name before running stage 03/04/05.

## Contributing

Bug reports, new checks, and cluster-specific fixes are welcome — see
[CONTRIBUTING.md](CONTRIBUTING.md) for the workflow, coding conventions, and
how to test a change without a live cluster. Please also read our
[Code of Conduct](CODE_OF_CONDUCT.md). To report a security issue (e.g. a
script that could leak credentials or run something unsafe), see
[SECURITY.md](SECURITY.md) instead of opening a public issue.

## License

No license file is currently included in this repository. That means
default copyright applies — all rights reserved by the author — and the
code is **not** licensed for reuse, modification, or redistribution by
others despite being publicly visible on GitHub. If you want to use this
suite beyond viewing/forking for reference, contact the repository owner.
