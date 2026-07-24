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

Run in this order (each stage assumes the previous one passed). **Every stage's
`00_check_dependencies.slurm` runs first** and checks that stage's required
host tools / container images are actually present, with a concrete "install
this package" hint per missing tool (e.g. `ibstat` missing → install
`infiniband-diags`, `dcgmi` missing → install `datacenter-gpu-manager`) —
this exists specifically because a missing tool can otherwise fail *silently*
deep inside a test (see [Verification status](#verification-status)).

For the two stages with real, auto-installable host package gaps
(`00_ground_zero` needs `infiniband-diags`; `02_network` needs `perftest` +
`infiniband-diags`), there's also an **opt-in** `00_install_dependencies.slurm`
alongside the check script. It is **not** run automatically by `run_all.sh` or
the check script — installing OS packages is a deliberate, explicit action
you run yourself when a check actually fails:

```bash
sbatch --nodes=<N> stages/00_ground_zero/00_install_dependencies.slurm  # infiniband-diags
sbatch --nodes=<N> stages/02_network/00_install_dependencies.slurm      # perftest + infiniband-diags
```

It auto-detects `apt`/`dnf`/`yum` and is idempotent. It deliberately does
**not** touch `dcgmi` (datacenter-gpu-manager) or `nvidia-fabricmanager` —
both must match your installed NVIDIA driver's major version, so installing
the wrong one can break a working node; the check script prints the exact
by-hand commands for those instead of guessing a version.

| # | Stage | What it checks |
|---|-------|-----------------|
| 00 | [`stages/00_ground_zero/`](stages/00_ground_zero) | Host tool dependency check, then: node inventory, driver/DCGM consistency, NVIDIA Fabric Manager / NVLink fabric health, IB/RoCE port link state — the cheapest checks, run first |
| 01 | [`stages/01_compute/`](stages/01_compute) | Container runtime/image dependency check, then: GPU-to-GPU NCCL connectivity across the fleet, per-GPU peak matmul FLOPS (MAMF), fleet-wide GEMM outlier detection, sustained-load clock/thermal stability |
| 02 | [`stages/02_network/`](stages/02_network) | Host tool + container image dependency check, then: `ib_write_bw`/`ib_write_lat` (CPU-initiated RDMA), DOCA GPUNetIO `ib_write_bw`/`ib_write_lat` (GPU-initiated RDMA), NCCL all-reduce + full collectives sweep, UCX/NIXL/RDMA interconnect readiness |
| 03 | [`stages/03_distributed_training/`](stages/03_distributed_training) | Container + framework checkout dependency check, then: real multi-node training smoke tests across three frameworks: Megatron-Core, NeMo Megatron-Bridge, and NeMo AutoModel — plus Megatron-Core's own unit test suite |
| 04 | [`stages/04_resiliency/`](stages/04_resiliency) | Container + fault-tolerance launcher dependency check, then: checkpoint save/resume and a simulated mid-training rank failure, confirming the cluster/framework actually survives a fault |
| 05 | [`stages/05_performance/`](stages/05_performance) | Container + framework checkout dependency check, then: TP/PP/CP/DP parallelism sizing recommendation + sanity check, TP/DP communication-overlap validation, GPU memory-tuning validation |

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

Stage 03 (distributed training), 04 (resiliency), and 05 (performance) need
real framework checkouts on shared storage — `MEGATRON_LM_ROOT`,
`MEGATRON_BRIDGE_ROOT`, `AUTOMODEL_ROOT`. These now default to
`${SUITE_ROOT}/.cache/checkouts/<name>` (`env/paths.env`) and are set up
automatically — run once:

```bash
sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm
```

This clones [Megatron-LM](https://github.com/NVIDIA/Megatron-LM),
[Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge), and
[NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel) (skipped if
already present) and syncs each one's dependencies inside the training
container. `MBRIDGE_RECIPE` also now defaults to Megatron-Bridge's own
smallest worked-example recipe. Override any of these to point at a checkout
you already have instead.

`AUTOMODEL_ENTRYPOINT` and `AUTOMODEL_BASE_RECIPE` are the one thing that
genuinely can't be defaulted — they name a specific recipe script/config
inside your Automodel checkout. After bootstrapping, look under
`${AUTOMODEL_ROOT}/recipes/` or `.../examples/` and set them yourself; see
[`04_nemo_automodel_distributed.slurm`](stages/03_distributed_training/04_nemo_automodel_distributed.slurm)'s
header comment.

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
- Run `sbatch stages/03_distributed_training/00_bootstrap_checkouts.slurm`
  once before stage 03/04/05 (or point `MEGATRON_LM_ROOT` /
  `MEGATRON_BRIDGE_ROOT` / `AUTOMODEL_ROOT` at checkouts you already have),
  and set `AUTOMODEL_ENTRYPOINT`/`AUTOMODEL_BASE_RECIPE` for the AutoModel
  script — those two genuinely can't be defaulted.

A real example of why each stage's `00_check_dependencies.slurm` exists: on
the reference cluster, `04_ib_port_link_check.slurm` once reported every HCA
on every node as `CRITICAL` (`unknown`/`0 Gb/s`) even though the fabric was
completely healthy — the actual cause was `ibstat` not being on `PATH` in the
non-login shell that script's `srun` step used, and the "command not found"
error was silently swallowed by a `2>/dev/null`. That's now fixed (the
ground-zero scripts use a login shell), but it's exactly the class of failure
`00_check_dependencies.slurm` exists to catch up front, with a named package
to install, instead of a confusing false-CRITICAL report.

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
