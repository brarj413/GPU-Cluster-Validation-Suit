# Contributing to GPU-Cluster-Validation-Suit

Thanks for considering a contribution. This suite is a set of Slurm scripts
that validate a multi-node NVIDIA GPU cluster before it's trusted for real
training — contributions that add coverage, fix a wrong assumption about a
cluster/framework convention, or make a check more portable are all welcome.

## Ground rules

- Be respectful and constructive in issues, PRs, and reviews — see the
  [Code of Conduct](CODE_OF_CONDUCT.md).
- Found a security concern (a script that could leak a secret, run something
  unsafe, or execute untrusted input)? Report it privately per
  [SECURITY.md](SECURITY.md) instead of opening a public issue/PR.
- No license is currently attached to this repository (see the README's
  License section) — by opening a PR you're contributing under whatever
  terms the maintainer later chooses for the project; if that matters to
  you, ask before investing significant effort.

## Before you start

For anything beyond a small fix (a new check, a new stage, a change to
`common/00_common.sh` or `run_all.sh`), open an issue first describing what
you want to add and why. This avoids duplicated effort and lets us agree on
where a new check belongs before you write it.

## Repo conventions

Read [README.md](README.md) first for the overall stage layout. When adding
or editing a script, match the existing conventions:

- **Source `common/00_common.sh` first.** Every `.slurm` script starts with:
  ```bash
  SUITE_ROOT="${SUITE_ROOT:-/opt/nvidia-validation-suite}"
  source "${SUITE_ROOT}/common/00_common.sh"
  ```
  Do not hardcode cluster specifics (HCA lists, container images, node
  counts) directly in a script — add or reuse a variable in the appropriate
  `env/*.env` file instead.
- **No hardcoded secrets, ever.** No API keys, tokens, or passwords in any
  script, config, or committed log. `WANDB_API_KEY` and similar must be read
  from the environment and degrade gracefully (skip, don't crash) when unset
  — follow the existing pattern in `stages/01_compute/*.py`.
- **Call `record_result <stage> <PASS|WARN|FAIL> "<detail>"` at the end of
  every script** so `run_all.sh` can report on it. Use the same
  `banner`/`log`/`ok`/`warn`/`error` helpers from `common/00_common.sh` for
  output instead of bare `echo` for anything status-relevant.
- **Exit 0 on PASS/WARN, non-zero on FAIL.** `run_all.sh` gates on the
  script's actual exit code via `sbatch --wait`.
- **Document required env vars in the script's header comment.** For
  anything that genuinely can't be defaulted (e.g. `AUTOMODEL_ENTRYPOINT` in
  `stages/03_distributed_training/04_nemo_automodel_distributed.slurm` names
  a specific recipe script inside a checkout) use an explicit
  `error "X is required" ...; exit 1` check, not a guessed default. For
  things that CAN be safely defaulted to an auto-bootstrapped location (e.g.
  `MEGATRON_LM_ROOT` defaults to a shared cache path set up by
  `stages/03_distributed_training/00_bootstrap_checkouts.slurm`), default
  the variable in the appropriate `env/*.env` file, but still fail clearly
  — checking the actual precondition (e.g. `[ ! -d "$PATH" ]`, pointing at
  the bootstrap script) — rather than silently proceeding against a path
  that doesn't exist yet.
- **Prefer editing an existing script over adding a new one** when the
  change is a fix or a small extension of an existing check. Add a new
  script only for a genuinely new check, numbered to sort correctly within
  its stage directory (e.g. `05_...` follows `04_...`).

## Testing a change without a live cluster

There's no requirement to have Slurm access to contribute — most changes can
be verified statically:

```bash
# Syntax-check every shell/Slurm script
find . -name "*.slurm" -o -name "*.sh" | xargs -n1 bash -n

# Compile-check every Python script
find . -name "*.py" | xargs -n1 python3 -m py_compile

# Confirm the env files still source cleanly in order
bash -c "set -euo pipefail; source env/cluster.env; source env/containers.env; source env/nccl.env; source env/paths.env"

# Confirm run_all.sh still finds every script and the control flow is sane
./run_all.sh --dry-run
```

If you do have access to a Slurm cluster, please note in your PR description
which script(s) you actually ran `sbatch` against and what the result was —
this suite currently has no CI, so a real run report is valuable review
context.

## Pull request checklist

- [ ] Ran the static checks above with no new failures
- [ ] New/changed scripts document any required env vars in their header
      comment, with an explicit check-and-`exit 1` if unset
- [ ] No secrets, tokens, or cluster-identifying hostnames/IPs hardcoded
- [ ] README/stage table updated if you added a new stage or script
- [ ] PR description explains *why*, not just *what* (what gap this closes,
      what it was tested against)

## Reporting bugs / requesting checks

Open a GitHub issue with:
- What you expected the suite to catch or report, and what it actually did
- The specific script/stage involved
- Cluster shape (nodes, GPU model, fabric) if the issue is environment-specific
- Relevant log excerpt from `results/<stage>.status` or the script's own output

Please don't include full logs with hostnames, IP addresses, or internal
paths you'd rather not make public — redact or summarize instead.
