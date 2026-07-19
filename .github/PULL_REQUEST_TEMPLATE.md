## What this changes and why

<!-- The problem/gap this closes, not just a restatement of the diff. -->

## Which script(s)/stage(s)

<!-- e.g. stages/02_network/01_ib_write_bw.slurm, or "new stage 06_..." -->

## Testing performed

- [ ] `find . -name "*.slurm" -o -name "*.sh" | xargs -n1 bash -n` — no new failures
- [ ] `find . -name "*.py" | xargs -n1 python3 -m py_compile` — no new failures
- [ ] `./run_all.sh --dry-run` still resolves every script with no "Missing script" lines
- [ ] Ran this against a real Slurm cluster: <!-- yes/no — if yes, note cluster shape and result -->

## Checklist

- [ ] New/changed scripts source `common/00_common.sh` and call `record_result`
      per [CONTRIBUTING.md](../CONTRIBUTING.md)'s conventions
- [ ] Any new required env var is documented in the script's header comment
      with an explicit `error "..."; exit 1` check, not a guessed default
- [ ] No secrets, tokens, or cluster-identifying hostnames/IPs are hardcoded
      anywhere in the diff
- [ ] README stage table / relevant docs updated if this adds a script or stage
