---
name: Bug report
about: A script produced a wrong result, crashed, or didn't behave as documented
title: "[BUG] "
labels: bug
assignees: ''
---

## Which script/stage

e.g. `stages/02_network/01_ib_write_bw.slurm`

## What happened

A clear description of the incorrect behavior — a wrong PASS/FAIL verdict,
a crash, a hang, output that doesn't match the header comment's description.

## Expected behavior

What you expected the script to report or do instead.

## Environment (as much as you can share)

- Cluster shape: (node count, GPU model, IB/RoCE fabric type — no need for
  hostnames/IPs)
- Container image/tag used (from `env/containers.env` or overridden)
- Relevant `env/*.env` overrides, if any
- Slurm version, if known

## Relevant log excerpt

Paste the relevant lines from the job's `.out`/`.err` or
`results/<stage>.status`. **Please redact hostnames, IP addresses, and any
internal paths you'd rather not make public.**

```
(paste here)
```

## Additional context

Anything else that might help — did this work before, is it cluster-specific,
etc.
