# Security Policy

## Scope

This repository contains Slurm/bash/Python scripts intended to run on
trusted, operator-controlled GPU cluster infrastructure. Security issues we
care about here include (non-exhaustive):

- A script that could leak a secret (API key, token, password) into logs,
  version control, or a world-readable path.
- A script that executes attacker-controlled input unsafely (e.g. command
  injection via an unsanitized env var or file path).
- A script that silently disables a safety check it claims to perform
  (giving a false PASS on a genuinely broken/insecure cluster state).
- Insecure defaults in `env/*.env` that would expose a cluster to
  unnecessary risk if used as-is.

This is a validation/diagnostic tool, not a network-facing service — so
things like "the DOCA GPUNetIO scripts require a GPU PCIe address" are
expected operator input, not a vulnerability.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for a security concern.

Instead:

1. If this repository has GitHub's private vulnerability reporting enabled
   (Security tab → "Report a vulnerability"), use that.
2. Otherwise, email the maintainer directly (see the repository's commit
   history / GitHub profile for a contact address) with:
   - A description of the issue and its potential impact
   - Steps to reproduce, or the specific script/line involved
   - Whether you believe it's already been exploited or is purely theoretical

We'll acknowledge reports as soon as reasonably possible and aim to follow
up with a fix or mitigation plan. Please give us a reasonable amount of time
to address an issue before any public disclosure.

## Handling Secrets in This Repo

If you discover a committed secret (API key, token, credential) anywhere in
this repository's history, report it privately per the process above rather
than filing a public issue that would draw attention to it before it can be
rotated.
