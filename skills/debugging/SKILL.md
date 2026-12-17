---
name: debugging
description: Diagnose failures from evidence and make a minimal, verified correction.
---

# Debugging

- Reproduce the reported behavior and capture the exact error, inputs, and environment.
- Trace the failure to its source; do not hide errors with broad catches, silent defaults, or success-shaped responses.
- Check related call sites and existing tests before changing implementation.
- Make the smallest root-cause fix and add a focused regression test when practical.
- Rerun the failing check and report anything that remains uncertain.
