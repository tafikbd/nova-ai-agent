---
name: testing
description: Design and run focused automated checks for application behavior and regressions.
---

# Testing

- Test observable behavior through public interfaces where possible.
- Cover success, validation failure, permission boundaries, and relevant edge cases.
- Use isolated temporary databases and mocked external providers; tests must not require real secrets or mutate a live repository.
- Run the smallest useful test set first, then expand only when findings require it.
- Report the exact command and outcome; never describe skipped tests as passed.
