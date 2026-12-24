# Security

## Reporting a problem

If you find a security issue in this project — for example a guardrail
bypass, a redaction miss, or a way to escape the tool allow-list — please
open a GitHub issue describing the behaviour and the smallest input that
triggers it. Do not include real credentials, tokens, or personal data in
the report; a synthetic example that shows the same behaviour is enough.

## Scope and limits

- This is a standard-library-only teaching/lab codebase. It makes no
  network or model/API calls, stores nothing on disk, and has no
  dependencies to patch.
- The guardrails in `elite_agent_lab/memory_guardrails.py` are heuristic
  defence-in-depth: pattern-based PII/secret redaction, injection-phrase
  blocking, URL host allow-listing, per-role tool permissions, and rate
  limiting. They reduce accidental leakage; they are not a security
  guarantee and do not replace authentication, sandboxing, or
  provider-side controls in a real deployment.
- Synthetic credential-shaped strings used by the redaction tests are
  assembled at runtime from fragments, so no credential-shaped literal is
  committed to this repository. They are dummies, not real secrets.
- Only the current `main` branch is maintained. Fixes land there with a
  regression test.
