# Changelog

## Unreleased

- Deep evals: per-case failure breakdown, graded relevance (MAP, hit-rate,
  graded nDCG), context precision, named unsupported faithfulness tokens,
  CI regression gate.
- Guardrails deepened: secret redaction (input + output), Luhn-checked
  cards, Unicode/zero-width normalisation, URL host allow-list, audit
  stats, labelled policy evaluation with per-action precision/recall.
- Tests 31 -> 46; docs/EVALS_GUARDRAILS.md and evals/guardrails demo added.

- Initial release: planner/executor/critic orchestrator, RAG retrieval evaluation, episodic memory and guardrails. 22 unit tests.
