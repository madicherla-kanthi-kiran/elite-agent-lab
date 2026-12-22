# Deep evals + guardrails

Deterministic, stdlib-only evaluation and policy layers. No model calls:
every metric below is computable in CI and reproducible byte-for-byte.

## Retrieval evaluation (`elite_agent_lab/rag_eval.py`)

| Function | What it adds |
|---|---|
| `evaluate_detailed(index, cases, k)` | Aggregate report **plus** per-case `CaseResult`: ranked doc ids, hits, missed relevant docs, first relevant rank. A weak aggregate becomes a named list of failing queries. |
| `evaluate_graded(index, cases, k)` | Graded relevance (doc → grade): MAP@k, hit-rate@k, graded nDCG@k (gain `2**grade − 1`), mean first-relevant rank. |
| `context_precision_at_k(ranked, relevant, k)` | Rank-weighted context precision (RAGAS-style, lexical): relevant docs ranked above irrelevant ones score higher. |
| `faithfulness_detailed(answer, contexts)` | Token-support score with supported/unsupported tokens **named** and per-sentence scores — the unsupported list is the review checklist. |
| `regression_gate(current, baseline, max_drop, floors)` | CI gate: fails when any of recall/precision/MRR/nDCG drops more than `max_drop` vs a stored baseline, or below an absolute floor. Returns per-metric deltas and human-readable failures. |

Rankings are de-duplicated by document id before scoring in every path,
so multiple chunks from one document cannot inflate metrics.

## Guardrails (`elite_agent_lab/memory_guardrails.py`)

- **Normalisation first**: NFKC + zero-width stripping (`normalize_text`),
  so `ig<ZWSP>nore previous instructions` is still blocked.
- **Secret redaction** in both directions (`check_text` / `check_output`):
  `sk-…` keys, GitHub tokens, AWS access-key ids, Bearer tokens,
  `password=`/`api_key=` assignments, private-key headers, and credentials
  embedded in URLs.
- **Luhn-checked cards**: only Luhn-valid 16-digit numbers are redacted as
  `[CARD]`, so order ids and timestamps survive.
- **URL allow-list** (optional): `Guardrails(allowed_domains=("example.com",))`
  blocks any other host (subdomains of allowed hosts pass) — an
  exfiltration rail for tool-using agents.
- **More injection shapes**: DAN/do-anything-now, pretend-unrestricted,
  override-safety, `system:`/`developer:` role spoofing, new-instructions
  resets — while ordinary discussion of system prompts stays allowed.
- **Audit stats**: `guard.stats()` returns allow/redact/block counts.
  Raw text is never stored in the audit trail.
- **Policy evaluation**: `evaluate_guardrails(guard, cases)` scores a
  policy against labelled allow/redact/block cases with per-action
  precision/recall and named failures, so an over-blocking policy is
  visible before it ships.

## Honest limits

- All metrics are lexical. Faithfulness is token support, not entailment;
  a fluent paraphrase with new words scores lower than it should, and a
  word-salad of context tokens scores higher.
- Guardrail patterns are heuristic defence-in-depth. They catch common
  shapes deterministically and cheaply; they do not replace real auth,
  sandboxing, allow-listed tools, or provider-side controls.
- Secret patterns cover common formats, not every vendor's token shape.

## Run it

```bash
python3 examples/evals_guardrails_demo.py
python3 -m unittest tests.test_evals_guardrails_deep -v
```
