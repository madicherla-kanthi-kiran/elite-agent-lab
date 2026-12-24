# Elite Agent Lab

Three original, standard-library-only Python systems built around the
patterns used by strong AI-agent frameworks — planner/executor/critic
orchestration, retrieval evaluation, episodic memory, and guardrails.
No code was copied from any framework, and there are **no dependencies
and no model/API calls**: planners and tools are plain callables, so
every run is deterministic and unit-testable. Python 3.10+.

## Problem

Agent demos usually hide the parts that matter in production — budgets,
loop detection, retrieval quality, memory decay, and guardrails — behind
a model call you cannot test. This lab isolates those mechanisms as
small deterministic systems you can read in an afternoon, run offline,
and verify with unit tests, so the engineering contract is visible
before any LLM is plugged in.

## The three systems

### 1. Multi-agent orchestrator — `elite_agent_lab/orchestrator.py`
- **Planner → Executor → Critic** loop: a planner turns a goal into
  typed `Step`s, the executor runs them through an allow-listed
  `ToolRegistry` (argument-type validation, unknown/extra args rejected),
  and a `Critic` checks each output (non-empty, required terms present)
  with bounded retries.
- **Safety rails**: hard tool-call budget (`BudgetExceeded`), identical-call
  loop detection via SHA-256 fingerprints (`LoopDetected`), tool
  allow-list (`ToolNotAllowed`).
- **Trace**: every plan/tool/critic event is timestamped for debugging.
- Ships with a deterministic keyword planner and demo tools
  (`add`, `upper`, `word_count`, `echo`); swap in your own planner/tools
  (including LLM-backed ones) behind the same interfaces.

### 2. RAG retrieval + evaluation — `elite_agent_lab/rag_eval.py`
- Overlapping word-window **chunking**, TF-IDF inverted index, cosine
  search with deterministic tie-breaking.
- **Evaluation harness**: recall@k, precision@k, MRR and nDCG@k against
  labelled relevant documents (rankings de-duplicated by document so
  multiple chunks can't inflate scores).
- **Faithfulness proxy**: fraction of answer content tokens supported by
  retrieved context — a cheap groundedness signal, not a proof.
- **Deep evals**: per-case failure breakdown (`evaluate_detailed` names
  missed docs and first-relevant rank), graded relevance with MAP /
  hit-rate / graded nDCG (`evaluate_graded`), rank-weighted context
  precision, named unsupported tokens (`faithfulness_detailed`), and a
  CI regression gate vs a stored baseline (`regression_gate`).
  See [docs/EVALS_GUARDRAILS.md](docs/EVALS_GUARDRAILS.md).

### 3. Episodic memory + guardrails — `elite_agent_lab/memory_guardrails.py`
- **Memory** ranked by relevance × importance × recency decay
  (configurable half-life), strengthened on recall, near-duplicates
  consolidated instead of duplicated, weakest item evicted at capacity,
  explicit `forget_before` for retention policies. Time is injected, so
  decay behaviour is fully testable.
- **Guardrails**: PII redaction (email / phone-like / Luhn-valid cards),
  secret redaction (API keys, GitHub/AWS tokens, Bearer tokens,
  `password=` assignments, URL credentials, private-key headers) on both
  input and output, prompt-injection blocks that survive zero-width /
  Unicode hiding, optional URL host allow-list, blocked terms,
  input-size cap, per-role tool permissions, sliding-window rate
  limiting, audit stats, and a labelled policy-evaluation harness
  (`evaluate_guardrails`: per-action precision/recall).
  Decisions are `allow` / `redact` / `block` with human-readable reasons.

## Quick start

```bash
cd elite-agent-lab
python3 examples/demo.py            # all three systems end to end
python3 examples/evals_guardrails_demo.py  # deep evals + guardrails
python3 -m unittest discover -s tests -v
python3 benchmarks/run_benchmarks.py
```

```python
from elite_agent_lab import Orchestrator, default_registry

result = Orchestrator(default_registry()).run("calculate total 10 20 12 and count words")
print(result.outputs)   # {'calculate': 42, 'count': 8}
print(result.ok, result.tool_calls)
```

## Verified results (this machine, Python 3.12)

- **48 unit tests, all passing** (`python3 -m unittest discover -s tests`):
  orchestration, budgets, loop detection, critic retries, chunking,
  ranking, all four eval metrics, per-case/graded evals, context
  precision, regression gate, faithfulness, memory decay/eviction/
  consolidation, PII + secret redaction, Luhn cards, injection blocking
  (incl. zero-width hiding), URL allow-list, audit stats, policy
  evaluation, role permissions, rate limiting.
- Benchmarks (`benchmarks/run_benchmarks.py`, synthetic data — rerun for
  your machine; absolute numbers vary):

  | Benchmark | Result |
  |---|---|
  | Index 500 documents | 500 chunks in ~0.012 s |
  | RAG search (k=5, 500 chunks) | ~2,200 searches/s |
  | Orchestrator run (2 steps) | ~32,000 runs/s |
  | Memory recall (500 items) | ~2,960 recalls/s |
  | Guardrail text check | ~110,000 checks/s |
  | Synthetic RAG eval (20 cases, k=5) | recall@5 1.0, MRR 1.0, nDCG@5 1.0 |

## Honest limits

- The planner is a deterministic keyword router, not an LLM; the value is
  the orchestration contract (budgets, critic, traces, allow-lists) that
  an LLM planner can plug into.
- TF-IDF is lexical, not semantic embeddings; faithfulness is a token-
  support proxy, not entailment checking.
- Guardrails are heuristic defence-in-depth, not a security guarantee —
  pair them with real auth, sandboxing, and provider-side controls.

## Layout

```
elite_agent_lab/
  orchestrator.py        planner/executor/critic, tool registry, budgets
  rag_eval.py            chunking, TF-IDF index, metrics, faithfulness
  memory_guardrails.py   episodic memory, PII/injection/tool policy
tests/                   48 unittest cases across the three systems
benchmarks/              deterministic synthetic benchmarks (JSON output)
examples/demo.py         end-to-end demo of all three systems
```

## Zero-cost mode

Step-result cache, ordered provider fallback with an attempt trace,
and a deterministic offline planner — see
[docs/FREE_TIER.md](docs/FREE_TIER.md).

## License

MIT — see [LICENSE](LICENSE). Contributions are welcome; see
[CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

