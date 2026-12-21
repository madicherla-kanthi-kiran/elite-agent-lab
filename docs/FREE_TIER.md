# Running at zero cost

Agent loops burn quota when every step calls a hosted model.
`elite_agent_lab.free_tier` adds the zero-cost path first:

- **`StepCache`** — memoises step results by (tool, normalised
  input) with a TTL and size cap, so repeated steps are free.
- **`FallbackChain`** — tries providers in order (free tier, next
  free tier, local function). A `RateLimited` signal or any failure
  falls through to the next link; every attempt is recorded in
  `chain.attempts` so the trace shows which link answered.
- **`offline_plan`** — a deterministic keyword planner (no model)
  that turns a goal into ordered steps, always ending with
  verification and requiring approval before anything is sent.

```python
from elite_agent_lab import FallbackChain, StepCache, offline_plan

chain = FallbackChain(
    [("free-a", handler_a), ("local", local_handler)],
    cache=StepCache(),
)
source, result = chain.run("summarise the notes")
steps = offline_plan("search for internships and summarise")
```

Standard library only; no network calls are made by this module.
Free-tier terms change — check each provider's current limits.
