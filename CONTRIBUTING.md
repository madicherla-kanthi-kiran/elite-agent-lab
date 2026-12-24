# Contributing

Thanks for looking at Elite Agent Lab. It is a small, original,
standard-library-only Python project (3.10+), so contributing is simple.

## Ground rules

- **No dependencies.** Everything must run on the Python standard library
  alone — no model/API calls, no network access in code or tests.
- **Deterministic.** Inject time and randomness instead of reading the
  clock or seeding globally, so tests never flake.
- **Original code.** Patterns from public frameworks are welcome as ideas;
  copied code is not.
- **Truthful numbers.** If you change behaviour, update the README test
  count and any benchmark figures only with numbers you actually measured,
  and say how you measured them.

## Before you open a pull request

```bash
python3 -m unittest discover -s tests -v
python3 examples/demo.py
python3 examples/evals_guardrails_demo.py
python3 benchmarks/run_benchmarks.py
```

All four should pass. New behaviour needs a test that fails without your
change; bug fixes need a regression test naming the bug. Keep the
quick-start examples runnable from the repository root — a test enforces
that.

## Style

Plain, readable Python with type hints where they help. Match the existing
modules: small classes, explicit errors (`BudgetExceeded`, `LoopDetected`,
`ToolNotAllowed`), and docstrings that state limits honestly.
