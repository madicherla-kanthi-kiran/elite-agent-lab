"""The README quick-start examples must run cleanly from the repo root.

A broken first command is the fastest way to lose a reviewer, so both
documented examples are executed exactly as a new visitor would run them.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_example(name: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, f"examples/{name}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


class ExampleSmokeTests(unittest.TestCase):
    def test_demo_runs_end_to_end(self):
        result = run_example("demo.py")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("'calculate': 42", result.stdout)
        self.assertIn("ok: True", result.stdout)

    def test_evals_guardrails_demo_runs(self):
        result = run_example("evals_guardrails_demo.py")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("guardrail policy:", result.stdout)
        self.assertIn("'accuracy': 1.0", result.stdout)


if __name__ == "__main__":
    unittest.main()
