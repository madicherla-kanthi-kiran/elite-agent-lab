import unittest

from elite_agent_lab.free_tier import (
    AllProvidersFailed, FallbackChain, RateLimited, StepCache, offline_plan,
)


class StepCacheTests(unittest.TestCase):
    def test_hit_normalisation_ttl_eviction(self):
        now = [0.0]
        cache = StepCache(maxsize=2, ttl_seconds=10, clock=lambda: now[0])
        cache.put("search", "Hello World", "result")
        self.assertEqual(cache.get("search", " hello  WORLD "), "result")
        self.assertIsNone(cache.get("other-tool", "hello world"))
        now[0] = 11.0
        self.assertIsNone(cache.get("search", "hello world"))  # expired
        cache.put("t", "a", 1); cache.put("t", "b", 2); cache.put("t", "c", 3)
        self.assertIsNone(cache.get("t", "a"))  # evicted
        self.assertEqual(cache.stats()["size"], 2)
        with self.assertRaises(ValueError):
            StepCache(maxsize=0)


class FallbackChainTests(unittest.TestCase):
    def test_falls_through_rate_limit_and_errors(self):
        def limited(prompt):
            raise RateLimited("quota")

        def broken(prompt):
            raise RuntimeError("boom")

        chain = FallbackChain([
            ("free-a", limited), ("free-b", broken),
            ("local", lambda p: "local answer")])
        self.assertEqual(chain.run("hi"), ("local", "local answer"))
        self.assertEqual([a.ok for a in chain.attempts], [False, False, True])
        self.assertEqual(chain.attempts[0].error, "rate limited")

    def test_cache_short_circuits_providers(self):
        calls = []
        chain = FallbackChain(
            [("free-a", lambda p: calls.append(p) or "answer")],
            cache=StepCache())
        self.assertEqual(chain.run("question"), ("free-a", "answer"))
        self.assertEqual(chain.run("QUESTION"), ("cache", "answer"))
        self.assertEqual(len(calls), 1)

    def test_all_fail_and_empty_prompt(self):
        chain = FallbackChain([("free-a", lambda p: (_ for _ in ()).throw(
            RateLimited("quota")))])
        with self.assertRaises(AllProvidersFailed):
            chain.run("hi")
        with self.assertRaises(AllProvidersFailed):
            FallbackChain([]).run("hi")
        with self.assertRaises(ValueError):
            chain.run("  ")


class OfflinePlanTests(unittest.TestCase):
    def test_plan_steps_and_approval_gate(self):
        steps = offline_plan("search for internships and summarise, then send email")
        self.assertTrue(steps[0].startswith("search for:"))
        self.assertIn("summarise the findings", steps)
        self.assertIn("ask for approval before sending", steps)
        self.assertEqual(steps[-1], "verify the result")

    def test_plan_fallback_and_empty(self):
        steps = offline_plan("tidy the notes")
        self.assertEqual(steps, ["work on: tidy the notes", "verify the result"])
        with self.assertRaises(ValueError):
            offline_plan(" ")


if __name__ == "__main__":
    unittest.main()
