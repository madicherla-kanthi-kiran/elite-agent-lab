import unittest

from elite_agent_lab import (
    BudgetExceeded,
    LoopDetected,
    Orchestrator,
    Step,
    ToolNotAllowed,
    ToolRegistry,
    default_registry,
)


class OrchestratorTests(unittest.TestCase):
    def test_multi_step_goal_runs_planner_executor_critic(self):
        result = Orchestrator(default_registry()).run("calculate total 4 5 6 and count words")
        self.assertTrue(result.ok)
        self.assertEqual(result.outputs["calculate"], 15)
        self.assertEqual(result.outputs["count"], 8)
        self.assertEqual(result.tool_calls, 2)
        self.assertTrue(any(e.kind == "plan" for e in result.trace))

    def test_unknown_and_disallowed_tools_rejected(self):
        registry = ToolRegistry(allowed={"echo"})
        with self.assertRaises(ToolNotAllowed):
            registry.register("shell", lambda: "nope")
        registry.register("echo", lambda text: text, {"text": "str"})
        with self.assertRaises(ToolNotAllowed):
            registry.call("shell", {})

    def test_argument_validation(self):
        registry = default_registry()
        with self.assertRaises(TypeError):
            registry.call("upper", {"text": 3})
        with self.assertRaises(ValueError):
            registry.call("upper", {})
        with self.assertRaises(ValueError):
            registry.call("upper", {"text": "x", "extra": 1})

    def test_budget_enforced(self):
        planner = lambda goal: [Step(f"s{i}", "echo", {"text": str(i)}) for i in range(5)]
        with self.assertRaises(BudgetExceeded):
            Orchestrator(default_registry(), planner=planner, max_tool_calls=2).run("go")

    def test_loop_detection(self):
        planner = lambda goal: [Step(f"s{i}", "echo", {"text": "same"}) for i in range(5)]
        with self.assertRaises(LoopDetected):
            Orchestrator(default_registry(), planner=planner, max_identical_calls=2).run("go")

    def test_critic_failure_retries_then_marks_not_ok(self):
        registry = ToolRegistry()
        registry.register("bad", lambda text: "unrelated", {"text": "str"})
        planner = lambda goal: [Step("s", "bad", {"text": "x"}, required_terms=("needle",))]
        result = Orchestrator(registry, planner=planner, max_retries_per_step=1, max_identical_calls=5).run("go")
        self.assertFalse(result.ok)
        self.assertEqual(result.retries, 1)
        self.assertEqual(result.tool_calls, 2)

    def test_empty_goal_rejected(self):
        with self.assertRaises(ValueError):
            Orchestrator(default_registry()).run("   ")


if __name__ == "__main__":
    unittest.main()
