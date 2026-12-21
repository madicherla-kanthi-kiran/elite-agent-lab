import unittest

from elite_agent_lab import Document, EvalCase, TfidfIndex, chunk_text, evaluate, faithfulness


def sample_index() -> TfidfIndex:
    index = TfidfIndex()
    index.add_documents(
        [
            Document("quantum", "Quantum computing uses qubits superposition and entanglement for computation."),
            Document("rag", "Retrieval augmented generation grounds answers in retrieved documents and citations."),
            Document("cooking", "A good biryani needs layered rice saffron fried onions and slow dum cooking."),
            Document("agents", "Multi agent systems coordinate planner executor and critic roles with tools."),
        ]
    )
    return index


class RagEvalTests(unittest.TestCase):
    def test_chunking_overlap_and_validation(self):
        chunks = chunk_text(Document("d", " ".join(f"w{i}" for i in range(25))), size=10, overlap=3)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].text.split()[-3:], chunks[1].text.split()[:3])
        with self.assertRaises(ValueError):
            chunk_text(Document("d", "x"), size=5, overlap=5)
        self.assertEqual(chunk_text(Document("d", "  ")), [])

    def test_search_ranks_relevant_document_first(self):
        results = sample_index().search("qubits entanglement quantum", k=2)
        self.assertEqual(results[0][0].doc_id, "quantum")
        self.assertGreater(results[0][1], 0)

    def test_search_no_match_and_bad_k(self):
        self.assertEqual(sample_index().search("zzqq nonexistentterm"), [])
        with self.assertRaises(ValueError):
            sample_index().search("quantum", k=0)

    def test_evaluation_metrics_are_perfect_on_clear_cases(self):
        report = evaluate(
            sample_index(),
            [
                EvalCase("quantum qubits superposition", frozenset({"quantum"})),
                EvalCase("retrieval documents citations", frozenset({"rag"})),
                EvalCase("planner executor critic tools", frozenset({"agents"})),
            ],
            k=3,
        )
        self.assertEqual(report.recall_at_k, 1.0)
        self.assertEqual(report.mrr, 1.0)
        self.assertEqual(report.ndcg_at_k, 1.0)
        self.assertAlmostEqual(report.precision_at_k, 1 / 3)

    def test_evaluation_rejects_empty_cases(self):
        with self.assertRaises(ValueError):
            evaluate(sample_index(), [])
        with self.assertRaises(ValueError):
            evaluate(sample_index(), [EvalCase("q", frozenset())])

    def test_faithfulness_supported_vs_hallucinated(self):
        context = ["Quantum computing uses qubits and entanglement."]
        self.assertEqual(faithfulness("Quantum computing uses qubits.", context), 1.0)
        score = faithfulness("Quantum computers instantly solve every problem forever.", context)
        self.assertLess(score, 0.5)
        self.assertEqual(faithfulness("", context), 1.0)


if __name__ == "__main__":
    unittest.main()
