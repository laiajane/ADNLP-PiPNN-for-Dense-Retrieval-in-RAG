"""Regression checks run locally without models, torch, or dataset downloads."""

import math
import unittest

from retrieval_metrics import row_ids_to_document_ids, score_query, score_run, select_search_setting


class RetrievalMetricsTests(unittest.TestCase):
    def test_perfect_and_missed_retrieval(self):
        self.assertEqual(score_query(["a"], {"a": 1}), {"relevance_recall": 1, "ndcg": 1})
        self.assertEqual(score_query(["x"], {"a": 1}), {"relevance_recall": 0, "ndcg": 0})

    def test_rank_discount_and_macro_average(self):
        summary, rows = score_run(
            {"q1": ["a", "x"], "q2": ["x", "c"]},
            {"q1": {"a": 1, "b": 1}, "q2": {"c": 1}},
            k=2,
        )
        self.assertEqual(rows["q1"]["relevance_recall"], .5)
        self.assertEqual(summary["relevance_recall"], .75)
        expected = (1 / (1 + 1 / math.log2(3)) + 1 / math.log2(3)) / 2
        self.assertAlmostEqual(summary["ndcg"], expected)

    def test_recall_denominator_is_all_relevant_documents(self):
        self.assertEqual(score_query(["a"], {"a": 1, "b": 1}, k=1)["relevance_recall"], .5)

    def test_duplicate_results_are_rejected(self):
        with self.assertRaises(ValueError):
            score_query(["a", "a"], {"a": 1}, k=2)

    def test_missing_queries_are_rejected(self):
        with self.assertRaises(ValueError):
            score_run({"q1": ["a"]}, {"q1": {"a": 1}, "q2": {"b": 1}})

    def test_invalid_row_ids_are_rejected(self):
        for rows in ([-1], [2], [0, 0]):
            with self.assertRaises(ValueError):
                row_ids_to_document_ids(rows, ["a", "b"])

    def test_empty_results_score_zero(self):
        self.assertEqual(score_query([], {"a": 1})["ndcg"], 0)

    def test_empty_and_unjudged_evaluations_are_rejected(self):
        with self.assertRaises(ValueError):
            score_run({}, {})
        with self.assertRaises(ValueError):
            score_query(["a"], {"a": 0})

    def test_selection_rejects_fast_but_inaccurate_setting(self):
        rows = [
            dict(effort=16, ann_recall=.94, mean_latency_ms=1),
            dict(effort=32, ann_recall=.95, mean_latency_ms=3),
            dict(effort=64, ann_recall=.99, mean_latency_ms=5),
        ]
        self.assertEqual(select_search_setting(rows, .95)["effort"], 32)

    def test_selection_uses_latency_and_stable_tie_break(self):
        rows = [
            dict(effort=64, ann_recall=.99, mean_latency_ms=2),
            dict(effort=32, ann_recall=.98, mean_latency_ms=2),
            dict(effort=16, ann_recall=.96, mean_latency_ms=3),
        ]
        self.assertEqual(select_search_setting(rows, .95)["effort"], 32)

    def test_unreachable_target_is_reported_without_selection(self):
        rows = [dict(effort=16, ann_recall=.8, mean_latency_ms=1)]
        self.assertIsNone(select_search_setting(rows, .95))


if __name__ == "__main__":
    unittest.main()
