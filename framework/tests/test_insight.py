# SPDX-License-Identifier: MIT
import unittest

from dbtp import insight


class InsightEvidence(unittest.TestCase):
    def test_join_requires_runtime_dimensions_and_shader_identity(self):
        dimensions = dict(past_tokens=0, rows=1, chunk_count=1)
        capture = dict(function="attn", shader_sha256="a"*64, dispatch_kind="threads",
                       grid=[512,1,2], group=[512,1,1], rows=1, function_constants={},
                       runtime_dimensions=dimensions, inline_bytes={4:"00000000"}, device_control_bytes={})
        replay = {**capture, "runtime_dimensions": {**dimensions, "past_tokens": 52},
                  "inline_bytes": {4:"34000000"}}
        result = insight.compare_signatures(capture, replay)
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["different"], ["runtime_dimensions", "inline_bytes"])
        self.assertEqual(insight.compare_signatures(capture, capture)["status"], "matched")
        absent = {**capture, "shader_sha256": None, "function_constants": None,
                  "device_control_bytes": {3: None}}
        result = insight.compare_signatures(absent, capture)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["missing"], ["shader_sha256", "function_constants", "device_control_bytes"])

    def test_budget_keeps_flagged_time_and_closes_at_baseline(self):
        compute = insight.kernel_budget(10, 600, 200, 100, 100, 100)
        bandwidth = insight.kernel_budget(10, 200, 300, 200, 100, 100)
        unexplained = insight.kernel_budget(10, 300, 100, 100, 100, 100)
        flagged = insight.kernel_budget(10, 200, 700, 500, 100, 100)
        self.assertEqual((compute["compute_floor_ns"], compute["copy_floor_ns"]), (6,3))
        self.assertEqual([r["limiter"] for r in (compute, bandwidth, unexplained, flagged)],
                         ["compute", "bandwidth", "unexplained", "unknown"])
        self.assertEqual(flagged["residual_ns"], -2)
        self.assertEqual(flagged["status"], "negative_residual")
        self.assertEqual(flagged["above_reference"], ["copy"])
        rows = [compute, flagged]
        self.assertEqual(insight.projection(rows), 20)
        self.assertEqual(insight.projection(rows, 2, 2), 17)
        summary = insight.step_budget(rows)
        self.assertEqual(summary["unknown_share_of_known_elapsed"], 0.5)
        self.assertFalse(summary["recommendations_available"])
        self.assertEqual(sum(summary["elapsed_by_hypothesis_ns"].values()), 20)

    def test_missing_durations_and_references(self):
        missing = insight.kernel_budget(None, 1, 1, 1, 2, 2)
        self.assertIsNone(insight.projection([missing]))
        missing_reference = insight.kernel_budget(7, 1, 1, 1, None, 2)
        self.assertIsNone(missing_reference["compute_floor_ns"])
        self.assertIsNone(missing_reference["residual_ns"])
        self.assertEqual(insight.step_budget([missing_reference])["baseline_ns"], 7)
        self.assertEqual(insight.timing_intervals([{"seq": 7}])[1],
                         {"duty": None, "excluded": [7]})

    def test_levels_are_not_runnable_concurrency(self):
        result = insight.graph_metrics([10,1,1,1], [(1,2), (1,3)])
        self.assertEqual(result["level_width"], {0:2, 1:2})
        # Under an unlimited-resource earliest-start schedule, at t=1 the
        # long root and both children run, even though level width is two.
        self.assertIsNone(result["ready_concurrency"])
        self.assertEqual(result["critical_path"], [0])
        self.assertEqual(result["span_lower_bound_ns"], 10)
        self.assertEqual(result["optimistic_work_span"], 1.3)
        self.assertIsNone(insight.graph_metrics([10,None], [(0,1)])["span_lower_bound_ns"])

    def test_busy_interval_union(self):
        result = insight.interval_union([(-1,2), (1,5), (7,8), (7,12), (15,17)], 0, 10)
        self.assertEqual((result["window_ns"], result["busy_union_ns"], result["duty"]), (10,8,0.8))
        self.assertEqual(result["overlaps"], 2)
        self.assertEqual(result["intervals"], 4)
