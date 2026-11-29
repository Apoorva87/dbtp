# SPDX-License-Identifier: MIT
"""Dependency page (U6) and its size (U9): checks, labels, density bins and shared step templates."""
import json
from pathlib import Path
import re
import tempfile
import unittest

from dbtp.graph import (Launch, density_fill, layer_annotations, layer_segments, logical_steps, nice_ticks,
                        repeated_layers, repeating_buffer_period, role_diagrams, run_ridge, section_names,
                        write_capture_report)


def capture(cbs=3, withdrawn=False):
    """Command buffers that each run `produce` (writes A) then `consume` (reads A, writes B)."""
    kernels = [
        {"function": "produce", "pipeline_id": "p", "launches": cbs,
         "arguments": [{"index": 1, "type": "buffer", "access": "write_only", "name": "OUT"}]},
        {"function": "consume", "pipeline_id": "c", "launches": cbs,
         "arguments": [{"index": 0, "type": "buffer", "access": "read_only", "name": "X"},
                       {"index": 1, "type": "buffer", "access": "write_only", "name": "Y"}]},
    ]
    sequence = []
    for cb in range(cbs):
        sequence.append({"cb": cb, "pipeline_id": "p", "grid": [64, 1, 1], "group": [64, 1, 1],
                         "buffers": [{"id": "A", "index": 1, "offset": 0, "buffer_length": 256, "range_length": 256}],
                         **({"constants": [{"index": 1, "hex": "00"}]} if withdrawn else {})})
        sequence.append({"cb": cb, "pipeline_id": "c", "grid": [64, 1, 1], "group": [64, 1, 1],
                         "buffers": [{"id": "A", "index": 0, "offset": 0, "buffer_length": 256, "range_length": 256},
                                     {"id": f"B{cb}", "index": 1, "offset": 0, "buffer_length": 256,
                                      "range_length": 256}]})
    buffers = [{"seq": cb, "launches": 2, "gpu_start_s": cb, "gpu_end_s": cb + 1e-4} for cb in range(cbs)]
    return {"kernels": kernels, "sequence": sequence, "command_buffers": buffers}


def render(data):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "capture.json"
        path.write_text(json.dumps(data))
        output = Path(directory) / "dependencies.html"
        write_capture_report(path, None, output, capture_data=data, calibration={}, title="Fixture run")
        return output.read_text()


def payload(page):
    return json.loads(re.search(r'<script type="application/json" id="graph-data">(.*?)</script>', page, re.S)[1])


class DependencyPage(unittest.TestCase):
    def test_identical_steps_share_one_template_and_one_check(self):
        page = render(capture(5))
        self.assertIn("<title>Fixture run · dependencies</title>", page)
        # Four later steps repeat the first exactly: one unique comparison, not ten pairs.
        self.assertIn("1/1 unique structural checks", page)
        self.assertIn("CB 1–4 (4 command buffers) against CB 0: same dependencies", page)
        self.assertEqual(page.count('<template id="part-'), 1)
        steps = payload(page)["steps"]
        self.assertEqual({tuple(step["parts"]) for step in steps}, {(0,)})
        # Buffer names differ per step, so they travel as slot values, not in the shared template.
        data = payload(page)
        self.assertEqual(len({step["slots"] for step in steps}), 5)
        self.assertIn("B4", data["buffers"])
        self.assertNotIn(">B4 ", page.split('<script type="application/json"')[0])

    def test_same_start_edges_are_not_called_exact(self):
        page = render(capture(2))
        line = payload(page)["steps"][0]["lines"][1]
        self.assertIn("1 same start offset · 0 exact range", line)
        self.assertIn("3 recorded · 0 modeled · 0 unknown", payload(page)["steps"][0]["lines"][2])

    def test_withdrawn_dependencies_show_no_checks_and_a_ranked_list(self):
        page = render(capture(2, withdrawn=True))
        self.assertIn("No dependency checks (withdrawn: capture binding bug, recapture pending)", page)
        self.assertNotIn("0/0", page)
        step = payload(page)["steps"][0]
        self.assertIn("withdrawn", step["critical"])
        self.assertIn('<ul class="bars">', page)
        self.assertIn("No dependency graph for this step", page)

    def test_critical_option_states_why_it_is_unavailable(self):
        step = payload(render(capture(2)))["steps"][0]
        self.assertEqual(step["critical"], "replay timing unavailable for 2 of 2 launches")


class Labels(unittest.TestCase):
    def test_default_roles_name_their_section(self):
        launches = [Launch(name, ()) for name in ["norm", "a", "b", "a", "b", "a", "b", "norm"]]
        roles = layer_annotations(launches, layer_segments(launches))
        self.assertEqual(roles[0], ("Prologue", "norm #1 in prologue"))
        self.assertEqual(roles[7], ("Epilogue", "norm #1 in epilogue"))
        self.assertEqual(roles[1][1], roles[3][1])
        self.assertEqual(len({role for _, role in roles.values()}), 4)

    def test_two_repeated_groups_keep_their_own_names(self):
        names = ["head", *["a", "b"] * 3, "mid", *["c", "d", "e"] * 2, "tail"]
        launches = [Launch(name, ()) for name in names]
        blocks = repeated_layers(launches)
        self.assertEqual(len(blocks), 2)
        sections = section_names(blocks, len(launches))
        self.assertEqual(sections[0], "prologue")
        self.assertEqual(sections[1], "group 1 block 1")
        self.assertEqual(sections[7], "between groups")
        self.assertEqual(sections[8], "group 2 block 1")
        self.assertEqual(sections[-1], "epilogue")
        kinds = {kind for _, _, kind in layer_segments(launches)}
        self.assertIn("Group 2 block 2 (3 launches)", kinds)
        roles = layer_annotations(launches, layer_segments(launches))
        self.assertNotEqual(roles[1][1], roles[8][1])

    def test_role_view_reports_why_it_is_absent(self):
        views, reason = role_diagrams([Launch("k", ())], [], {}, "25")
        self.assertEqual(views, [])
        self.assertTrue(reason)

    def test_identical_command_buffers_are_a_period_of_one(self):
        self.assertEqual(repeating_buffer_period([7, 7, 7]), (0, 1, 3))
        self.assertEqual(repeating_buffer_period([150, 306, 251] + [119, 253, 141, 3] * 17), (3, 4, 71))
        groups = [(cb, 5, [Launch("same", (), round=cb)]) for cb in range(3)]
        _, note, labels = logical_steps(groups, None)
        self.assertIn("All 3 command buffers run the same launch sequence", note)
        self.assertEqual(labels, {0: "CB 0", 1: "CB 1", 2: "CB 2"})


class Scales(unittest.TestCase):
    def test_density_bins_follow_the_runs_ridge(self):
        ridge, source = run_ridge({"peak_gflops": 10000, "peak_gbs": 1000})
        self.assertEqual(ridge, 10)
        self.assertIn("measured peaks", source)
        # 6 FLOP/B is 0.6× a 10 FLOP/B ridge (D4) but only 0.2× the 29.6 reference ridge (D3).
        launch = Launch("k", (), model=((600, 50, 50),))
        self.assertEqual(density_fill([launch], ridge), "d4")
        self.assertEqual(density_fill([launch], run_ridge({})[0]), "d3")

    def test_depth_ticks_reach_the_maximum(self):
        self.assertEqual(nice_ticks(4), [0, 1, 2, 3, 4])
        self.assertGreaterEqual(nice_ticks(40)[-1], 40)
        self.assertLessEqual(len(nice_ticks(40)), 6)


if __name__ == "__main__":
    unittest.main()
