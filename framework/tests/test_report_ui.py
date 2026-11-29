# SPDX-License-Identifier: MIT
"""Report page pieces: stage view, step grouping and source tags."""
import json
import unittest

from dbtp.gpu.model import load_model
from dbtp.report import activity_table, aggregate, fully_timed, stage_view, step_kinds, timeline_payload


def launch(step, index, layer, role, flops, replay_ns=None, name="kernel_a", grid=(1, 1, 1)):
    args = dict(round=step, step_label=f"CB {step}", launch_index=index, layer=layer, role=role,
                grid=list(grid), phase="unknown")
    if replay_ns:
        args.update(replay_ns=replay_ns, replay_method="back-to-back")
    return dict(id=step * 100 + index, kind="gpu_kernel", name=name, track="gpu:q0", time_source="none",
                start_ns=None, dur_ns=None, args=args, counters=dict(flops=flops, bytes_read=8, bytes_written=8),
                counter_source=dict(flops="modeled", bytes_read="modeled", bytes_written="modeled"))


def step(number, timed=True, grid=(1, 1, 1)):
    return [launch(number, 0, "Prologue", "Embed", 10, 100 if timed else None, grid=grid),
            launch(number, 1, "L0 GDN", "In-proj", 90, 900, name="kernel_b", grid=grid)]


class StageView(unittest.TestCase):
    def test_identical_steps_are_grouped_and_named_layers_come_first(self):
        slices = step(0) + step(1) + [launch(2, 0, "Block 1 (2 launches)", "x", 10_000, 5)]
        kinds = step_kinds(slices)
        self.assertEqual([labels for _, labels, _ in kinds], [["CB 0", "CB 1"], ["CB 2"]])

    def test_partly_timed_step_draws_no_time_shares(self):
        html = stage_view(step(0, timed=False, grid=(1, 29, 1)), load_model(None), "frida")
        self.assertIn("1 of 2 launches in this step have no replay timing", html)
        self.assertNotIn('aria-label="Time by stage type"', html)

    def test_fully_timed_keeps_only_complete_steps(self):
        rows = fully_timed(step(0) + step(1, timed=False))
        self.assertEqual({row["args"]["round"] for row in rows}, {0})


class SourceTags(unittest.TestCase):
    def test_uniform_column_is_tagged_once_in_the_header(self):
        html = activity_table(aggregate(step(0)), {}, "frida")
        header = html.split("</thead>")[0]
        body = html.split("</thead>")[1]
        self.assertIn("Total FLOPs<small class=tag>modeled</small>", header)
        self.assertNotIn("· modeled", body)



class TimelineLinks(unittest.TestCase):
    def test_timeline_payload_names_the_flame_report(self):
        trace = {"run": {"workload": "fixture", "tool": "frida"}, "peaks": {},
                 "tracks": [{"id": "gpu:q0", "kind": "gpu_queue"}], "slices": step(0), "flows": []}
        payload = json.loads(timeline_payload(trace, "Frida", "run", flame_report="flame.html"))
        self.assertEqual(payload["flameReport"], "flame.html")

if __name__ == "__main__":
    unittest.main()
