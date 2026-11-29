# SPDX-License-Identifier: MIT
"""Flame view: payload from launches and call-site frames, and the shared JS core."""
from pathlib import Path
import shutil
import json
import subprocess
import tempfile
import unittest

from dbtp.flame import call_site_frames, display_frame, flame_payload, frame_limit, layer_kind, write_flame_pages

SITES = {"a": ["lib!dispatch", "lib!proj", "lib!run", "lib!main"],
         "b": ["lib!dispatch", "lib!attn", "lib!run", "lib!main"]}


def kernel(step, index, site, start=None, dur=None, layer="L0 GDN", role="In-proj", cb=100, name="qmm"):
    args = dict(round=step, step_label=f"CB {step}", launch_index=index, command_buffer=cb,
                layer=layer, role=role, phase="decode", grid=[4, 1, 1], group=[2, 1, 1])
    if site:
        args["call_site_id"] = site
    return dict(id=1000 + step * 10 + index, kind="gpu_kernel", name=name + "_full", short_name=name,
                track="gpu:q0", start_ns=start, dur_ns=dur,
                time_source="estimated_placement" if start is not None else "none", args=args,
                counters=dict(flops=10, bytes_read=4, bytes_written=4),
                counter_source=dict(flops="modeled", bytes_read="modeled", bytes_written="modeled"))


def buffer(id, start=1000, dur=300):
    return dict(id=id, kind="command_buffer", name=f"CB {id}", track="gpu:command-buffers",
                start_ns=start, dur_ns=dur, time_source="measured" if start is not None else "none",
                args=dict(launches=2))


def timed_step():
    return [buffer(100), kernel(0, 0, "a", 1000, 100), kernel(0, 1, "b", 1100, 200)]


class FlamePayload(unittest.TestCase):
    def test_stacks_are_root_first_without_the_shared_leaf(self):
        slices = timed_step()
        slices[1]["source"] = dict(file="/tmp/k.metal", line=3)
        p = flame_payload(slices, SITES, {})
        labels = [[p["frames"][i] for i in stack] for stack in p["stacks"]]
        self.assertEqual(p["leaf"], ["dispatch"])
        self.assertEqual(labels[p["launches"]["stack"][0]], ["main", "run", "proj"])
        self.assertEqual(labels[p["launches"]["stack"][1]], ["main", "run", "attn"])
        self.assertEqual(p["stacks"][0], [])
        self.assertTrue(p["hasStacks"])
        self.assertEqual(p["shapes"][p["launches"]["shape"][0]], "grid 4×1×1 · group 2×1×1")
        self.assertEqual(p["launches"]["bytes"][0], 8)
        self.assertEqual(p["sourceUrls"][p["launches"]["kernel"][0]], "vscode://file/tmp/k.metal:3")

    def test_timed_step_spans_its_measured_buffers(self):
        step = flame_payload(timed_step(), SITES, {})["steps"][0]
        self.assertEqual((step["label"], step["phase"], step["timed"], step["start"], step["dur"],
                          step["first"], step["count"]), ("CB 0", "decode", True, 1000, 300, 0, 2))

    def test_untimed_launch_and_unmeasured_buffer(self):
        p = flame_payload([buffer(100, start=None), kernel(0, 0, "a", 1000, 100), kernel(0, 1, "b")], SITES, {})
        step = p["steps"][0]
        self.assertFalse(step["timed"])
        self.assertIsNone(step["start"])
        self.assertIsNone(step["dur"])
        self.assertIsNone(p["launches"]["start"][1])

    def test_launches_sorted_by_step_then_index(self):
        slices = [kernel(1, 1, "b", cb=101), kernel(1, 0, "a", cb=101), buffer(101), *timed_step()]
        p = flame_payload(slices, SITES, {})
        self.assertEqual(p["launches"]["step"], [0, 0, 1, 1])
        self.assertEqual(p["launches"]["index"], [0, 1, 0, 1])
        self.assertEqual([step["label"] for step in p["steps"]], ["CB 0", "CB 1"])

    def test_identical_steps_share_a_kind(self):
        slices = [*timed_step(), buffer(101), kernel(1, 0, "a", cb=101), kernel(1, 1, "b", cb=101)]
        p = flame_payload(slices, SITES, {})
        self.assertEqual(p["kinds"], [{"label": "CB 0", "phase": "decode", "steps": [0, 1]}])
        self.assertEqual(p["steps"][1]["kind"], 0)

    def test_no_call_sites_means_no_stacks(self):
        p = flame_payload(timed_step(), {}, {})
        self.assertFalse(p["hasStacks"])
        self.assertEqual(set(p["launches"]["stack"]), {0})
        self.assertEqual(p["leaf"], [])

    def test_missing_layer_and_role_are_minus_one(self):
        p = flame_payload([buffer(100), kernel(0, 0, "a", layer=None, role=None)], SITES, {})
        self.assertEqual(p["launches"]["layer"], [-1])
        self.assertEqual(p["launches"]["role"], [-1])

    def test_layer_kind_and_display_frame(self):
        self.assertEqual(layer_kind("L12 Attn"), "Attn layers")
        self.assertEqual(layer_kind("Prologue"), "Prologue")
        self.assertIsNone(layer_kind(None))
        self.assertEqual(display_frame("tensorfold-native!families.qwen3_5.forward.run"),
                         "families.qwen3_5.forward.run")
        self.assertEqual(display_frame("main"), "main")

    def test_ridge_from_peaks(self):
        self.assertAlmostEqual(flame_payload(timed_step(), SITES, {"GFLOP/s": 13310, "GB/s": 450.4})["ridge"],
                               29.55, places=2)
        self.assertEqual(flame_payload(timed_step(), SITES, {})["ridge"], 29.6)

    def test_cut_stacks_get_their_one_known_caller_prefix(self):
        sites = {"a": ["lib!dispatch", "lib!proj", "lib!run", "lib!main"],
                 "c": ["lib!dispatch", "lib!inner", "lib!proj", "lib!run"]}
        p = flame_payload([buffer(100), kernel(0, 0, "a"), kernel(0, 1, "c")], sites, {}, frame_limit=4)
        cut = p["launches"]["stack"][1]
        self.assertEqual([p["frames"][i] for i in p["stacks"][cut]], ["main", "run", "proj", "inner"])
        self.assertEqual(p["stackInferred"][cut], 1)
        self.assertEqual(p["stackInferred"][p["launches"]["stack"][0]], 0)

    def test_conflicting_callers_leave_a_cut_stack_as_recorded(self):
        sites = {"a": ["lib!dispatch", "lib!proj", "lib!run", "lib!main"],
                 "c": ["lib!dispatch", "lib!inner", "lib!proj", "lib!run"],
                 "e": ["lib!dispatch", "lib!run", "lib!other"]}
        p = flame_payload([buffer(100), kernel(0, 0, "a"), kernel(0, 1, "c"), kernel(0, 2, "e")], sites, {}, frame_limit=4)
        cut = p["launches"]["stack"][1]
        self.assertEqual([p["frames"][i] for i in p["stacks"][cut]], ["run", "proj", "inner"])
        self.assertEqual(p["stackInferred"][cut], 0)

    def test_stacks_shorter_than_the_capture_limit_are_never_filled_in(self):
        sites = {"t": ["lib!dispatch", "lib!encode", "lib!worker"], "m": ["lib!dispatch", "lib!worker", "lib!main"]}
        for limit in (8, None):
            p = flame_payload([buffer(100), kernel(0, 0, "t"), kernel(0, 1, "m")], sites, {}, frame_limit=limit)
            t = p["launches"]["stack"][0]
            self.assertEqual([p["frames"][i] for i in p["stacks"][t]], ["worker", "encode"])
            self.assertEqual(p["stackInferred"][t], 0)

    def test_frame_limit_comes_from_the_capture(self):
        self.assertEqual(frame_limit({"tool": "frida"}), 8)
        self.assertEqual(frame_limit({"tool": "frida", "call_site_frame_limit": 16}), 16)
        self.assertIsNone(frame_limit({"tool": "dynamorio"}))

    def test_none_without_ordered_launches(self):
        self.assertIsNone(flame_payload([buffer(100)], {}, {}))

    def test_call_site_frames(self):
        capture = {"kernels": [{"call_sites": [{"id": "a", "frames": ["x!f"]}]}, {"function": "k"}]}
        self.assertEqual(call_site_frames(capture), {"a": ["x!f"]})



class FlamePages(unittest.TestCase):
    def test_write_flame_pages_escapes_and_fills_templates(self):
        payload = flame_payload(timed_step(), SITES, {})
        payload["kernelNames"] = ["</script><b>x"]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            write_flame_pages(out, payload, "Qwen &amp; friends")
            page = (out / "flame.html").read_text()
            graph = (out / "flame-graph.html").read_text()
            data = (out / "flame-data.js").read_text()
            self.assertTrue((out / "flame-core.js").is_file())
        self.assertIn('href="flame.html"', graph)
        self.assertNotIn("@TITLE@", graph)
        self.assertIn('href="flame-graph.html"', page)
        self.assertIn("Qwen &amp; friends", page)
        self.assertNotIn("@TITLE@", page)
        self.assertTrue(data.startswith("const FLAME = "))
        self.assertIn("\\u003c/script>", data)
        self.assertNotIn("</script>", data)
        self.assertEqual(json.loads(data[len("const FLAME = "):data.rindex(";")]), payload)

class SourceLinks(unittest.TestCase):
    def test_graph_source_url_matches_report_encoding(self):
        from types import SimpleNamespace
        from dbtp.graph import source_url
        launch = SimpleNamespace(source=Path("/srv/x/a b.metal"), source_line=7)
        self.assertEqual(source_url(launch), "vscode://file/srv/x/a%20b.metal:7")

@unittest.skipUnless(shutil.which("node"), "node is not installed")
class FlameCoreJS(unittest.TestCase):
    def test_node_suite_passes(self):
        # source_links.test.js tests explainer/, which the release export does not ship.
        suites = [str(path) for name in ("flame_core.test.js", "source_links.test.js")
                  if (path := Path(__file__).with_name(name)).is_file()]
        result = subprocess.run(["node", "--test", *suites], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

if __name__ == "__main__":
    unittest.main()
