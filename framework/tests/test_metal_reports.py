# SPDX-License-Identifier: MIT
import json
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from subprocess import TimeoutExpired

from dbtp.backends.frida import _read_capture, collect as collect_frida
from dbtp.gpu.reflection import apply_reflection
from dbtp.gpu.replay import case_key, recipe, replay_capture
from dbtp.graph import Binding, Launch, capture_edges, dependency_edges, launch_dag, logical_steps, read_frida_rounds, repeating_buffer_period
from dbtp.metal import ordered_trace
from dbtp.report import report


class MetalReports(unittest.TestCase):
    def test_export_contains_no_home_paths_or_raw_arguments(self):
        users_prefix = "/" + "Users/"
        home_prefix = "/" + "home/"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            report(path, {
                "run": {"workload": "fixture", "tool": "frida"},
                "peaks": {},
                "tracks": [{"id": "queue", "kind": "gpu_queue"}],
                "slices": [{
                    "id": 0, "kind": "gpu_kernel", "track": "queue",
                    "name": f'kernel at {users_prefix}example/device.metal', "start_ns": 0, "dur_ns": 320,
                    "time_source": "estimated_placement", "counter_source": {}, "counters": {},
                    "args": {"round": 0, "role": f'uses {home_prefix}example/file with a "quote"',
                             "source_url": f"{users_prefix}example/private.metal", "constants": [{"hex": "feed0123"}]},
                }],
                "flows": [],
            }, {})
            output = (path / "perfetto.json").read_text()
            self.assertNotIn(f"{users_prefix}", output)
            self.assertNotIn(f"{home_prefix}", output)
            self.assertNotIn("feed0123", output)
            self.assertNotIn("source_url", output)
            self.assertEqual(json.loads(output)["traceEvents"][1]["args"]["round"], 0)

    def test_replay_preserves_geometry_inline_bytes_and_buffer_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "kernel.metal"
            source.write_text("fixture")
            kernel = {"function": "copy_values", "source_file": source.name,
                      "source_sha256": sha256(source.read_bytes()).hexdigest()}
            dispatch = {"grid": [2, 1, 1], "group": [8, 1, 1], "dispatch_kind": "threadgroups",
                        "buffers": [
                            {"id": "0", "index": 0, "offset": 4, "buffer_length": 8, "small_hex": "0000000001000000"},
                            {"id": "0", "index": 3, "offset": 0, "buffer_length": 8, "small_hex": "0000000001000000"},
                        ],
                        "constants": [{"index": 1, "length": 4, "hex": "02000000"}]}
            args = recipe(dispatch, kernel, source.parent)
            self.assertEqual(args["dispatch_kind"], "threadgroups")
            self.assertEqual(args["buffers"][0]["offset"], 4)
            self.assertEqual(args["buffers"][1]["hex"], "02000000")
            self.assertIsNone(args["buffers"][2])
            self.assertEqual(args["buffers"][0]["allocation"], args["buffers"][3]["allocation"])
            dispatch["constants"][0].pop("hex")
            with self.assertRaisesRegex(ValueError, "inline constant payload unavailable"):
                recipe(dispatch, kernel, source.parent)

    def test_timed_out_case_is_persisted_and_never_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            source = path / "test.metal"
            source.write_text("fixture")
            kernel = {"function": "fixture", "source_file": source.name,
                      "source_sha256": sha256(source.read_bytes()).hexdigest()}
            dispatch = {"pipeline": "fixture", "grid": [1, 1, 1], "group": [1, 1, 1],
                        "dispatch_kind": "threads"}
            capture = path / "capture.json"
            capture.write_text(json.dumps({"kernels": [kernel], "sequence": [dispatch]}))
            ledger = path / "skips.json"

            def native(command, *, check, timeout, stdout, stderr, env=None):
                if command[0] != "/usr/bin/xcrun":
                    print("dbtp-replay begin 0", file=stderr, flush=True)
                    raise TimeoutExpired(command, timeout)

            with patch("dbtp.gpu.replay.subprocess.run", side_effect=native) as run:
                self.assertEqual(replay_capture(capture, path / "first", ledger)[2], {"0": "untimed: replay hang"})
                self.assertEqual(replay_capture(capture, path / "second", ledger)[2], {"0": "untimed: replay hang"})
                self.assertEqual(run.call_count, 2)
            self.assertIn(case_key(recipe(dispatch, kernel, path)), json.loads(ledger.read_text()))

    def test_step_boundary_can_span_and_split_command_buffers(self):
        groups = [
            (0, 5, [Launch("layer", (), round=0)]),
            (1, 12, [Launch("argmax", (), round=1), Launch("layer", (), round=1)]),
            (2, 9, [Launch("argmax", (), round=2)]),
        ]
        steps, note, labels = logical_steps(groups, "^argmax$")
        self.assertEqual(labels, {0: "Step 1", 1: "Step 2"})
        self.assertIn("2 logical steps", note)
        self.assertEqual([[x.command_buffer for x in step[2]] for step in steps], [[0, 1], [1, 2]])
        self.assertEqual([step[1] for step in steps], [None, None])

    def test_auto_detects_repeating_command_buffer_groups(self):
        groups = [(cb, 5, [Launch(name, (), round=cb)])
                  for cb, name in enumerate(("prefix", "first", "second", "first", "second"))]
        steps, note, labels = logical_steps(groups, None)
        self.assertEqual(list(labels.values()), ["Capture prefix", "Step 1", "Step 2"])
        self.assertEqual([step[1] for step in steps], [5, 10, 10])
        self.assertIn("2 command buffers", note)

    def test_capture_edges_keep_uncertain_overlap_out_of_dag(self):
        write = Binding("scratch", 0, 128, 5, "write", extent="unknown")
        read = Binding("scratch", 8, 120, 0, "read", extent="unknown")
        launches = [Launch("older write", (write,)), Launch("newer write", (write,)),
                    Launch("read", (read,))]
        edges = list(capture_edges(launches))
        self.assertEqual([(e.before, e.after, e.kind, e.earlier_candidates) for e in edges],
                         [(1, 2, "possible", 1)])
        with patch("dbtp.graph.graph_library") as library:
            launch_dag(launches, edges)
        library.return_value.DiGraph.return_value.add_edges_from.assert_called_once_with([])

    def test_modeled_writer_covers_the_first_byte_of_an_unknown_read(self):
        write = Binding("scratch", 0, 8192, 5, "write", extent="modeled")
        read = Binding("scratch", 4096, 32768, 0, "read", extent="unknown")
        edges = list(capture_edges([Launch("norm", (write,)), Launch("head", (read,))]))
        self.assertEqual([(e.start, e.end, e.kind) for e in edges], [(4096, 4097, "modeled range")])

    def test_graph_rejects_unfiltered_v2_sequence(self):
        raw = {"schema": "dbtp.capture/2", "kernels": [],
               "sequence": [{"pipeline_id": "fixture", "cb": 0}], "command_buffers": []}
        with self.assertRaisesRegex(ValueError, "filtered by offline reflection"):
            list(read_frida_rounds(Path("capture.json"), capture_data=raw))

    def test_ordered_trace_counts_retired_rows_by_pipeline(self):
        capture = {
            "kernels": [
                {"function": "fixture", "pipeline_id": "first", "launches": 1},
                {"function": "fixture", "pipeline_id": "first", "launches": 2, "retired": True},
                {"function": "fixture", "pipeline_id": "second", "launches": 4,
                 "call_sites": [{"id": "s1", "frames": ["lib!dispatch", "lib!main"]}]},
            ],
            "sequence": [
                {"pipeline_id": "first", "cb": 0},
                {"pipeline_id": "first", "cb": 0},
                {"pipeline_id": "second", "cb": 0},
            ],
            "command_buffers": [{"seq": 0, "launches": 3}],
        }
        trace = {"schema": "dbtp.trace/1",
                 "run": {"workload": "fixture", "tool": "frida", "manifest": "manifest.json"},
                 "tracks": [], "slices": [], "flows": [], "aggregates": []}
        path = Path("capture.json")
        with (patch("dbtp.metal.capture_options", return_value=(path, capture, None, None)),
              patch("dbtp.metal.graph_library_metadata", return_value={})):
            ordered, _ = ordered_trace(path.parent, trace, {})
        unsequenced = [row["counters"]["launches"] for row in ordered["slices"]
                       if row.get("args", {}).get("unsequenced")]
        self.assertEqual(unsequenced, [1, 3])
        self.assertEqual(ordered["call_sites"], {"s1": ["lib!dispatch", "lib!main"]})
        self.assertIsNone(ordered["call_site_frame_limit"])

    def test_repeating_period_matches_mlx_capture_and_rejects_unique_counts(self):
        mlx_dispatches = [150, 306, 251] + [119, 253, 141, 3] * 17
        self.assertEqual(repeating_buffer_period(mlx_dispatches), (3, 4, 71))
        self.assertIsNone(repeating_buffer_period([11, 19, 12, 13, 14, 15, 16]))

    def test_reflection_filters_slots_by_pipeline_and_resource_type(self):
        arguments = [
            {"index": 0, "type": 0, "access": 0, "size": 4},
            {"index": 1, "type": 2, "access": 0, "size": 0},
        ]
        capture = {
            "kernels": [{"pipeline_id": "verified"}, {
                "pipeline_id": "unverified", "arguments": arguments,
            }],
            "sequence": [
                {"pipeline_id": "verified", "grid": [1, 1, 1],
                 "buffers": [{"index": 0}, {"index": 1}],
                 "textures": [{"index": 0}, {"index": 1}]},
                {"pipeline_id": "unverified", "grid": [2, 1, 1],
                 "buffers": [{"index": 0}], "constants": [{"index": 2}]},
            ],
        }
        reflection = {"verified": {"arguments": arguments}}
        verified, unverified = apply_reflection(capture, reflection)["sequence"]
        self.assertTrue(verified["bindings_available"])
        self.assertEqual(verified["buffers"], [{"index": 0}])
        self.assertEqual(verified["textures"], [{"index": 1}])
        self.assertFalse(unverified["bindings_available"])
        self.assertEqual(unverified["buffers"], [])
        self.assertEqual(unverified["constants"], [])
        self.assertEqual(unverified["grid"], [2, 1, 1])
        self.assertEqual(len(capture["sequence"][0]["buffers"]), 2)

        capture["unhooked_calls"] = {"setThreadgroupMemoryLength_atIndex": 1}
        incomplete = apply_reflection(capture, reflection)["sequence"][0]
        self.assertFalse(incomplete["bindings_available"])
        self.assertEqual(incomplete["textures"], [])
        self.assertEqual(incomplete["grid"], [1, 1, 1])

    def test_metallib_read_write_binding_creates_only_possible_edges(self):
        capture = {
            "kernels": [{
                "function": "kernel", "pipeline_id": "one",
                "arguments": [{"index": 0, "type": 0, "access": 1, "size": 4}],
            }],
            "command_buffers": [{"seq": 0, "launches": 2}],
            "sequence": [{
                "pipeline_id": "one", "cb": 0,
                "buffers": [{"index": 0, "offset": 0, "id": "alias", "buffer_length": 4}],
                "bindings_available": True,
            }] * 2,
        }
        [(_, _, launches)] = list(read_frida_rounds(Path("capture.json"), capture_data=capture))
        [edge] = list(dependency_edges(launches))
        self.assertEqual((edge.before, edge.after, edge.kind), (0, 1, "?"))

    def test_metal_collect_fails_when_successful_workload_produces_no_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server = {"ready": {}, "driver": {}, "identity": {"json_path": "tokens"}}
            for name, options in (("finite", {}), ("server", server)):
                with self.subTest(name=name):
                    run = root / name
                    spec = {"name": name, **options}
                    with patch("dbtp.backends.frida._build_v2", return_value=root / "fprof_v2.dylib"), \
                         patch("dbtp.backends.frida._run_finite", return_value="same output"), \
                         patch("dbtp.backends.frida._run_server", return_value=[{"tokens": [1]}]):
                        with self.assertRaisesRegex(ValueError, r"did not write capture JSON .*capture\.json.*fprof\.log"):
                            collect_frida(spec=spec, root=root, run_dir=run, mode="metal")

    def test_capture_v2_requires_matching_run_nonce_and_workload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            capture = {"schema": "dbtp.capture/2", "workload": "fixture"}
            path.write_text(json.dumps(capture))
            with self.assertRaisesRegex(ValueError, "run ID differs"):
                _read_capture(path, "fixture", "current")
            capture["run_id"] = "current"
            path.write_text(json.dumps(capture))
            with self.assertRaisesRegex(ValueError, "workload differs"):
                _read_capture(path, "other", "current")
            self.assertEqual(_read_capture(path, "fixture", "current"), capture)

    def test_replay_rejects_unusable_reflected_bindings(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "kernel.metal"
            source.write_text("fixture")
            kernel = {"function": "copy_values", "source_file": source.name,
                      "source_sha256": sha256(source.read_bytes()).hexdigest(),
                      "arguments": [{"index": 0, "type": "buffer", "access": "write", "size": 8}]}
            dispatch = {"grid": [1, 1, 1], "group": [1, 1, 1], "dispatch_kind": "threads",
                        "constants": [{"index": 0, "length": 8, "hex": "00" * 8}]}
            with self.assertRaisesRegex(ValueError, "writable or unknown"):
                recipe(dispatch, kernel, source.parent, require_reflection=True)
            del dispatch["constants"]
            dispatch["buffers"] = [{"id": "out", "index": 0, "offset": 4, "buffer_length": 8}]
            with self.assertRaisesRegex(ValueError, "shorter than the reflected argument size"):
                recipe(dispatch, kernel, source.parent, require_reflection=True)


if __name__ == "__main__":
    unittest.main()
