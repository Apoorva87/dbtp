# SPDX-License-Identifier: MIT
"""Tests for the Frida backend's parsers and converters (frida.py)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dbtp.backends import frida
from dbtp.trace import SCHEMA, validate

HEADER = ("function\tcalls\tentries\tdistinct_blocks\tblock_execs\tinsns\tflops_dp\tflops_sp\t"
          "flops_hp\tfp_arith_insns\tld_bytes\tst_bytes\tsve_sme_insns\tfmopa\tmix")
PY_HEADER = ("qualname\tfile:line\tcalls\tblock_execs\tinsns\tflops_dp\tflops_sp\tflops_hp\t"
             "fp_arith_insns\tld_bytes\tst_bytes")
REQUIRED = {"calls", "entries", "flops", "flops_dp", "flops_sp", "flops_hp",
            "bytes_read", "bytes_written", "instructions", "blocks"}


def stalker_log(rows, python_rows=()):
    lines = [
        "# fprof mode=stalker main=cbin!main@0x100000000 svl_bytes=64",
        "# fprof stalker report (frida-gum source build)",
        "svl_bytes=64 threads_followed=1 stalked_seconds=0.016",
        "",
        "# functions by instructions (top 100000); calls = ...",
        HEADER,
        *rows,
        "",
        "# watched functions (exact name match after module!)",
        "cbin!leaf calls=1 entries=1",
    ]
    if python_rows:
        lines += ["", "# Python attribution (current CPython frame at each block execution)",
                  PY_HEADER, *python_rows]
    return "\n".join(lines) + "\n"


def row(name, calls=1, entries=1, dp=0, sp=0, hp=0, ld=0, st=0, insns=10, blocks=3):
    return "\t".join(map(str, (name, calls, entries, 1, blocks, insns, dp, sp, hp, 0, ld, st, 0, 0,
                               "int=1,")))


class StalkerReport(unittest.TestCase):
    def convert(self, text):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "stalker.log"
            log.write_text(text)
            functions = frida._parse_stalker_report(log)
            python = frida._parse_python_report(log)
        return frida._convert_stalker(functions, python)

    def test_every_counter_and_function_survives(self):
        rows = [row("cbin!Foo::operator!=(int)", calls=7, entries=9, dp=5, sp=8210, hp=3,
                    ld=128, st=64, insns=999, blocks=33)]
        rows += [row(f"libfoo.dylib!f{i}", calls=0, entries=0) for i in range(44)]
        tracks, slices, flows, aggregates = self.convert(stalker_log(rows))
        functions = [s for s in slices if s["kind"] == "cpu_function"]
        self.assertEqual(len(functions), 45)
        target = next(s for s in functions if s["args"]["module"] == "cbin")
        self.assertEqual(target["name"], "Foo::operator!=(int)")
        counters = target["counters"]
        self.assertLessEqual(REQUIRED, counters.keys())
        self.assertEqual(counters["flops"], counters["flops_dp"] + counters["flops_sp"] + counters["flops_hp"])
        self.assertEqual(counters["flops"], 8218)
        self.assertEqual(counters["flops_sp"], 8210)
        self.assertEqual((counters["calls"], counters["entries"]), (7, 9))
        self.assertEqual((counters["bytes_read"], counters["bytes_written"]), (128, 64))
        self.assertEqual((counters["instructions"], counters["blocks"]), (999, 33))
        self.assertEqual(set(target["counter_source"].values()), {"counted"})
        self.assertLessEqual(REQUIRED, target["counter_source"].keys())
        # Zero is a counted value, not a missing one.
        zero = next(s for s in functions if s["name"] == "f0")
        self.assertEqual(zero["counters"]["flops"], 0)
        self.assertEqual(zero["counters"]["calls"], 0)
        validate({"schema": SCHEMA, "run": {"workload": "w", "tool": "frida", "manifest": "m"},
                  "tracks": tracks, "slices": [{"id": i, **s} for i, s in enumerate(slices)],
                  "flows": flows, "aggregates": aggregates})

    def test_unresolved_and_unknown_module_names(self):
        rows = [row("?!0x1234"), row("cbin!0x40")]
        _, slices, _, _ = self.convert(stalker_log(rows))
        self.assertEqual([(s["name"], s["args"]["module"]) for s in slices],
                         [("0x1234", "?"), ("0x40", "cbin")])

    def test_python_table_becomes_python_functions(self):
        source = Path(__file__).resolve()
        python = [
            f"<no Python frame>\t:0\t0\t10\t100\t1\t2\t0\t3\t40\t20",
            f"dot\t{source}:12\t50\t9119129\t50401309\t200000\t0\t0\t200000\t114035699\t57937932",
            f"<module>\t<frozen zipimport>:1\t1\t5\t50\t0\t0\t0\t0\t8\t8",
            f"<module>\t{source}:1\t0\t5\t50\t0\t0\t0\t0\t8\t8",
        ]
        tracks, slices, _, _ = self.convert(stalker_log([row("python3.14!main")], python))
        self.assertIn("cpu:python", {t["id"] for t in tracks})
        py = {s["name"]: s for s in slices if s["track"] == "cpu:python"}
        dot = py["py:dot"]
        self.assertEqual(dot["counters"]["calls"], 50)
        self.assertEqual(dot["counters"]["flops"], 200000)
        self.assertEqual(dot["counters"]["bytes_read"], 114035699)
        self.assertEqual(dot["args"]["language"], "python")
        self.assertEqual(dot["source"], {"file": str(source), "line": 12})
        self.assertEqual(py["py:<no Python frame>"]["counters"]["flops"], 3)
        # Two "<module>" rows keep separate names; non-file locations get no source link.
        modules = sorted(name for name in py if name.startswith("py:<module>"))
        self.assertEqual(len(modules), 2)
        self.assertTrue(all(py[m].get("source") is None or Path(py[m]["source"]["file"]).is_absolute()
                            for m in modules))

    def test_old_python_table_without_sp_hp_leaves_flops_unknown(self):
        text = stalker_log([row("python3.14!main")])
        text += ("\n# Python attribution\nqualname\tfile:line\tcalls\tblock_execs\tinsns\tflops_dp\t"
                 "fp_arith_insns\tld_bytes\tst_bytes\ndot\t/x.py:1\t5\t1\t2\t3\t3\t4\t5\n")
        _, slices, _, _ = self.convert(text)
        dot = next(s for s in slices if s["name"] == "py:dot")
        self.assertNotIn("flops", dot["counters"])
        self.assertEqual(dot["counters"]["flops_dp"], 3)


def stalker_json(functions, python=None):
    return json.dumps({
        "schema": "fprof.stalker/1", "svl_bytes": 64, "threads_followed": 1, "stalked_seconds": 0.1,
        "totals": {"block_execs": 1, "insns": 1},
        "functions": functions, "python": python,
    })


def jfn(module, name, **counts):
    base = dict(module=module, name=name, start="0x1000", calls=1, entries=1, tail_calls=0,
                distinct_blocks=1, block_execs=3, insns=10, flops_dp=0, flops_sp=0, flops_hp=0,
                fp_arith_insns=0, ld_bytes=0, st_bytes=0, sve_sme_insns=0, fmopa=0, mix={"int": 1})
    return {**base, **counts}


class StalkerJson(unittest.TestCase):
    def convert(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stalker.json"
            path.write_text(text)
            functions, python = frida._read_stalker_json(path)
        return frida._convert_stalker(functions, python)

    def test_json_keeps_every_function_and_counter(self):
        functions = [jfn("cbin", "Foo::operator!=(int)", calls=7, entries=9, tail_calls=2, flops_dp=5,
                         flops_sp=8210, flops_hp=3, ld_bytes=128, st_bytes=64, insns=999, block_execs=33)]
        functions += [jfn("libfoo.dylib", f"f{i}", calls=0, entries=0) for i in range(44)]
        _, slices, _, _ = self.convert(stalker_json(functions))
        self.assertEqual(len(slices), 45)
        target = slices[0]
        self.assertEqual((target["name"], target["args"]["module"]), ("Foo::operator!=(int)", "cbin"))
        c = target["counters"]
        self.assertLessEqual(REQUIRED, c.keys())
        self.assertEqual((c["flops"], c["flops_sp"], c["calls"], c["entries"]), (8218, 8210, 7, 9))
        self.assertEqual((c["bytes_read"], c["bytes_written"], c["instructions"], c["blocks"]), (128, 64, 999, 33))
        self.assertEqual(target["args"]["tail_calls"], 2)
        # the dbtp.callpaths/1 tail-call rule: B, conditional branches and BR to a function start
        for form in ("B.cond", "CBZ/CBNZ", "TBZ/TBNZ", "BR"):
            self.assertIn(form, target["args"]["calls_basis"])
        self.assertEqual(target["args"]["mix"], "int=1")
        self.assertEqual(set(target["counter_source"].values()), {"counted"})

    def test_json_python_rows(self):
        source = Path(__file__).resolve()
        python = {"rows": [
            dict(qualname="dot", file=str(source), line=12, calls=50, block_execs=9, insns=50,
                 flops_dp=200000, flops_sp=0, flops_hp=0, fp_arith_insns=1, ld_bytes=7, st_bytes=8),
            dict(qualname="<no Python frame>", file="", line=0, calls=0, block_execs=1, insns=2,
                 flops_dp=0, flops_sp=4, flops_hp=0, fp_arith_insns=1, ld_bytes=1, st_bytes=1),
        ]}
        tracks, slices, _, _ = self.convert(stalker_json([jfn("python3.14", "main")], python))
        self.assertIn("cpu:python", {t["id"] for t in tracks})
        py = {s["name"]: s for s in slices if s["track"] == "cpu:python"}
        self.assertEqual(py["py:dot"]["counters"]["flops"], 200000)
        self.assertEqual(py["py:dot"]["source"], {"file": str(source), "line": 12})
        self.assertEqual(py["py:<no Python frame>"]["counters"]["flops"], 4)

    def test_wrong_schema_is_refused(self):
        with self.assertRaisesRegex(ValueError, "fprof.stalker/1"):
            self.convert(json.dumps({"schema": "other"}))


def callpaths_fixture(limit):
    """A one-thread dbtp.callpaths/1 record: main -> dot."""
    return {"schema": "dbtp.callpaths/1", "tool": "frida", "event_limit": limit,
            "frames": [{"name": "main", "module": "w"}, {"name": "dot", "module": "w"}],
            "nodes": {"parent": [-1, 0, 1], "frame": [-1, 0, 1], "calls": [0, 1, 1],
                      "instructions": [5, 10, 100], "flops": [0, 0, 64],
                      "bytes_read": [0, 0, 512], "bytes_written": [0, 8, 0]},
            "threads": [{"id": 7, "label": "main", "root": 0, "instructions": 115,
                         "events": {"kind": [0, 0, 1, 1], "node": [1, 2, 2, 1],
                                    "icount": [5, 10, 110, 115]},
                         "events_total": 4, "capped": False, "unmatched_returns": 1}]}


class CpuCollect(unittest.TestCase):
    def run_collect(self, command, write_json=True, write_callpaths=True, **spec):
        seen = []

        def fake_run(*, spec, root, raw, env, label):
            seen.append(dict(env))
            if label == "profiled":
                Path(env["FPROF_OUT"]).write_text(stalker_log([row("w!dot", dp=8192000)]))
                python = {"rows": [dict(qualname="dot", file="/x.py", line=12, calls=50, block_execs=1,
                                        insns=2, flops_dp=3, flops_sp=0, flops_hp=0, fp_arith_insns=3,
                                        ld_bytes=4, st_bytes=5)]} if env.get("FPROF_PY") else None
                functions = [jfn("w", "dot", flops_dp=8192000)] + [jfn("w", f"g{i}") for i in range(60)]
                if write_json:
                    Path(env["FPROF_JSON"]).write_text(stalker_json(functions, python))
                if write_callpaths:
                    Path(env["FPROF_CALLPATHS"]).write_text(
                        json.dumps(callpaths_fixture(int(env["FPROF_CALL_EVENTS"]))))
            return "same stdout\n"

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dylib = root / "fprof_v2.dylib"
            dylib.write_bytes(b"x")
            with patch.object(frida, "_build_v2", return_value=dylib), \
                 patch.object(frida, "_run_finite", side_effect=fake_run):
                trace, metadata = frida.collect(spec={"name": "w", "cwd": ".", "command": command, **spec},
                                                root=root, run_dir=root / "run", mode="cpu")
        return seen, trace, metadata

    def test_cpu_mode_reads_every_function_from_json(self):
        seen, trace, metadata = self.run_collect(["bin/w1_scalar"])
        profiled = seen[-1]
        self.assertEqual(profiled["FPROF_MODE"], "stalker")
        self.assertTrue(profiled["FPROF_JSON"].endswith("raw/stalker.json"))
        self.assertNotIn("FPROF_PY", profiled)
        self.assertEqual(metadata["functions_listed"], 61)
        self.assertEqual(metadata["stalker_report"], "raw/stalker.json")
        dot = next(s for s in trace["slices"] if s["name"] == "dot")
        self.assertEqual(dot["counters"]["flops"], 8192000)

    def test_python_workload_sets_fprof_py(self):
        seen, trace, metadata = self.run_collect([".venv/bin/python", "src/w5_python.py"])
        self.assertEqual(seen[-1]["FPROF_PY"], "1")
        self.assertTrue(metadata["python_attribution"])
        self.assertIn("py:dot", {s["name"] for s in trace["slices"]})

    def test_missing_json_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "stalker.json"):
            self.run_collect(["bin/w1_scalar"], write_json=False)

    def test_call_paths_are_requested_from_the_profiled_run_only(self):
        seen, trace, metadata = self.run_collect(["bin/w1_scalar"])
        baseline, profiled = seen
        self.assertFalse(any(k.startswith("FPROF_") for k in baseline))
        self.assertTrue(profiled["FPROF_CALLPATHS"].endswith("run/raw/callpaths.json"))
        self.assertEqual(profiled["FPROF_CALL_EVENTS"], "2000000")
        self.assertEqual(metadata["callpaths"], {
            "file": "raw/callpaths.json", "event_limit": 2000000, "threads": 1, "call_paths": 3,
            "frames": 2, "events_total": 4, "capped_threads": 0, "unmatched_returns": 1})
        self.assertEqual(metadata["fprof_env"]["FPROF_CALL_EVENTS"], "2000000")

    def test_spec_call_events_sets_the_limit(self):
        seen, trace, metadata = self.run_collect(["bin/w1_scalar"], call_events=500)
        self.assertEqual(seen[-1]["FPROF_CALL_EVENTS"], "500")
        self.assertEqual(metadata["callpaths"]["event_limit"], 500)

    def test_missing_callpaths_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "callpaths.json"):
            self.run_collect(["bin/w1_scalar"], write_callpaths=False)


def capture_fixture(**extra):
    return {
        "schema": "dbtp.capture/2", "run_id": "r", "workload": "w", "incomplete": True,
        "unhooked_calls": {"setTexture_atIndex": 2},
        "kernels": [{
            "pipeline_id": "p", "function": "k1", "source_sha256": None, "source_file": None,
            "launches": 3,
            "shapes": [{"kind": "threads", "grid": [64, 1, 1], "group": [32, 1, 1], "count": 2},
                       {"kind": "indirect", "grid": None, "group": [32, 1, 1], "count": 1}],
            "buffers": [{"index": 0, "buffer_length_min": 16, "buffer_length_max": 16, "offset_max": 0,
                         "small_hex": "00" * 16}],
            "call_sites": [{"id": "00000000000000ab", "frames": ["a!f", "a!main"], "count": 3}],
        }],
        "command_buffers": [{"seq": 0, "gpu_start_s": 1.0, "gpu_end_s": 1.5, "launches": 3}],
        "sequence": [
            {"cb": 0, "kind": "dispatch", "pipeline": "k1", "dispatch_kind": "threads",
             "grid": [64, 1, 1], "group": [32, 1, 1], "call_site": "00000000000000ab"},
        ],
        **extra,
    }


class CaptureConversion(unittest.TestCase):
    def test_call_sites_and_buffers_are_kept(self):
        _, slices, _, _ = frida._convert_capture(capture_fixture(), None, Path("/"))
        kernel = next(s for s in slices if s["kind"] == "gpu_kernel")
        self.assertEqual(kernel["args"]["call_sites"],
                         [{"id": "00000000000000ab", "count": 3, "frames": ["a!f", "a!main"]}])
        self.assertEqual(kernel["args"]["buffers"][0]["index"], 0)
        self.assertNotIn("small_hex", kernel["args"]["buffers"][0])

    def test_old_capture_call_sites_have_no_id(self):
        capture = capture_fixture()
        for site in capture["kernels"][0]["call_sites"]:
            del site["id"]
        _, slices, _, _ = frida._convert_capture(capture, None, Path("/"))
        kernel = next(s for s in slices if s["kind"] == "gpu_kernel")
        self.assertEqual(kernel["args"]["call_sites"], [{"id": None, "count": 3, "frames": ["a!f", "a!main"]}])

    def test_capture_metadata_keeps_incomplete(self):
        summary = frida._capture_metadata(capture_fixture())
        self.assertIs(summary["capture_incomplete"], True)
        self.assertEqual(summary["unhooked_calls"], {"setTexture_atIndex": 2})
        self.assertEqual(summary["capture_summary"]["dispatch_records_with_call_site"], 1)
        self.assertEqual(summary["capture_summary"]["dispatch_records"], 1)


class DylibBuild(unittest.TestCase):
    def tree(self, root, script_body):
        (root / "scripts").mkdir(parents=True)
        (root / "scripts/fprof_v2.c").write_text("/* source */\n")
        (root / "scripts/build-fprof-v2.sh").write_text(script_body)
        (root / "raw").mkdir()

    BUILD = ("mkdir -p build/fprof_v2 && echo built >> build/fprof_v2/count && "
             "touch build/fprof_v2/fprof_v2.dylib\n")

    def test_rebuilds_when_source_is_newer(self):
        import os, time
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.tree(root, self.BUILD)
            dylib = frida._build_v2(root, root / "raw")          # missing: builds
            self.assertEqual((root / "build/fprof_v2/count").read_text().count("built"), 1)
            frida._build_v2(root, root / "raw")                  # up to date: no build
            self.assertEqual((root / "build/fprof_v2/count").read_text().count("built"), 1)
            old = time.time() - 100
            os.utime(dylib, (old, old))                          # source now newer
            frida._build_v2(root, root / "raw")
            self.assertEqual((root / "build/fprof_v2/count").read_text().count("built"), 2)
            self.assertTrue((root / "raw/build-fprof-v2.log").is_file())

    def test_failed_rebuild_refuses_with_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.tree(root, "echo compile error >&2; exit 3\n")
            with self.assertRaisesRegex(ValueError, "rebuild failed; see .*build-fprof-v2.log"):
                frida._build_v2(root, root / "raw")


if __name__ == "__main__":
    unittest.main()
