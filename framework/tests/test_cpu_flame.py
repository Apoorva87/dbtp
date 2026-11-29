# SPDX-License-Identifier: MIT
"""CPU flame pages: written from raw/callpaths.json, linked from the report, absent without it."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from dbtp.callpaths import cpu_flame_payload
from dbtp.flame import write_cpu_flame_pages
from dbtp.report import report
from tests.test_callpaths import sample


def cpu_trace():
    counters = {"calls": 2, "instructions": 20, "flops": 40, "bytes_read": 80, "bytes_written": 40}
    return {"schema": "dbtp.trace/1", "run": {"workload": "fixture", "tool": "frida"}, "peaks": {},
            "tracks": [{"id": "cpu:main", "kind": "cpu_thread", "name": "main"}], "flows": [],
            "slices": [{"id": 0, "kind": "cpu_function", "track": "cpu:main", "name": "work", "start_ns": None, "source": None, "time_source": "none",
                        "dur_ns": None, "counters": counters, "counter_source": {k: "counted" for k in counters},
                        "args": {"module": "w"}}]}


class CpuFlamePages(unittest.TestCase):
    def test_pages_are_written_filled_and_escaped(self):
        cp = sample()
        cp["frames"][1]["name"] = "</script><b>work"
        payload = cpu_flame_payload(cp, {}, "frida")
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            write_cpu_flame_pages(out, payload, "w1 &amp; x", identity=("w1", "Frida", "run-1"))
            chart, graph = (out / "flame.html").read_text(), (out / "flame-graph.html").read_text()
            data = (out / "flame-data.js").read_text()
            events = (out / "flame-events.js").read_text()
            self.assertTrue((out / "flame-core.js").is_file() and (out / "flame.css").is_file())
        for page in (chart, graph):
            for mark in ("@TITLE@", "@HEADER@", "@THEME@"):
                self.assertNotIn(mark, page)
            self.assertIn("w1 &amp; x", page)
            self.assertIn('<p class="dbtp-sub">w1 · Frida · run-1</p>', page)
        self.assertIn("instructions executed", chart)
        self.assertIn('href="flame-graph.html"', chart)
        self.assertIn('href="flame.html"', graph)
        self.assertNotIn("</script><b>", data)
        self.assertEqual(json.loads(data[len("const FLAME = "):data.rindex(";")]),
                         {k: v for k, v in payload.items() if k != "events"})
        self.assertEqual(json.loads(events[len("const FLAME_EVENTS = "):events.rindex(";")]), payload["events"])
        self.assertIn('src="flame-events.js"', chart)
        self.assertNotIn("flame-events.js", graph)

    def test_report_links_cpu_flame_pages_only_when_the_run_has_call_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run-1"
            (run / "raw").mkdir(parents=True)
            report(run, copy.deepcopy(cpu_trace()), {})
            self.assertFalse((run / "report" / "flame.html").exists())
            self.assertNotIn('href="flame.html"', (run / "report" / "index.html").read_text())
            (run / "raw" / "callpaths.json").write_text(json.dumps(sample()))
            report(run, copy.deepcopy(cpu_trace()), {})
            index = (run / "report" / "index.html").read_text()
            self.assertIn('href="flame.html"', index)
            self.assertIn('href="flame-graph.html"', index)
            self.assertIn("instructions executed", (run / "report" / "flame.html").read_text())
            self.assertIn('"kind":"cpu"', (run / "report" / "flame-data.js").read_text())


if __name__ == "__main__":
    unittest.main()
