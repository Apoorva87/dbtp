# SPDX-License-Identifier: MIT
"""dbtp.callpaths/1: loading, closure and nesting checks, and the CPU flame payload."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from dbtp.callpaths import check_callpaths, cpu_flame_payload, load_callpaths

ENTER, EXIT = 0, 1


def sample():
    """root(5) → main(10) → work(20, 2 calls) → leaf(8, 2 calls); main → fib(6) → fib(4, 2 calls): 53 instructions."""
    events = [(ENTER, 1, 5), (ENTER, 2, 9), (ENTER, 3, 14), (EXIT, 3, 18), (EXIT, 2, 23), (ENTER, 2, 25),
              (ENTER, 3, 35), (EXIT, 3, 39), (EXIT, 2, 39), (ENTER, 4, 41), (ENTER, 5, 44), (EXIT, 5, 46),
              (ENTER, 5, 47), (EXIT, 5, 49), (EXIT, 4, 51), (EXIT, 1, 53)]
    return {
        "schema": "dbtp.callpaths/1", "tool": "frida", "event_limit": 2_000_000,
        "frames": [{"name": n, "module": "w"} for n in ("main", "work", "leaf", "fib")],
        "nodes": {"parent": [-1, 0, 1, 2, 1, 4], "frame": [-1, 0, 1, 2, 3, 3], "calls": [0, 1, 2, 2, 1, 2],
                  "instructions": [5, 10, 20, 8, 6, 4], "flops": [0, 0, 40, 0, 0, 0],
                  "bytes_read": [0, 8, 80, 16, 0, 0], "bytes_written": [0, 0, 40, 0, 0, 0]},
        "threads": [{"id": 1, "label": "main thread", "root": 0, "instructions": 53,
                     "events": {"kind": [e[0] for e in events], "node": [e[1] for e in events],
                                "icount": [e[2] for e in events]},
                     "events_total": len(events), "capped": False, "unmatched_returns": 0}],
    }


FUNCTIONS = {"main": 10, "work": 20, "leaf": 8, "fib": 10}


class Checks(unittest.TestCase):
    def test_closure_passes_and_detects_a_missing_count(self):
        self.assertEqual(check_callpaths(sample(), FUNCTIONS, ["work", "fib"]), [])
        broken = sample()
        broken["nodes"]["instructions"][3] -= 1
        problems = check_callpaths(broken, FUNCTIONS, [])
        self.assertTrue(any("main thread" in p and "52" in p and "53" in p for p in problems), problems)

    def test_function_totals_compare_exclusive_counts_per_frame(self):
        self.assertEqual(check_callpaths(sample(), FUNCTIONS, ["fib"]), [])
        problems = check_callpaths(sample(), FUNCTIONS | {"fib": 11}, ["fib"])
        self.assertTrue(any("fib" in p and "10" in p and "11" in p for p in problems), problems)

    def test_badly_nested_events_are_reported(self):
        broken = sample()
        kinds = broken["threads"][0]["events"]["node"]
        kinds[3], kinds[4] = kinds[4], kinds[3]  # exit work before leaf
        self.assertTrue(any("nest" in p for p in check_callpaths(broken, FUNCTIONS, [])))

    def test_instruction_counts_must_not_go_backwards(self):
        broken = sample()
        broken["threads"][0]["events"]["icount"][2] = 3
        self.assertTrue(any("decreases" in p for p in check_callpaths(broken, FUNCTIONS, [])))

    def test_unmatched_returns_are_counted_not_fatal(self):
        cp = sample()
        cp["threads"][0]["unmatched_returns"] = 3
        self.assertEqual(check_callpaths(cp, FUNCTIONS, ["work"]), [])
        self.assertEqual(cpu_flame_payload(cp, {}, "frida")["threads"][0]["unmatched"], 3)

    def test_a_capped_list_may_end_with_open_calls(self):
        cp = sample()
        events = cp["threads"][0]["events"]
        for key in events:
            events[key] = events[key][:3]
        cp["threads"][0]["capped"] = True
        self.assertEqual(check_callpaths(cp, FUNCTIONS, []), [])


    def test_calls_must_equal_enter_events_on_uncapped_threads(self):
        broken = sample()
        broken["nodes"]["calls"] = [c * 7 for c in broken["nodes"]["calls"]]
        self.assertTrue(any("calls" in p and "enter" in p for p in check_callpaths(broken, FUNCTIONS, [])))
        capped = copy.deepcopy(broken)
        capped["threads"][0]["capped"] = True
        capped["threads"][0]["events_total"] = 99
        self.assertFalse(any("enter" in p for p in check_callpaths(capped, FUNCTIONS, [])))

    def test_a_thread_entered_mid_function_may_have_a_zero_call_frame(self):
        cp = sample()
        cp["nodes"]["calls"][1] = 0  # main: entered by the thread, not called (QEMU's __clone3 case)
        self.assertEqual(check_callpaths(cp, FUNCTIONS, []), [])
        cp["nodes"]["calls"][3] = 0  # leaf is not a thread entry
        self.assertTrue(any("leaf" in p for p in check_callpaths(cp, FUNCTIONS, [])))

    def test_every_parentless_node_is_a_thread_root(self):
        broken = sample()
        for key, value in (("parent", -1), ("frame", 0), ("calls", 0), ("instructions", 1_000_000),
                           ("flops", 0), ("bytes_read", 0), ("bytes_written", 0)):
            broken["nodes"][key].append(value)
        self.assertTrue(any("root" in p for p in check_callpaths(broken, FUNCTIONS, [])))

    def test_capped_flag_must_match_the_event_count(self):
        broken = sample()
        for key in broken["threads"][0]["events"]:
            broken["threads"][0]["events"][key] = broken["threads"][0]["events"][key][:4]
        self.assertTrue(any("capped" in p for p in check_callpaths(broken, FUNCTIONS, [])))
        over = sample() | {"event_limit": 3}
        self.assertTrue(any("limit" in p for p in check_callpaths(over, FUNCTIONS, [])))

    def test_threads_must_add_up_to_the_runs_counted_instructions(self):
        self.assertEqual(check_callpaths(sample(), FUNCTIONS, [], total_instructions=53), [])
        problems = check_callpaths(sample(), FUNCTIONS, [], total_instructions=60)
        self.assertTrue(any("53" in p and "60" in p for p in problems), problems)


class Payload(unittest.TestCase):
    def test_payload_interns_and_sums_bytes(self):
        p = cpu_flame_payload(sample(), {"GFLOP/s": 13310, "GB/s": 450.4}, "dynamorio")
        self.assertEqual((p["kind"], p["format"], p["tool"]), ("cpu", 1, "dynamorio"))
        self.assertEqual(p["frames"], ["main", "work", "leaf", "fib"])
        self.assertEqual(p["modules"], ["w"])
        self.assertEqual(p["nodes"]["bytes"], [0, 8, 120, 16, 0, 0])
        self.assertEqual(p["threads"][0]["eventsTotal"], 16)
        self.assertEqual(p["sources"]["instructions"], "counted")
        self.assertAlmostEqual(p["ridge"], 29.55, places=2)


    def test_events_are_encoded_apart_from_the_payload(self):
        p = cpu_flame_payload(sample(), {}, "frida")
        self.assertNotIn("events", p["threads"][0])
        self.assertEqual(p["events"][0]["e"], [1, 2, 3, -1, -1, 2, 3, -1, -1, 4, 5, -1, 5, -1, -1, -1])
        self.assertEqual(p["events"][0]["d"], [5, 4, 5, 4, 5, 2, 10, 4, 0, 2, 3, 2, 1, 2, 2, 2])
        self.assertFalse(p["threads"][0]["capped"])

    def test_page_event_budget_caps_threads_for_the_page(self):
        p = cpu_flame_payload(sample(), {}, "frida", page_events=5)
        self.assertEqual(len(p["events"][0]["e"]), 5)
        self.assertEqual(len(p["events"][0]["d"]), 5)
        self.assertTrue(p["threads"][0]["capped"])
        self.assertEqual(p["threads"][0]["eventsTotal"], 16)


    def test_a_thread_called_main_reads_as_a_thread(self):
        cp = sample()
        cp["threads"][0]["label"] = "main"
        self.assertEqual(cpu_flame_payload(cp, {}, "frida")["threads"][0]["label"], "main thread")


class Loading(unittest.TestCase):
    def write(self, data):
        directory = tempfile.mkdtemp()
        path = Path(directory) / "callpaths.json"
        path.write_text(json.dumps(data))
        return path

    def test_load_accepts_the_sample(self):
        self.assertEqual(load_callpaths(self.write(sample()))["tool"], "frida")

    def test_load_rejects_wrong_schema_and_ragged_columns(self):
        wrong = sample() | {"schema": "dbtp.callpaths/0"}
        with self.assertRaises(ValueError):
            load_callpaths(self.write(wrong))
        ragged = copy.deepcopy(sample())
        ragged["nodes"]["calls"].pop()
        with self.assertRaises(ValueError):
            load_callpaths(self.write(ragged))


if __name__ == "__main__":
    unittest.main()
