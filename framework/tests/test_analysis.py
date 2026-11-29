# SPDX-License-Identifier: MIT
"""Analysis arithmetic, kernel placement and compare-page parsing."""
from pathlib import Path
import tempfile
import unittest

from dbtp.analyze import analyze, place_kernels
from dbtp.compare import program_expectations
from dbtp.report import aggregate


def kernel(i, replay_ns, flops=None, cb=0):
    counters = {} if flops is None else dict(flops=flops, bytes_read=1000, bytes_written=1000)
    return dict(id=i, kind="gpu_kernel", name=f"k{i}", track="gpu:q0", start_ns=None, dur_ns=None,
                time_source="none", args=dict(command_buffer=cb, launch_index=i, replay_ns=replay_ns),
                counters=counters, counter_source=dict.fromkeys(counters, "modeled"))


class Analysis(unittest.TestCase):
    def test_placement_splits_the_measured_buffer_in_proportion_to_replay(self):
        buffer = dict(id=0, kind="command_buffer", name="CB 0", track="gpu:cb", start_ns=1000, dur_ns=900,
                      time_source="measured", args=dict(launches=2))
        placed = place_kernels([buffer, kernel(1, 100, cb=0), kernel(2, 200, cb=0)])
        self.assertEqual(placed[1], dict(start_ns=1000, dur_ns=300, time_source="estimated_placement"))
        self.assertEqual(placed[2], dict(start_ns=1300, dur_ns=600, time_source="estimated_placement"))

    def test_rates_use_ns_so_flops_per_ns_is_gflops(self):
        result = analyze({"slices": [kernel(1, 1000, flops=2_000_000)]}, {})
        metrics = result["slices"][0]["metrics"]
        self.assertAlmostEqual(metrics["GFLOP/s"][0], 2000.0)
        self.assertAlmostEqual(metrics["GB/s"][0], 2.0)
        self.assertAlmostEqual(metrics["FLOPs/B"][0], 1000.0)

    def test_aggregate_leaves_time_unset_when_any_launch_is_untimed(self):
        rows = aggregate([kernel(1, 100, flops=10), kernel(1, None, flops=10) | {"id": 2}])
        self.assertIsNone(rows[0]["elapsed"])
        self.assertEqual(rows[0]["available_ns"], 100)


class ProgramExpectations(unittest.TestCase):
    def test_parses_the_workloads_own_expected_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "raw").mkdir()
            (run / "raw" / "baseline.stdout.log").write_text(
                "result acc=1\nexpected calls: dot=1000 axpy=1000 fib=21891\n"
                "expected FLOPs (double precision): dot=8192000 copy=0 total=16384000\n"
                "expected bytes: dot read=65536000; axpy read=65536000 write=32768000\n")
            expected, log = program_expectations([run])
        self.assertEqual(log.name, "baseline.stdout.log")
        self.assertEqual(expected["dot"], dict(calls=1000, flops=8192000, bytes_read=65536000))
        self.assertEqual(expected["axpy"]["bytes_written"], 32768000)
        self.assertNotIn("total", expected)


if __name__ == "__main__":
    unittest.main()
