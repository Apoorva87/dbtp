# SPDX-License-Identifier: MIT
"""QEMU backend: plugin report parsing and unavailable counters (review fix Q1/Q2).

The FUNC lines are copied from guest runs of qemu/scripts/guest/memtest.c and
the w1 build; see qemu/notes/2026-11-29-review-fixes.md.
"""
from pathlib import Path
import tempfile
import unittest

from dbtp.backends.qemu import function_counters, function_slices, parse_report
from dbtp.trace import SCHEMA, validate

NEW_HEADER = ("# dbtprof report; counters used=14156 of 1048576; streaming VL seen=0 bits; "
              "helper_mem=mops,zva zva_bytes=64 mops_key=thread")
OLD_HEADER = "# dbtprof report; counters used=13606 of 1048576; streaming VL seen=0 bits"
HELPER = " helper_ld_bytes={} helper_st_bytes={} helper_ops={} helper_reexec={} helper_unsized={} undecoded_insns=0 fp_uncounted_insns={}"

NEW_REPORT = "\n".join([
    NEW_HEADER,
    "REGION memtest_static.syms lo=0x70000340 hi=0x70057e28 syms=1210",
    "FUNC mops_copy | calls=1 insns=256 tb_exec=252 tb_distinct=3 fp_insns=0 vec_insns=0 sve_sme_insns=0 flops=0 "
    "ld_bytes=1048576 st_bytes=1048576 ld_ops=0 st_ops=0" + HELPER.format(1048576, 1048576, 254, 251, 0, 0),
    "FUNC zva_zero | calls=2 insns=131336 tb_exec=33028 tb_distinct=4 fp_insns=0 vec_insns=0 sve_sme_insns=0 flops=0 "
    "ld_bytes=0 st_bytes=2097152 ld_ops=0 st_ops=0" + HELPER.format(0, 2097152, 33024, 256, 0, 0),
    "FUNC kernel | calls=16 insns=9872 tb_exec=1632 tb_distinct=11 fp_insns=1024 vec_insns=3392 sve_sme_insns=3392 "
    "flops=524288 flops_fp32=524288 (sve_sme_runtime_fp32=524288) ld_bytes=131456 st_bytes=16640 ld_ops=32800 "
    "st_ops=4112" + HELPER.format(0, 0, 0, 0, 0, 0),
    "TOTAL memtest_static.syms | insns=1 tb_exec=1 flops=0 ld_bytes=0 st_bytes=0",
    "MIX memtest_static.syms | mops_copy | cpyfm=250",
    "MIX memtest_static.syms | mops_copy | cpyfp=2",
    "MIX memtest_static.syms | zva_zero | dc=33024",
    "MIX memtest_static.syms | kernel | fmopa=1024",
])


class QemuReport(unittest.TestCase):
    def parse(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "counts.log"
            path.write_text(text + "\n")
            return parse_report(path)

    def test_parses_helper_bytes_and_header(self):
        regions, mixes, svl, header = self.parse(NEW_REPORT)
        self.assertEqual(svl, 0)
        self.assertEqual(header, {"helper_mem": "mops,zva", "zva_bytes": "64", "mops_key": "thread"})
        copy = regions["memtest_static.syms"]["mops_copy"]
        self.assertEqual((copy["bytes_read"], copy["bytes_written"]), (1048576, 1048576))
        self.assertEqual((copy["helper_ld_bytes"], copy["helper_reexec"]), (1048576, 251))
        self.assertEqual(regions["memtest_static.syms"]["zva_zero"]["bytes_written"], 2097152)
        self.assertEqual(regions["memtest_static.syms"]["kernel"]["sve_sme_runtime_fp32"], 524288)
        self.assertEqual(mixes["memtest_static.syms", "mops_copy"], {"cpyfm": 250, "cpyfp": 2})

    def test_counted_helper_bytes_stay_counted(self):
        regions, mixes, _, header = self.parse(NEW_REPORT)
        functions = regions["memtest_static.syms"]
        slices = function_slices(functions, {n: mixes["memtest_static.syms", n] for n in functions}, header)
        by_name = {s["name"]: s for s in slices}
        self.assertEqual(by_name["mops_copy"]["counters"]["bytes_read"], 1048576)
        self.assertEqual(by_name["mops_copy"]["counter_source"]["bytes_written"], "counted")
        self.assertNotIn("unavailable", by_name["mops_copy"]["args"])
        self.assertEqual(by_name["kernel"]["counters"]["flops"], 524288)
        trace = dict(schema=SCHEMA, run=dict(workload="memtest", tool="qemu", manifest="manifest.json"),
                     tracks=[dict(id="cpu:guest", kind="cpu_thread")], slices=slices, flows=[], aggregates=[])
        validate(trace)

    def test_unsized_helper_marks_bytes_unavailable_not_zero(self):
        values = dict(calls=41, bytes_read=0, bytes_written=0, helper_unsized=123, flops=0)
        counters, unavailable = function_counters(values, {"cpyfp": 41}, {"helper_mem": "mops(unavailable),zva"})
        self.assertIsNone(counters["bytes_read"])
        self.assertIsNone(counters["bytes_written"])
        self.assertIn("123 executions", unavailable["bytes"])
        self.assertEqual(counters["flops"], 0)

    def test_old_plugin_report_with_mops_marks_bytes_unavailable(self):
        # Pre-fix plugin (no helper_mem= in the header): __memcpy_mops showed
        # ld_bytes=0 st_bytes=0 although it copied memory (qemu/logs/40_dbtprof_counts.report.big.log).
        text = "\n".join([
            OLD_HEADER, "REGION w1.syms lo=0x10000340 hi=0x10057e28 syms=1206",
            "FUNC __memcpy_mops | calls=41 insns=246 tb_exec=41 tb_distinct=1 fp_insns=0 vec_insns=0 "
            "sve_sme_insns=0 flops=0 ld_bytes=0 st_bytes=0 ld_ops=0 st_ops=0",
            "FUNC dot | calls=1000 insns=20485000 tb_exec=4098000 tb_distinct=4 fp_insns=4096000 vec_insns=0 "
            "sve_sme_insns=0 flops=8192000 flops_fp64=8192000 ld_bytes=65536000 st_bytes=0 ld_ops=8192000 st_ops=0",
            "MIX w1.syms | __memcpy_mops | cpyfp=41", "MIX w1.syms | dot | fmadd=4096000",
        ])
        regions, mixes, _, header = self.parse(text)
        self.assertEqual(header, {})
        functions = regions["w1.syms"]
        slices = {s["name"]: s for s in function_slices(
            functions, {n: mixes["w1.syms", n] for n in functions}, header)}
        self.assertIsNone(slices["__memcpy_mops"]["counters"]["bytes_read"])
        self.assertNotIn("bytes_read", slices["__memcpy_mops"]["counter_source"])
        self.assertIn("bytes", slices["__memcpy_mops"]["args"]["unavailable"])
        self.assertEqual(slices["dot"]["counters"]["bytes_read"], 65536000)
        self.assertEqual(slices["dot"]["counters"]["flops"], 8192000)

    def test_uncounted_fp_marks_flops_unavailable(self):
        values = {"calls": 1, "flops": 512, "flops_fp32": 512, "sve_sme_runtime_fp32": 512,
                  "fp_uncounted_insns": 4, "bytes_read": 64, "bytes_written": 0}
        counters, unavailable = function_counters(values, {"fmopa": 5}, {"helper_mem": "mops,zva"})
        self.assertIsNone(counters["flops"])
        self.assertIsNone(counters["flops_fp32"])
        self.assertIsNone(counters["sve_sme_runtime_fp32"])
        self.assertEqual(counters["bytes_read"], 64)
        self.assertIn("4 executions", unavailable["flops"])


if __name__ == "__main__":
    unittest.main()
