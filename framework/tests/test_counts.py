# SPDX-License-Identifier: MIT
from copy import deepcopy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from dbtp import count_aarch64 as arm, counts
from dbtp.count_report import report_counts
from dbtp.count_run import frida_count_client


class FridaCountClient(unittest.TestCase):
    def test_selects_only_the_worktree_count_client_for_w1_and_w2(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root / "frida/build/legacy/fprof_count.dylib"
            legacy.parent.mkdir(parents=True)
            legacy.touch()
            predecessor = root / "framework/build/frida-count/fprof_count.dylib"
            predecessor.parent.mkdir(parents=True)
            predecessor.touch()
            with self.assertRaisesRegex(ValueError, "client missing"):
                frida_count_client(root, "w1_scalar")
            dedicated = root / "framework/build/frida-count-image-validation/fprof_count.dylib"
            dedicated.parent.mkdir(parents=True)
            dedicated.touch()
            for workload in ("w1_scalar", "w2_neon"):
                self.assertEqual(frida_count_client(root, workload), dedicated.resolve())
            with self.assertRaisesRegex(ValueError, "currently covers"):
                frida_count_client(root, "w3_scalar_ggml")


@unittest.skipUnless(shutil.which("xcrun"), "requires Apple's AArch64 LLVM tools")
class CountProfiles(unittest.TestCase):
    def setUp(self):
        self.module = dict(id="m", path="/fixture", uuid="00000000-0000-0000-0000-000000000001",
                           functions=[{"name": "test", "start": 4, "end": 36}])
        self.source = dict(schema=counts.BLOCKS, modules=[self.module],
                           coverage=dict(threads=[1, 2], start="process_start", excluded_modules=[],
                                         signals=0, faults=0),
                           blocks=[self.block(4, 1, [(4, "14000003"), (12, "11000400"), (16, "11000400")]),
                                   self.block(16, 2, [(16, "11000400"), (20, "d65f03c0")])])
        zeros = "0" * 64
        self.run = dict(id="A", tool="dynamorio", workload="fixture", argv=["/fixture"], cwd="/",
                        spec_sha256=zeros, binary_sha256=zeros, stdout_sha256=zeros,
                        environment={"THREADS": "2"}, input_sha256s={"/input": zeros})

    @staticmethod
    def block(offset, executions, words, module="m"):
        return dict(module=module, offset=offset, size=4 * len(words), executions=executions,
                    instructions=[dict(offset=pc, encoding=word, text="collector alias") for pc, word in words])

    def test_canonical_decode_and_counting_rules(self):
        version, disassembly = arm.decode_words(
            ["9b027c20", "9b027c20", "4e22cc20", "4c40a800", "d50b7420", "c8a87c09", "c80a7c09", "b8bfc108"])
        self.assertTrue(version)
        self.assertEqual(len(disassembly), 7)
        result = {word: arm.classify(asm, zero_block_bytes=64) for word, asm in disassembly.items()}
        self.assertEqual(result["9b027c20"].primary, "integer_mul_div")
        self.assertEqual(result["4e22cc20"].flops, 8)
        self.assertEqual(arm.classify("faddp.2d d0, v0").flops, 1)
        self.assertEqual(result["4c40a800"].bytes_read, 32)
        self.assertEqual(result["d50b7420"].bytes_written, 64)
        self.assertEqual(result["b8bfc108"].bytes_read, 4)
        self.assertTrue(result["c8a87c09"].bound and result["c80a7c09"].bound)

    def test_overlap_noncontiguous_blocks_role_and_closure(self):
        self.source["modules"].append(dict(id="tool", path="/tool", role="tool",
                                           uuid="00000000-0000-0000-0000-000000000002"))
        self.source["blocks"].append(self.block(4, 99, [(4, "d65f03c0")], module="tool"))
        profile = counts.check(counts.normalize(self.source, self.run))
        self.assertIn("tool", {b["module"] for b in profile["blocks"]})
        rows = {i["offset"]: i["executions"] for i in profile["instructions"]}
        self.assertEqual(rows, {4: 1, 12: 1, 16: 3, 20: 2})
        self.assertEqual(profile["summary"]["instructions"], 7)
        profile["blocks"][0]["encoding_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "encoding hash"):
            counts.check(profile)

    def test_equal_count_branch_target_starts_a_block(self):
        self.source["blocks"] = [self.block(4, 1, [(4, "34000060"), (8, "11000400"),
                                                   (12, "11000400"), (16, "d65f03c0")])]
        profile = counts.check(counts.normalize(self.source, self.run))
        self.assertEqual({b["offset"] for b in profile["hot_blocks"]}, {4, 8, 16})

    def test_report_preserves_operands_and_module_totals(self):
        self.source["blocks"][0]["instructions"][0]["encoding"] = "34000060"
        self.source["modules"].append(dict(id="tool", path="/tool", role="tool",
                                           uuid="00000000-0000-0000-0000-000000000002"))
        self.source["blocks"].append(self.block(4, 99, [(4, "d65f03c0")], module="tool"))
        profile = counts.check(counts.normalize(self.source, self.run))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            html = report_counts(root, profile, {}, root).read_text()
        data = json.loads(html.split('id="data">', 1)[1].split('</script>', 1)[0])
        app = [b for b in data["blocks"] if b["module"] == "m"]
        tools = [b for b in data["blocks"] if b["module"] == "tool"]
        self.assertEqual(sum(b["instructions"] for b in app), profile["summary"]["instructions"])
        self.assertEqual(sum(b["instructions"] for b in tools), 99)
        branch = next(row for b in app for row in b["rows"] if row[1] == "34000060")
        self.assertEqual(branch[-1], "cbz w0, +0x10")

    def test_native_timing_join_rejects_different_inputs_and_guest(self):
        profile = counts.normalize(self.source, self.run)
        timing = dict(schema=counts.TIMING, run={**self.run, "id": "B"}, method="native",
                      modules=[self.module], samples_ns=[10, 12])
        self.assertEqual(counts.join_timing(profile, timing)["identity"], "same program and inputs")
        for key, value in (("input_sha256s", {}), ("binary_sha256", "1" * 64), ("argv", ["/something-else"])):
            with self.assertRaisesRegex(ValueError, key):
                counts.join_timing(profile, {**timing, "run": {**timing["run"], key: value}})
        with self.assertRaisesRegex(ValueError, "module identities"):
            counts.join_timing(profile, {**timing, "modules": [{**self.module, "path": "/other"}]})
        with self.assertRaisesRegex(ValueError, "Linux guest"):
            counts.join_timing({**profile, "run": {**self.run, "tool": "qemu"}}, timing)

    def test_repeatability_detects_changes_with_same_function_total(self):
        first = counts.normalize(self.source, self.run)
        changed = deepcopy(self.source)
        changed["blocks"][0]["instructions"][1]["encoding"] = "11000800"
        self.assertEqual(counts.repeatability(first, {**first, "run": {**self.run, "id": "B"}})[0]["status"], "exact")
        second = counts.normalize(changed, {**self.run, "id": "B"})
        result, = counts.repeatability(first, second)
        self.assertEqual((result["function"], result["status"], result["minimum"], result["maximum"]),
                         ("test", "varies", 7, 7))
        self.assertEqual({i["offset"] for i in result["changed_instructions"]}, {12})
        second["coverage"]["signals"] = None
        third = {**second, "run": {**second["run"], "id": "C"}}
        self.assertEqual(counts.repeatability(second, third)[0]["status"], "unverified")

    def test_collector_metric_disagreement_fails(self):
        self.source["blocks"][0]["metrics"] = {"flops": 1}
        profile = counts.normalize(self.source, self.run)
        with self.assertRaisesRegex(ValueError, "Collector classification"):
            counts.check(profile)
