# SPDX-License-Identifier: MIT
"""Tests for the DynamoRIO backend's CPU and Metal converters (dynamorio.py)."""
import ctypes
import json
import os
from pathlib import Path
import runpy
import tempfile
import time
import unittest

from dbtp.backends import dynamorio
from dbtp.callpaths import load_callpaths

W1 = Path(__file__).resolve().parents[2] / "workloads" / "bin" / "w1_scalar"

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "dynamorio"
PROBE = TOOL / "scripts/tests/dladdr_probe"
FIELDS = ("start", "mod", "offs", "sym", "symoff", "count", "ninstr", "flops64", "flops32",
          "flops16", "fp_instrs", "ld_bytes", "st_bytes", "loads", "stores", "sme", "xx",
          "streaming", "other_ops", "ops")
MANGLED_DISPATCH = "_ZN3mlx4core5metal14CommandEncoder16dispatch_threadsEN3MTL4SizeES4_"


def bb(start, mod, offs, sym, symoff, count, ninstr=4, flops64=0, ld=0, st=0):
    values = dict(start=hex(start), mod=mod, offs=hex(offs), sym=sym, symoff=hex(symoff),
                  count=count, ninstr=ninstr, flops64=flops64, flops32=0, flops16=0, fp_instrs=0,
                  ld_bytes=ld, st_bytes=st, loads=0, stores=0, sme=0, xx=0, streaming=0,
                  other_ops=0, ops="add:1")
    return "bb," + ",".join(str(values[field]) for field in FIELDS)


def cpu_trace(directory, rows):
    path = Path(directory) / "dbtprof.big.log"
    path.write_text("start,pid=1,objc=0,sme_native=0,nocount=0,wraps=0,counter=atomic,zva_bytes=64\n"
                    "summary,native_dump=0,threads_seen=1\n" + "\n".join(rows) + "\n")
    return path


def by_name(slices):
    return {row["name"]: row for row in slices}


class DladdrInfo(ctypes.Structure):
    _fields_ = [("dli_fname", ctypes.c_char_p), ("dli_fbase", ctypes.c_void_p),
                ("dli_sname", ctypes.c_char_p), ("dli_saddr", ctypes.c_void_p)]


def dladdr(address):
    libc = ctypes.CDLL(None)
    libc.dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DladdrInfo)]
    info = DladdrInfo()
    if not libc.dladdr(address, ctypes.byref(info)):
        return None
    return info.dli_fname.decode(), info.dli_sname.decode(), info.dli_saddr


class CpuEvents(unittest.TestCase):
    def test_functions_with_one_name_stay_apart_when_their_entries_differ(self):
        module = "/nonexistent/libfoo.dylib"
        rows = [bb(0x104000, module, 0x4000, "std::__1::vector<>::__append", 0, 10, ninstr=5),
                bb(0x104010, module, 0x4010, "std::__1::vector<>::__append", 0x10, 7, ninstr=2),
                bb(0x108000, module, 0x8000, "std::__1::vector<>::__append", 0, 3, ninstr=6)]
        with tempfile.TemporaryDirectory() as directory:
            _, slices, aggregates = dynamorio.cpu_events(cpu_trace(directory, rows), TOOL, {})
        names = by_name(slices)
        self.assertEqual(len(slices), 2)
        first = names["std::__1::vector<>::__append [+0x4000]"]
        second = names["std::__1::vector<>::__append [+0x8000]"]
        self.assertEqual(first["counters"]["calls"], 10)
        self.assertEqual(first["counters"]["instructions"], 10 * 5 + 7 * 2)
        self.assertEqual(second["counters"]["calls"], 3)
        self.assertEqual(first["args"]["entry_offset"], "0x4000")
        self.assertEqual(len(aggregates), 2)

    def test_calls_come_from_the_call_paths_when_given(self):
        # spin loops back to its own start (entry block runs 4 times, 1 call); leaf is entered
        # by 2 calls and 3 tail calls through two call-path nodes; a second record of leaf's
        # entry block counts its calls once; a call target inside a function is not its entry.
        module = "/nonexistent/libfoo.dylib"
        rows = [bb(0x104000, module, 0x4000, "spin", 0, 4, ninstr=2),
                bb(0x104100, module, 0x4100, "leaf", 0, 3, ninstr=2),
                bb(0x104100, module, 0x4100, "leaf", 0, 2, ninstr=1),
                bb(0x104108, module, 0x4108, "leaf", 8, 1, ninstr=1)]
        client = {"frame_pcs": [0x104000, 0x104100, 0x104108],
                  "nodes": {"frame": [-1, 0, 1, 1, 2], "calls": [0, 1, 2, 3, 1]}}
        calls_at = dynamorio.call_counts(client)
        self.assertEqual(calls_at, {0x104000: 1, 0x104100: 5, 0x104108: 1})
        with tempfile.TemporaryDirectory() as directory:
            trace = cpu_trace(directory, rows)
            _, slices, _ = dynamorio.cpu_events(trace, TOOL, {}, calls_at=calls_at)
            _, old, _ = dynamorio.cpu_events(trace, TOOL, {})
        names, old = by_name(slices), by_name(old)
        self.assertEqual(names["spin"]["counters"]["calls"], 1)
        self.assertEqual(names["leaf"]["counters"]["calls"], 5)
        self.assertIn("call paths", names["leaf"]["args"]["call_count_basis"])
        self.assertEqual(old["spin"]["counters"]["calls"], 4)
        self.assertEqual(old["leaf"]["args"]["call_count_basis"], "function entry block executions")

    def test_long_names_and_escaped_commas_survive(self):
        name = "A" * 300 + "%2C" + "B%25"
        rows = [bb(0x104000, "/nonexistent/libfoo.dylib", 0x4000, name, 0, 1)]
        with tempfile.TemporaryDirectory() as directory:
            _, slices, _ = dynamorio.cpu_events(cpu_trace(directory, rows), TOOL, {})
        self.assertEqual([row["name"] for row in slices], ["A" * 300 + ",B%"])

    @unittest.skipUnless(PROBE.is_file(), "dynamorio/scripts/tests/dladdr_probe is not built")
    def test_shared_cache_blocks_get_dladdr_names(self):
        # DynamoRIO reports no module for dyld shared cache code ("?"); the slide is the same
        # in every process for one boot, so this process's memset address is valid for the probe.
        memset = ctypes.cast(ctypes.CDLL(None).memset, ctypes.c_void_p).value
        image, symbol, start = dladdr(memset)
        rows = [bb(start, "?", 0, "?", 0, 5, st=16), bb(start + 4, "?", 0, "?", 0, 2),
                bb(0x10, "?", 0, "?", 0, 9)]
        with tempfile.TemporaryDirectory() as directory:
            _, slices, _ = dynamorio.cpu_events(cpu_trace(directory, rows), TOOL, {})
        names = by_name(slices)
        named = names["~" + symbol]
        self.assertEqual(named["args"]["module"], os.path.basename(image))
        self.assertEqual(named["counters"]["calls"], 5)
        self.assertEqual(named["counters"]["bytes_written"], 80)
        self.assertIn("dladdr", named["args"]["symbol_source"])
        self.assertEqual(names["<unresolved>"]["counters"]["basic_blocks"], 9)


def write_metal_raw(directory, rows):
    prefix = Path(directory) / "metal"
    prefix.with_suffix(".raw.tsv").write_text("\n".join(rows) + "\n")
    return prefix


def stack(stack_id, frames):
    return ["\t".join(("stack", stack_id, str(index), hex(pc), name, hex(pc - 0x10), image, hex(base)))
            for index, (pc, name, image, base) in enumerate(frames)]


MLX, PYTHON = "/fake/lib/libmlx.dylib", "/fake/lib/libpython3.14.dylib"
INNER = (0x14d4bf138, MANGLED_DISPATCH, MLX, 0x14c784000)
STACK_A = [INNER, (0x14d000100, "_ZN3mlx4core6Matmul8eval_gpuEv", MLX, 0x14c784000),
           (0x101200300, "_PyEval_EvalFrameDefault", PYTHON, 0x101000000)]
STACK_B = [INNER, (0x14d000200, "?", MLX, 0x14c784000)]


def launch(pipeline, grid, count, stack_id=None):
    pc, name, image, base = INNER
    values = ["launch", pipeline, "1", *map(str, grid), "32", "1", "1", str(count), hex(pc), name,
              hex(pc - 0x6c), image, hex(base)]
    return "\t".join(values + ([stack_id] if stack_id else []))


class MetalEvents(unittest.TestCase):
    def convert(self, directory, rows):
        prefix = write_metal_raw(directory, rows)
        convert = runpy.run_path(str(TOOL / "scripts/metal_capture.py"))["convert"]
        capture = convert(prefix, "w6", prefix.with_suffix(".raw.tsv"))
        _, slices, _ = dynamorio.metal_events(capture, prefix.with_suffix(".raw.tsv"), {}, Path(directory))
        return capture, slices

    def test_launches_carry_their_call_stacks(self):
        rows = ["command\t1\t1.0\t1.5\t5", "pipeline\t7\t0\tvv_Addfloat32",
                *stack("00000000000000aa", STACK_A), *stack("00000000000000bb", STACK_B),
                launch("7", (64, 1, 1), 2, "00000000000000aa"),
                launch("7", (128, 1, 1), 1, "00000000000000aa"),
                launch("7", (128, 1, 1), 2, "00000000000000bb"),
                "finished\t1\t1"]
        with tempfile.TemporaryDirectory() as directory:
            capture, slices = self.convert(directory, rows)
        dispatch = "libmlx.dylib!mlx::core::metal::CommandEncoder::dispatch_threads(MTL::Size, MTL::Size)"
        frames_a = [dispatch, "libmlx.dylib!mlx::core::Matmul::eval_gpu()",
                    "libpython3.14.dylib!_PyEval_EvalFrameDefault"]
        frames_b = [dispatch, "libmlx.dylib+0x87c200"]
        kernel_sites = {row["id"]: row for row in capture["kernels"][0]["call_sites"]}
        self.assertEqual(kernel_sites["00000000000000aa"], {"id": "00000000000000aa", "count": 3,
                                                           "frames": frames_a})
        self.assertEqual(kernel_sites["00000000000000bb"]["frames"], frames_b)
        shapes = {tuple(row["args"]["grid"]): row for row in slices if row["kind"] == "gpu_kernel"}
        self.assertEqual(shapes[(64, 1, 1)]["args"]["call_sites"],
                         [{"id": "00000000000000aa", "count": 2, "frames": frames_a}])
        wide = sorted(shapes[(128, 1, 1)]["args"]["call_sites"], key=lambda row: row["id"])
        self.assertEqual([(row["id"], row["count"]) for row in wide],
                         [("00000000000000aa", 1), ("00000000000000bb", 2)])
        for row in shapes.values():
            self.assertEqual(sum(site["count"] for site in row["args"]["call_sites"]),
                             row["counters"]["launches"])

    def test_captures_without_stacks_still_convert(self):
        rows = ["command\t1\t1.0\t1.5\t2", "pipeline\t7\t0\tvv_Addfloat32",
                launch("7", (64, 1, 1), 2), "finished\t1\t1"]
        with tempfile.TemporaryDirectory() as directory:
            capture, slices = self.convert(directory, rows)
        dispatch = "libmlx.dylib!mlx::core::metal::CommandEncoder::dispatch_threads(MTL::Size, MTL::Size)"
        self.assertEqual(capture["kernels"][0]["call_sites"], [{"frames": [dispatch], "count": 2}])
        (kernel,) = [row for row in slices if row["kind"] == "gpu_kernel"]
        self.assertEqual(kernel["args"]["call_sites"], [{"frames": [dispatch], "count": 2}])


class CallPaths(unittest.TestCase):
    MODULE = "/nonexistent/libfoo.dylib"

    def client_file(self, directory, frames, pcs, node_frames):
        count = len(node_frames)
        data = {"schema": "dbtp.callpaths/1", "tool": "dynamorio", "event_limit": 10,
                "frames": frames, "frame_pcs": pcs,
                "nodes": {"parent": [-1] + [0] * (count - 1), "frame": node_frames,
                          **{c: [1] * count for c in ("calls", "instructions", "flops", "bytes_read",
                                                      "bytes_written")}},
                "threads": [{"id": 1, "label": "main", "root": 0, "instructions": count,
                             "events": {"kind": [], "node": [], "icount": []}, "events_total": 0,
                             "capped": False, "unmatched_returns": 0}]}
        path = Path(directory) / "callpaths.dynamorio.json"
        path.write_text(json.dumps(data))
        return path

    def convert(self, directory, rows, frames, pcs, node_frames):
        block_functions = {}
        _, slices, _ = dynamorio.cpu_events(cpu_trace(directory, rows), TOOL, {}, block_functions)
        out = Path(directory) / "callpaths.json"
        dynamorio.name_callpaths(self.client_file(directory, frames, pcs, node_frames),
                                 block_functions, out)
        return slices, load_callpaths(out)

    def test_frames_take_the_slice_name_of_the_block_at_their_target(self):
        rows = [bb(0x104000, self.MODULE, 0x4000, "f", 0, 10),
                bb(0x108000, self.MODULE, 0x8000, "f", 0, 3)]
        frames = [{"name": "f", "module": "libfoo.dylib"}, {"name": "f", "module": "libfoo.dylib"},
                  {"name": "0x999000", "module": "?"}]
        with tempfile.TemporaryDirectory() as directory:
            slices, cp = self.convert(directory, rows, frames, [0x104000, 0x108000, 0x999000],
                                      [-1, 0, 1, 2])
        self.assertNotIn("frame_pcs", cp)
        self.assertEqual({row["name"] for row in slices}, {"f [+0x4000]", "f [+0x8000]"})
        self.assertEqual(cp["frames"], [{"name": "f [+0x4000]", "module": "libfoo.dylib"},
                                        {"name": "f [+0x8000]", "module": "libfoo.dylib"},
                                        {"name": "0x999000", "module": "?"}])
        self.assertEqual(cp["nodes"]["frame"], [-1, 0, 1, 2])

    def test_targets_in_one_function_share_one_frame(self):
        # A call into the middle of g (a stub after g, named g by drsyms) is g's code in the
        # per-function counts, so its frame is g too.
        rows = [bb(0x104000, self.MODULE, 0x4000, "g", 0, 4),
                bb(0x104194, self.MODULE, 0x4194, "g", 0x194, 4, ninstr=3)]
        frames = [{"name": "g", "module": "libfoo.dylib"}, {"name": "g", "module": "libfoo.dylib"}]
        with tempfile.TemporaryDirectory() as directory:
            _, cp = self.convert(directory, rows, frames, [0x104000, 0x104194], [-1, 0, 1])
        self.assertEqual(cp["frames"], [{"name": "g", "module": "libfoo.dylib"}])
        self.assertEqual(cp["nodes"]["frame"], [-1, 0, 0])


    def test_calls_into_stubs_are_named_after_the_stub_target(self):
        rows = [bb(0x104000, self.MODULE, 0x4000, "g", 0, 4),
                bb(0x104194, self.MODULE, 0x4194, "g", 0x194, 4, ninstr=3)]
        frames = [{"name": "g", "module": "libfoo.dylib"}, {"name": "g", "module": "libfoo.dylib"}]
        with tempfile.TemporaryDirectory() as directory:
            block_functions = {}
            dynamorio.cpu_events(cpu_trace(directory, rows), TOOL, {}, block_functions)
            out = Path(directory) / "callpaths.json"
            dynamorio.name_callpaths(self.client_file(directory, frames, [0x104000, 0x104194], [-1, 0, 1]),
                                     block_functions, out, stubs={0x104194: "printf (stub)"})
            cp = load_callpaths(out)
        self.assertEqual(cp["frames"], [{"name": "g", "module": "libfoo.dylib"},
                                        {"name": "printf (stub)", "module": "libfoo.dylib"}])

    @unittest.skipUnless(W1.is_file(), "workloads/bin/w1_scalar is not built in this tree")
    def test_stub_names_come_from_the_binarys_indirect_symbols(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "dbtprof.big.log"
            log.write_text(f"start,pid=1\nmodule,load,0x100ca0000,0x100cac000,w1_scalar,{W1}\n"
                           "module,load,0x200000000,0x200004000,libgone.dylib,/nonexistent/libgone.dylib\n")
            names = dynamorio.stub_names(log, [0x100ca0744, 0x100ca0750, 0x100ca075c, 0x100ca0460, 0x200000010])
        self.assertEqual(names, {0x100ca0744: "free (stub)", 0x100ca0750: "malloc (stub)",
                                 0x100ca075c: "printf (stub)"})


class ClientBuild(unittest.TestCase):
    def test_client_older_than_a_source_is_stale(self):
        with tempfile.TemporaryDirectory() as directory:
            sources = Path(directory) / "clients"
            sources.mkdir()
            source = sources / "dbtprof.c"
            source.write_text("x")
            client = Path(directory) / "libdbtprof.dylib"
            self.assertTrue(dynamorio.client_is_stale(client, sources))
            client.write_text("y")
            past = time.time() - 60
            os.utime(source, (past, past))
            self.assertFalse(dynamorio.client_is_stale(client, sources))
            (sources / "dbtprof_analysis.h").write_text("z")
            self.assertTrue(dynamorio.client_is_stale(client, sources))


if __name__ == "__main__":
    unittest.main()
