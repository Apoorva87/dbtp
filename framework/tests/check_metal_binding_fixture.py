# SPDX-License-Identifier: MIT
"""Run the Metal binding fixture against a specified Frida dylib."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

FRAMEWORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRAMEWORK))

from dbtp.gpu.reflection import capture_incomplete, reflected_capture
from dbtp.gpu.replay import digest_file


def project(capture):
    names = {kernel["pipeline_id"]: kernel["function"] for kernel in capture["kernels"]}
    aliases = {}
    dispatches = []
    for dispatch in capture.get("sequence", []):
        if dispatch["kind"] != "dispatch":
            raise ValueError(f"Unexpected fixture event {dispatch['kind']}")
        buffers = []
        for slot in sorted(dispatch.get("buffers", []), key=lambda value: value["index"]):
            alias = aliases.setdefault(slot["id"], len(aliases))
            buffers.append([slot["index"], alias, slot.get("buffer_length", slot.get("length")), slot["offset"]])
        constants = [{k: slot[k] for k in ("index", "length", "hex")}
                     for slot in sorted(dispatch.get("constants", []), key=lambda value: value["index"])]
        dispatches.append(dict(function=names[dispatch["pipeline_id"]], cb=dispatch["cb"],
                               grid=dispatch["grid"],
                               group=dispatch["group"], dispatch_kind=dispatch["dispatch_kind"],
                               buffers=buffers, constants=constants))
    return dispatches


def capture_fixture(command, hook, output, *, mode=None):
    probe, reset = mode == "probe", mode == "reset"
    output.mkdir()
    raw = output / "capture.json"
    env = {key: value for key, value in os.environ.items() if not key.startswith(("DYLD_", "FPROF_"))}
    run_id = uuid4().hex
    profile_env = {**env, "DYLD_INSERT_LIBRARIES": str(hook), "FPROF_MODE": "metal2",
                   "FPROF_OUT": str(output / "hook.log"), "FPROF_CAPTURE_JSON": str(raw),
                   "FPROF_SEQUENCE_ROUNDS": "4", "FPROF_WORKLOAD": "metal_binding_fixture",
                   "FPROF_RUN_ID": run_id}
    if mode:
        command = [*command, mode]
    baseline = subprocess.run(command, env=env, capture_output=True, timeout=30)
    (output / "baseline-stdout.txt").write_bytes(baseline.stdout)
    (output / "baseline-stderr.txt").write_bytes(baseline.stderr)
    baseline.check_returncode()
    profile = subprocess.run(command, env=profile_env, capture_output=True, timeout=30)
    (output / "stdout.txt").write_bytes(profile.stdout)
    (output / "stderr.txt").write_bytes(profile.stderr)
    profile.check_returncode()
    result = b"15 31 70 1351 361 2351 16704 71 72 73 " + (b"22\n" if probe else b"0\n")
    if reset:
        result = b"79\n"
    if baseline.stdout != profile.stdout or profile.stdout != result:
        raise SystemExit("Fixture output identity failed")
    if not reset and any(b"fixture constants object address reused: yes" not in run.stderr.splitlines()
           for run in (baseline, profile)):
        raise SystemExit("Constants object address reuse was not observed")
    capture = json.loads(raw.read_text())
    if capture.get("run_id") != run_id:
        raise SystemExit("Fixture capture has a missing or incorrect run nonce")
    return raw, capture


def verify_launch_counts(capture, *, probe=False):
    kernels = {}
    counts = Counter()
    for row in capture["kernels"]:
        key = row["pipeline_id"]
        if not key:
            raise SystemExit("Fixture kernel record has an empty pipeline ID")
        previous = kernels.setdefault(key, row)
        if (previous["function"], previous.get("function_constants")) != (
            row["function"], row.get("function_constants")
        ):
            raise SystemExit(f"Conflicting fixture metadata for pipeline {key}")
        if row["launches"]:
            counts[key] += row["launches"]
    dispatches = capture["sequence"]
    keys = [row["pipeline_id"] for row in dispatches]
    expected_buffers = {0: 9 if probe else 8, 1: 1, 2: 1}
    recorded_buffers = {cb["seq"]: cb["launches"] for cb in capture["command_buffers"]}
    if Counter(row["cb"] for row in dispatches) != expected_buffers or recorded_buffers != expected_buffers:
        raise SystemExit("Fixture command-buffer counts differ from their ordered dispatches")
    if Counter(keys) != counts or len(set(keys)) != len(keys):
        raise SystemExit("Expected distinct fixture pipelines with one launch each, including the released pipeline")
    return [kernels[key] for key in keys]


def verify_provenance(kernels, library):
    indexed = [{"index": 0, "type": 33, "hex": "32000000"},
               {"index": 1, "type": 53, "hex": "01"}]
    named = [{"index": 1, "type": 53, "hex": "00"},
             {"name": "specialization", "type": 33, "hex": "3c000000"}]
    for kernel, expected in zip(kernels[3:6], [indexed, named, indexed], strict=True):
        if kernel.get("function_constants") != expected:
            raise SystemExit(f"{kernel['function']} constants {kernel.get('function_constants')!r} differ from {expected!r}")
    expected_fresh = [{"index": 0, "type": 33, "hex": "49000000"}]
    fresh = kernels[7].get("function_constants")
    if fresh != expected_fresh:
        raise SystemExit(f"Fresh constants object inherited a binding: {fresh!r}")
    kernel = kernels[6]
    if kernel.get("function_constants"):
        raise SystemExit("Unspecialized metallib function inherited constants")
    if (Path(kernel.get("library_path") or "").resolve() != library or
            kernel.get("library_sha256") != digest_file(library)):
        raise SystemExit("Fixture Metal library provenance differs from the input library")


def verify_reset_case(raw, capture, output):
    rows = capture.get("kernels", [])
    expected = [{"index": 0, "type": 33, "hex": "4f000000"}]
    if len(rows) != 1 or rows[0]["function"] != "fixture_constants_fresh":
        raise SystemExit("Expected one pipeline after resetting the Metal function constants")
    if rows[0].get("function_constants") != expected:
        raise SystemExit(f"Reset left captured constants {rows[0].get('function_constants')!r}, expected {expected!r}")
    if capture_incomplete(capture) or capture.get("sequence_capped") is not False:
        raise SystemExit("Reset capture is incomplete")
    if (rows[0]["launches"], len(capture["sequence"]),
            sum(cb["launches"] for cb in capture["command_buffers"])) != (1, 1, 1):
        raise SystemExit("Reset capture launch counts do not close")
    expected_launch = {"function": "fixture_constants_fresh", "cb": 0, "grid": [1, 1, 1],
                       "group": [1, 1, 1], "dispatch_kind": "threads",
                       "buffers": [[0, 0, 64, 0]], "constants": []}
    if project(reflected_capture(raw, output)) != [expected_launch]:
        raise SystemExit("Reset capture failed offline reflection or dispatch validation")
    print(f"PASS: reset followed by a setter preserved one UInt. Reset capture SHA-256 {digest_file(raw)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dylib", type=Path)
    parser.add_argument("library", type=Path, help="The installed mlx.metallib containing s_copybfloat16bfloat16")
    parser.add_argument("output", type=Path, help="A fresh directory for the fixture and evidence")
    parser.add_argument("--reset", action="store_true", help="Also test a setter after resetting the values object")
    parser.add_argument("--file", action="store_true", help="Also test loading the metallib by filesystem path")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fixtures = Path(__file__).with_name("fixtures")
    source = fixtures / "metal-binding-kernels.metal"
    expected = json.loads((fixtures / "metal-binding-expected.json").read_text())
    hook = output / "hook.dylib"
    shutil.copy2(args.dylib, hook)
    executable = output / "fixture"
    with (output / "compile.log").open("w") as log:
        subprocess.run(["/usr/bin/xcrun", "clang", "-O2", "-fobjc-arc", "-framework", "Foundation",
                        "-framework", "Metal", str(fixtures / "metal-binding-fixture.m"), "-o", str(executable)],
                       check=True, timeout=60, stdout=log, stderr=log)
    library = args.library.resolve()
    command = [str(executable), str(source), str(library)]
    raw, capture = capture_fixture(command, hook, output / "complete")
    if capture.get("schema") != "dbtp.capture/2" or capture.get("sequence_capped") is not False:
        raise SystemExit("Expected a complete version-2 launch sequence")
    if capture.get("incomplete") is not False or capture_incomplete(capture):
        raise SystemExit("Clean fixture was marked incomplete")
    verify_provenance(verify_launch_counts(capture), library)
    data = reflected_capture(raw, output / "reflection")
    result = project(data)
    (output / "actual.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if result != expected:
        raise SystemExit(f"Filtered capture differs from {fixtures / 'metal-binding-expected.json'}")
    _, incomplete = capture_fixture(command, hook, output / "incomplete", mode="probe")
    setters = incomplete.get("unhooked_calls", {})
    if setters.get("setThreadgroupMemoryLength_atIndex") != 1 or incomplete.get("incomplete") is not True:
        raise SystemExit("Untracked threadgroup binding did not mark the capture incomplete")
    verify_launch_counts(incomplete, probe=True)
    print("PASS: ten exact filtered dispatches, typed constants, constants address reuse, pipeline lifetime, metallib and incomplete-capture probe")
    for mode in ("complete", "incomplete"):
        lines = (output / mode / "stderr.txt").read_text().splitlines()
        for line in lines:
            if line.startswith(("fixture pipeline address reused:", "fixture constants object address reused:")):
                print(f"{mode}: {line}")
    print(f"Hook SHA-256 {digest_file(hook)}")
    print(f"Capture SHA-256 {digest_file(raw)}")
    if args.reset:
        reset_raw, reset_capture = capture_fixture(command, hook, output / "reset", mode="reset")
        verify_reset_case(reset_raw, reset_capture, output / "reset-reflection")
    if args.file:
        file_raw, file_capture = capture_fixture(command, hook, output / "file", mode="file")
        if capture_incomplete(file_capture) or file_capture.get("sequence_capped") is not False:
            raise SystemExit("File constructor capture is incomplete")
        verify_provenance(verify_launch_counts(file_capture), library)
        file_data = reflected_capture(file_raw, output / "file-reflection")
        if project(file_data) != expected:
            raise SystemExit("File constructor capture differs from the URL fixture")
        print(f"PASS: library loaded by filename preserved provenance. File capture SHA-256 {digest_file(file_raw)}")


if __name__ == "__main__":
    main()
