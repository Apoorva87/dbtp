# SPDX-License-Identifier: MIT
"""Import accepted w7 decode dispatches and replay durations into a local run."""
import argparse
import json
from pathlib import Path
import re

from dbtp.cli import write
from dbtp.run import ROOT
from dbtp.trace import validate

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    args = parser.parse_args()
    replay = json.loads(args.replay.read_text())
    caller = ROOT / "tensorfold/src/zig/src/families/qwen3_5/backend.zig"
    caller_lines = caller.read_text().splitlines()
    verify_start = next(i for i, line in enumerate(caller_lines) if "fn verifyFn(" in line)
    verify_line = next(i + 1 for i in range(verify_start, len(caller_lines))
                       if "try fwd.run(" in caller_lines[i])
    by_shape = {(c["name"], tuple(c["grid"]), tuple(c["group"])): (c, round(r["stage_median_s"] * 1e9))
                for c, r in zip(replay["cases"], replay["results"]) if c["phase"] == "decode"}
    slices, flows = [], []
    cursor = count = 0
    for line in args.log.open():
        match = re.match(r"dispatch#\d+ dispatchThreads kernel=(\S+) threads=\(([^)]*)\) threadsPerThreadgroup=\(([^)]*)\)", line)
        if not match or ".verifyFn" not in line:
            continue
        name = match[1]
        grid, group = [tuple(map(int, match[i].split(","))) for i in (2, 3)]
        case, dur = by_shape[name, grid, group]
        round_number = count // 357 + 1
        source = ROOT / case["source"]
        contents = source.read_text().splitlines()
        source_line = next((i for i, line in enumerate(contents, 1) if name + "(" in line), 1)
        anchor = len(slices)
        common = dict(start_ns=cursor, time_source="estimated_placement")
        call_site = {"file": str(caller), "line": verify_line}
        slices.append(dict(id=anchor, track="cpu:launch", kind="cpu_function", name="verifyFn",
                           dur_ns=0, source=call_site, args={"round": round_number}, **common))
        slices.append(dict(id=anchor+1, track="gpu:q0", kind="gpu_kernel", name=name,
                           source={"file": str(source), "line": source_line}, call_site=call_site, dur_ns=dur,
                           args={"grid": grid, "group": group, "phase": "decode",
                                 "round": round_number, "replay_ns": dur}, **common))
        flows.append({"from": anchor, "to": anchor+1, "kind": "launch"})
        count += 1
        cursor += dur
    if count != 235 * 357:
        raise ValueError(f"Expected 235 × 357 decode launches, found {count}")
    args.output.mkdir(parents=True, exist_ok=True)
    version = {"schema": "dbtp.trace/1", "run": {"workload": "w7_qwen2b", "tool": "frida", "manifest": "manifest.json"},
               "tracks": [{"id": "cpu:launch", "kind": "cpu_thread"}, {"id": "gpu:q0", "kind": "gpu_queue"}],
               "slices": slices, "flows": flows, "aggregates": []}
    from hashlib import sha256
    from sys import argv
    logs = ROOT / "tensorfold/logs/w7"
    identity = {arm: [json.loads((logs / f"{name}-{i}.json").read_text())["tensorfold"]["token_ids"]
                      for i in range(1, 6)] for arm, name in (("baseline", "baseline"), ("profiled", "metal"))}
    write(args.output / "trace.json", validate(version))
    write(args.output / "manifest.json", {"identity": identity, "spec": {"model": "qwen35"}, "commands": [["env", "PYTHONPATH=framework", "python3.11", "-m", "dbtp.import_w7_v1", *argv[1:]]],
          "hashes": {str(p): sha256(p.read_bytes()).hexdigest() for p in (args.log, args.replay)},
          "peaks": {"GB/s": 450.4, "GFLOP/s": 13310}, "note": "Archived Frida v1 decode only. The timeline places launches using isolated replay durations. CPU anchors show association only."})

if __name__ == "__main__":
    main()
