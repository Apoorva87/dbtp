# SPDX-License-Identifier: MIT
"""Validate raw Frida counter output using the canonical framework decoder."""
import json
from pathlib import Path
import sys

from dbtp.counts import check, normalize, validate_blocks


def verify(path):
    raw = validate_blocks(json.loads(path.read_bytes()))
    assert raw["coverage"]["threads"] == [123]
    assert raw["coverage"]["start"] == "main_entry" and raw["coverage"]["end"] == "atexit"
    assert raw["coverage"]["excluded_instruction_executions"] is None
    assert '/tmp/tab\tquote".dylib' in raw["coverage"]["excluded_modules"]
    assert [
        (b["offset"], b["size"], b["executions"], b["instructions"][0]["encoding"]) for b in raw["blocks"]
    ] == [
        (0x100, 8, 2, "d503201f"), (0x104, 4, 1, "d65f03c0"), (0x100, 8, 1, "aa0003e0")
    ]
    run = dict(id="host-fixture", tool="frida", workload="synthetic", argv=["/tmp/synthetic"], cwd="/tmp",
               spec_sha256="1" * 64, binary_sha256="2" * 64, stdout_sha256="3" * 64,
               input_sha256s={}, environment={}, workload_modules=[])
    profile = check(normalize(raw, run))
    assert profile["summary"]["instructions"] == 7
    assert {(i["offset"], i["encoding"]): i["executions"] for i in profile["instructions"]} == {
        (0x100, "d503201f"): 2, (0x100, "aa0003e0"): 1, (0x104, "d65f03c0"): 4
    }
    print("Host fixture passed: entry gate, shared retranslation counter, overlap, encoding variants, "
          "one-shot seal, skipped dead translations, schema and 7-instruction closure.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
