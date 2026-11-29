# SPDX-License-Identifier: MIT
"""Check one fixture count run against the hand-computed assembly oracle."""
import argparse
import json
from pathlib import Path

from dbtp.counts import check, require, summarize

ORACLE = Path(__file__).with_name("fixtures") / "count_profile_expected.json"


def fixture_rows(profile):
    expected = json.loads(ORACLE.read_text())
    main = next(m for m in profile["modules"] if m["path"] == profile["run"]["argv"][0])
    functions = {f["name"].removeprefix("_"): f for f in main["functions"]}
    result = {}
    for name, executions in expected.items():
        function = functions[name]
        rows = [row for row in profile["instructions"] if row["module"] == main["id"]
                and function["start"] <= row["offset"] < function["end"]]
        require([(row["offset"] - function["start"], row["executions"]) for row in rows]
                == [(4 * i, count) for i, count in enumerate(executions)], f"Oracle differs in {name}")
        result[name] = rows
    return result


def check_fixture(profile):
    scoped = fixture_rows(check(profile))
    summary = summarize(row for rows in scoped.values() for row in rows)
    require(summary["mix"] == {
        "integer_alu": 309, "fp_convert_move": 2, "simd_move": 1, "load": 34,
        "store": 18, "fp_scalar": 16, "fp_vector": 16, "branch_conditional": 149,
        "branch_unconditional": 3, "prefetch": 1, "branch_return": 5, "atomic": 1,
    }, "Oracle instruction mix differs")
    zero_bytes = profile["coverage"]["zero_block_bytes"]
    require(summary["totals"] == {
        "loads": 2 * 16 + 3, "stores": 16 + 3,
        "bytes_read": 16 * (16 + 32) + 4 + 8 + 8,
        "bytes_written": 16 * 16 + zero_bytes,
        "flops": 16 * (1 + 4 * 2),
    }, "Oracle FLOPs or byte counts differ")
    require(summary["flops_by_precision"] == {"fp32": 144}, "Oracle FP32 FLOPs differ")
    require(summary["additional_upper_bounds"] == {"bytes_written": 8 + 8},
            "Oracle conditional store bound differs")
    require(not summary["unquantified_instructions"], "Unquantified metrics within the oracle")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", nargs="+", type=Path)
    for path in parser.parse_args().counts:
        summary = check_fixture(json.loads(path.read_text()))
        print(f"{path.parent.name}: 40 instruction offsets matched, {summary['instructions']} dynamic instructions")
        print(json.dumps(summary, sort_keys=True))
