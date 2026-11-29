# SPDX-License-Identifier: MIT
"""Validate and aggregate AArch64 block counts without timing fields."""
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
import re
from uuid import UUID

from . import count_aarch64 as arm

BLOCKS = "dbtp.blocks/1"
SCHEMA = "dbtp.counts/1"
TIMING = "dbtp.timing/1"
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
ADDITIVE = ("loads", "stores", "bytes_read", "bytes_written", "flops", "lane_ops")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def uint(value):
    return type(value) is int and value >= 0


def module_key(module):
    return (module["path"], str(UUID(module["uuid"])),
            str(UUID(module["cache_uuid"])) if "cache_uuid" in module else "", module.get("os_build", ""))


def block_hash(instructions):
    return sha256(b"".join(int(row["encoding"], 16).to_bytes(4, "little")
                           for row in instructions)).hexdigest()


def validate_blocks(source):
    require(source["schema"] == BLOCKS, "Expected " + BLOCKS)
    modules = source["modules"]
    coverage = source["coverage"]
    require(bool(modules), "Collector produced no module inventory")
    require(all(isinstance(m["id"], str) and m["id"] and isinstance(m["path"], str) and m["path"]
                and (("cache_uuid" in m) == ("os_build" in m)) for m in modules), "Invalid module identity")
    module_ids = {m["id"] for m in modules}
    require(len(module_ids) == len(modules), "Duplicate module IDs")
    require(len({module_key(m) for m in modules}) == len(modules), "Duplicate module identity")
    require(isinstance(coverage["threads"], list) and all(uint(t) for t in coverage["threads"])
            and len(set(coverage["threads"])) == len(coverage["threads"]), "Invalid coverage threads")
    require(isinstance(coverage["excluded_modules"], list)
            and all(isinstance(m, str) and m for m in coverage["excluded_modules"]),
            "Invalid excluded-module list")
    skipped = coverage.get("skipped_instruction_executions", {})
    require(isinstance(skipped, dict)
            and all(path in coverage["excluded_modules"] and uint(value) for path, value in skipped.items()),
            "Invalid skipped-instruction counts")
    require(isinstance(coverage["start"], str) and coverage["start"], "Missing count start point")
    for field in ("signals", "faults"):
        require(coverage[field] is None or uint(coverage[field]), f"Invalid {field} count")
    for field in ("sve_vl_bytes", "sme_svl_bytes"):
        if field in coverage:
            require(uint(coverage[field]) and 16 <= coverage[field] <= 256
                    and coverage[field] % 16 == 0, f"Invalid {field}")
    if "zero_block_bytes" in coverage:
        size = coverage["zero_block_bytes"]
        require(uint(size) and 4 <= size <= 2048 and size & (size - 1) == 0, "Invalid DC ZVA block size")
    require(bool(source["blocks"]), "Collector produced no blocks")
    for block in source["blocks"]:
        insns = block["instructions"]
        require(block["module"] in module_ids and uint(block["offset"])
                and block["offset"] % 4 == 0 and uint(block["executions"]), "Invalid block identity or count")
        require(bool(insns) and block["size"] == len(insns) * 4
                and insns[0]["offset"] == block["offset"], "Invalid block entry or size")
        for insn in insns:
            require(uint(insn["offset"]) and insn["offset"] % 4 == 0 and isinstance(insn["encoding"], str)
                    and arm.WORD.fullmatch(insn["encoding"]), "Invalid instruction offset or encoding")
        for metric, value in block.get("metrics", {}).items():
            require(isinstance(metric, str) and uint(value), "Invalid collector metric")
    for module in modules:
        previous_end = 0
        require(module.get("role", "application") in {"application", "tool"}, "Invalid module kind")
        for function in module.get("functions", []):
            start, end = function["start"], function["end"]
            require(uint(start) and uint(end) and previous_end <= start < end
                    and isinstance(function["name"], str) and function["name"], "Invalid function range")
            previous_end = end
    return source


def hot_blocks(rows, leaders, modules):
    by_module = defaultdict(list)
    for row in rows:
        by_module[row["module"]].append(row)
    result = []
    for module, instructions in by_module.items():
        previous = None
        for row in sorted(instructions, key=lambda row: (row["offset"], row["encoding"])):
            if (previous is None or row["offset"] != previous["offset"] + 4
                    or row["offset"] in leaders[module]
                    or row["executions"] != previous["executions"]
                    or previous["primary"].startswith("branch_")):
                result.append({"module": module, "offset": row["offset"],
                               "executions": row["executions"], "instructions": []})
            result[-1]["instructions"].append(row)
            previous = row
    for block in result:
        block["dynamic_instructions"] = block["executions"] * len(block["instructions"])
    result.sort(key=lambda b: (-b["dynamic_instructions"], module_key(modules[b["module"]]), b["offset"]))
    total = sum(b["dynamic_instructions"] for b in result)
    cumulative = cut = 0
    for rank, block in enumerate(result, 1):
        cumulative += block["dynamic_instructions"]
        block["cumulative_instructions"] = cumulative
        if cut == 0 and 2 * cumulative >= total:
            cut = rank
    return result, cut


def summarize(rows):
    mix, totals, flops, uncertain, bounds = (Counter() for _ in range(5))
    for row in rows:
        n = row["executions"]
        mix[row["primary"]] += n
        for metric in ADDITIVE:
            value = row[metric]
            if value is None:
                uncertain[metric] += n
            elif value:
                # Conditional stores and scalable arithmetic/traffic are upper bounds.
                if row["bound"] and (metric == "bytes_written"
                                     or row["primary"] in {"load", "sve_sme"} and metric in {"bytes_read", "flops"}):
                    bounds[metric] += n * value
                else:
                    totals[metric] += n * value
                if metric == "flops" and not row["bound"]:
                    flops[row["precision"] or "unknown"] += n * value
    return {"instructions": sum(mix.values()), "mix": dict(mix), "totals": dict(totals),
            "flops_by_precision": dict(flops), "additional_upper_bounds": dict(bounds),
            "unquantified_instructions": dict(uncertain)}


def normalize(source, run):
    validate_blocks(source)
    modules = {m["id"]: m for m in source["modules"]}
    coverage = source["coverage"]
    options = {key: coverage[key] for key in ("zero_block_bytes", "sve_vl_bytes", "sme_svl_bytes")
               if key in coverage}
    version, decoded = arm.decode_words(i["encoding"] for block in source["blocks"] for i in block["instructions"])
    classes = {word: asdict(arm.classify(text, **options)) for word, text in decoded.items()}
    rows, leaders, variants, blocks, mismatches = {}, defaultdict(set), defaultdict(set), {}, []
    cross_checked = 0
    incomparable = Counter()
    for block in source["blocks"]:
        n, module = block["executions"], block["module"]
        digest = block_hash(block["instructions"])
        key = (module, block["offset"], digest)
        raw = [{field: i[field] for field in ("offset", "encoding")} for i in block["instructions"]]
        if key in blocks:
            require(blocks[key]["instructions"] == raw, "Repeated block identity has conflicting instruction offsets")
            blocks[key]["executions"] += n
        else:
            blocks[key] = dict(module=module, offset=block["offset"], size=block["size"],
                               encoding_sha256=digest, executions=n, instructions=raw)
        if not n or modules[module].get("role") == "tool":
            continue
        leaders[module].add(block["offset"])
        for insn in raw:
            offset, word = insn["offset"], insn["encoding"]
            if (target := arm.direct_target(word, offset)) is not None:
                leaders[module].add(target)
            variants[(module, offset)].add(word)
            row = rows.setdefault((module, offset, word),
                                  dict(module=module, offset=offset, encoding=word, executions=0,
                                       assembly=decoded[word], **classes[word]))
            row["executions"] += n
        for metric, reported in block.get("metrics", {}).items():
            if metric not in ADDITIVE:
                continue
            values = [classes[i["encoding"]][metric] for i in raw]
            if any(value is None for value in values):
                incomparable[metric + ": unknown width"] += 1
                continue
            if (metric == "bytes_written" and run["tool"] == "dynamorio"
                    and any(decoded[i["encoding"]].startswith("dc zva,") for i in raw)):
                incomparable["bytes_written: legacy DynamoRIO DC ZVA counts an operand, not a zero block"] += 1
                continue
            cross_checked += 1
            if reported != (expected := sum(values)):
                mismatches.append(dict(module=module, offset=block["offset"], metric=metric,
                                       collector=reported, canonical=expected))
    require(bool(rows), "Collector recorded no executed instructions")
    order = lambda key: (module_key(modules[key[0]]), *key[1:])
    instructions = [rows[key] for key in sorted(rows, key=order)]
    hot, cut = hot_blocks(instructions, leaders, modules)
    return dict(schema=SCHEMA, run=run, modules=source["modules"], coverage=coverage,
                classifier=dict(version=arm.VERSION, llvm_version=version, sha256=arm.table_sha256()),
                blocks=[blocks[key] for key in sorted(blocks, key=order)], instructions=instructions,
                hot_blocks=hot, hot_50_count=cut, summary=summarize(instructions),
                encoding_conflicts=[dict(module=m, offset=o, encodings=sorted(words))
                                    for (m, o), words in sorted(variants.items()) if len(words) > 1],
                cross_check=dict(metrics_checked=cross_checked, incomparable=dict(incomparable), mismatches=mismatches))


def check(profile):
    require(profile["schema"] == SCHEMA, "Expected " + SCHEMA)
    validate_identity(profile["run"])
    classifier = profile["classifier"]
    require(bool(classifier["version"] and classifier["llvm_version"])
            and SHA256.fullmatch(classifier["sha256"]), "Missing classification provenance")
    validate_blocks(dict(schema=BLOCKS, **{k: profile[k] for k in ("modules", "coverage", "blocks")}))
    modules = {m["id"]: m for m in profile["modules"]}
    expected = Counter()
    seen_blocks = set()
    for block in profile["blocks"]:
        require(block["encoding_sha256"] == block_hash(block["instructions"]), "Block encoding hash differs")
        key = (block["module"], block["offset"], block["encoding_sha256"])
        require(key not in seen_blocks, "Duplicate normalized block identity")
        seen_blocks.add(key)
        if block["executions"] and modules[block["module"]].get("role") != "tool":
            for i in block["instructions"]:
                expected[(block["module"], i["offset"], i["encoding"])] += block["executions"]
    rows = profile["instructions"]
    keys = [(i["module"], i["offset"], i["encoding"]) for i in rows]
    counts = {key: i["executions"] for key, i in zip(keys, rows)}
    require(len(keys) == len(counts) and counts == expected, "Instructions do not close against block counts")
    for row in rows:
        require(bool(row["primary"]) and all(row[k] is None or uint(row[k]) for k in ADDITIVE),
                "Invalid instruction classification")
    require(profile["summary"] == summarize(rows), "Instruction mix or totals do not close")
    leaders = defaultdict(set)
    for block in profile["blocks"]:
        if block["executions"]:
            leaders[block["module"]].add(block["offset"])
    for row in rows:
        if (target := arm.direct_target(row["encoding"], row["offset"])) is not None:
            leaders[row["module"]].add(target)
    hot, cut = hot_blocks(rows, leaders, modules)
    require(profile["hot_blocks"] == hot and profile["hot_50_count"] == cut, "Hot-block totals do not close")
    require(not profile["cross_check"]["mismatches"], "Collector classification differs from canonical classification")
    return profile


IDENTITY_FIELDS = ("workload", "spec_sha256", "binary_sha256", "argv", "cwd", "input_sha256s", "environment", "stdout_sha256")


def validate_identity(run):
    for key in ("id", "workload", "cwd"):
        require(isinstance(run[key], str) and run[key], f"Invalid {key}")
    require(isinstance(run["argv"], list) and bool(run["argv"]) and all(isinstance(arg, str) for arg in run["argv"]),
            "Invalid argv")
    for key in ("spec_sha256", "binary_sha256", "stdout_sha256"):
        require(isinstance(run[key], str) and SHA256.fullmatch(run[key]), f"Invalid {key}")
    for key in ("input_sha256s", "environment"):
        require(isinstance(run[key], dict)
                and all(isinstance(name, str) and isinstance(value, str) for name, value in run[key].items()),
                f"Invalid {key}")
    require(all(SHA256.fullmatch(value) for value in run["input_sha256s"].values()), "Invalid input_sha256s")


def same_inputs(left, right):
    validate_identity(left)
    validate_identity(right)
    for key in IDENTITY_FIELDS:
        require(left[key] == right[key], f"Run identity differs: {key}")


def counted_modules(profile):
    used = {i["module"] for i in profile["instructions"]}
    return {module_key(m) for m in profile["modules"] if m["id"] in used}


def join_timing(profile, timing):
    require(timing["schema"] == TIMING and timing["method"] == "native", "Expected uninstrumented native timing")
    require(profile["run"]["tool"] != "qemu", "Linux guest counts cannot join macOS timing")
    same_inputs(profile["run"], timing["run"])
    require(counted_modules(profile) == {module_key(m) for m in timing["modules"]},
            "Count and timing module identities differ")
    require(profile["run"]["id"] != timing["run"]["id"], "Count and timing run IDs must differ")
    require(bool(timing["samples_ns"]) and all(uint(t) for t in timing["samples_ns"]), "Invalid native timing samples")
    return {"count_run_id": profile["run"]["id"], "timing_run_id": timing["run"]["id"],
            "identity": "same program and inputs", "samples_ns": timing["samples_ns"]}


def repeatability(first, second):
    same_inputs(first["run"], second["run"])
    require(first["run"]["tool"] == second["run"]["tool"], "Repeatability requires the same collector")
    require(first["run"]["id"] != second["run"]["id"], "Repeatability requires two distinct runs")
    require(first["run"].get("collector_sha256") == second["run"].get("collector_sha256"),
            "Repeat collector binaries differ")
    for field in ("start", "excluded_modules"):
        require(first["coverage"][field] == second["coverage"][field], f"Repeat coverage differs: {field}")

    for field in ("version", "sha256", "llvm_version"):
        require(first["classifier"][field] == second["classifier"][field], f"Classifier differs: {field}")
    for field in ("sve_vl_bytes", "sme_svl_bytes", "zero_block_bytes"):
        require(first["coverage"].get(field) == second["coverage"].get(field), f"Count geometry differs: {field}")

    def function_counts(profile):
        own_paths = {profile["run"]["argv"][0], *profile["run"].get("workload_modules", [])}
        modules = {m["id"]: m for m in profile["modules"] if m["path"] in own_paths}
        keys = {i: module_key(m) for i, m in modules.items()}
        starts = {i: [f["start"] for f in m.get("functions", [])] for i, m in modules.items()}
        grouped = defaultdict(dict)
        for row in profile["instructions"]:
            module, offset = row["module"], row["offset"]
            if module not in modules:
                continue
            index = bisect_right(starts[module], offset) - 1
            ranges = modules[module].get("functions", [])
            function = ranges[index] if index >= 0 and offset < ranges[index]["end"] else None
            key = (keys[module], function["start"] if function else -1, function["name"] if function else "")
            grouped[key][(offset, row["encoding"])] = row["executions"]
        return grouped, {keys[i]: m.get("functions", []) for i, m in modules.items()}

    left, left_symbols = function_counts(first)
    right, right_symbols = function_counts(second)
    require(bool(left) and bool(right), "No executed workload instructions available for repeatability check")
    require(left_symbols == right_symbols, "Repeat workload module identities or function ranges differ")
    qualified = all(profile["coverage"][event] == 0 for profile in (first, second)
                    for event in ("signals", "faults"))
    result = []
    for key in sorted(left.keys() | right.keys()):
        a, b = left[key], right[key]
        changes = [dict(offset=offset, encoding=word, first=a.get((offset, word), 0),
                        second=b.get((offset, word), 0))
                   for offset, word in sorted(a.keys() | b.keys()) if a.get((offset, word), 0) != b.get((offset, word), 0)]
        totals = [sum(a.values()), sum(b.values())]
        status = "varies" if changes else "exact" if key[2] and qualified else "unverified"
        result.append(dict(module=list(key[0]), offset=key[1] if key[2] else None,
                           function=key[2] or None, status=status, minimum=min(totals), maximum=max(totals),
                           changed_instructions=changes))
    return result


def write(path, payload):
    path.write_text(json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
