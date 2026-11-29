# SPDX-License-Identifier: MIT
"""Join archived w7 replay evidence to a reflected capture without borrowing unknown timings."""
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from html import unescape
import argparse
import json
from pathlib import Path
import re
from statistics import median
import struct

from .gpu.model import load_model
from .gpu.reflection import apply_reflection
from .graph import capture_edges, read_frida_rounds, source_access
from .metal import case_key

FIELDS = ("function", "shader_sha256", "dispatch_kind", "grid", "group", "rows",
          "function_constants", "runtime_dimensions", "inline_bytes", "device_control_bytes")
UNKNOWN_LIMIT = 0.05
CORE_FILES = ("raw/capture.json", "reflection.json", "w7-residual.json")


def compare_signatures(captured, replay):
    missing, mismatch = [], []
    for field in FIELDS:
        left, right = captured.get(field), replay.get(field)
        if left is None or right is None or (
            field == "device_control_bytes" and any(v is None for v in left.values())
        ):
            missing.append(field)
        elif left != right:
            mismatch.append(field)
    return {"status": "mismatch" if mismatch else "unavailable" if missing else "matched",
            "missing": missing, "different": mismatch}


def kernel_budget(time_ns, flops, read_bytes, write_bytes, compute_gflops, copy_gbs):
    """Compute a conditional roofline model using decimal giga units and nanoseconds."""
    compute = flops / compute_gflops if flops is not None and compute_gflops else None
    bandwidth = (read_bytes + write_bytes) / copy_gbs if None not in (read_bytes, write_bytes) and copy_gbs else None
    floors = [n for n in (compute, bandwidth) if n is not None]
    above = [name for name, floor in (("compute", compute), ("copy", bandwidth))
             if time_ns is not None and floor is not None and floor > time_ns]
    floor = max(floors, default=None)
    residual = (time_ns - floor if time_ns is not None and floor is not None
                and (above or len(floors) == 2) else None)
    if time_ns is None:
        status = "missing_duration"
    elif above:
        status = "negative_residual"
    elif len(floors) < 2:
        status = "missing_compatible_reference_or_work"
    else:
        status = "modeled"
    limiter = "unknown"
    if status == "modeled":
        limiter = ("unexplained" if floor < time_ns * 0.5 else
                   "compute" if compute >= bandwidth else "bandwidth")
    return dict(time_ns=time_ns, compute_floor_ns=compute, copy_floor_ns=bandwidth, status=status,
                residual_ns=residual, above_reference=above, limiter=limiter,
                logical_gflops=flops / time_ns if time_ns and flops is not None else None,
                footprint_gbs=(read_bytes + write_bytes) / time_ns
                if time_ns and None not in (read_bytes, write_bytes) else None,
                headroom=time_ns / floor if status == "modeled" and floor else None)


def projection(rows, compute_factor=1, bandwidth_factor=1):
    if min(compute_factor, bandwidth_factor) <= 0:
        raise ValueError("Reference multipliers must be positive")
    if any(row["time_ns"] is None for row in rows):
        return None
    return sum(
        max(row["compute_floor_ns"] / compute_factor, row["copy_floor_ns"] / bandwidth_factor)
        + row["residual_ns"] if row["status"] == "modeled" else row["time_ns"]
        for row in rows
    )


def step_budget(rows):
    known = sum(row["time_ns"] or 0 for row in rows)
    unknown = sum(row["time_ns"] or 0 for row in rows if row["status"] != "modeled")
    share = unknown / known if known else None
    elapsed = Counter()
    for row in rows:
        elapsed[row["limiter"]] += row["time_ns"] or 0
    return dict(known_elapsed_ns=known, unknown_model_elapsed_ns=unknown,
                elapsed_by_hypothesis_ns=dict(elapsed),
                missing_duration_count=sum(row["time_ns"] is None for row in rows),
                unknown_share_of_known_elapsed=share,
                baseline_ns=projection(rows), recommendations_available=bool(
                    known and share <= UNKNOWN_LIMIT and all(row["time_ns"] is not None for row in rows)))


def graph_metrics(durations, exact_edges):
    """Depth and dependency span in dispatch order, using only exact edges."""
    before = defaultdict(set)
    for source, target in exact_edges:
        if not 0 <= source < target < len(durations):
            raise ValueError("Dependency must follow dispatch order")
        before[target].add(source)
    depth, end, parent = [], [], []
    complete = all(t is not None for t in durations)
    for index, duration in enumerate(durations):
        ancestors = before[index]
        depth.append(max((depth[p] + 1 for p in ancestors), default=0))
        if complete:
            previous = max(sorted(ancestors), key=end.__getitem__, default=None)
            parent.append(previous)
            end.append(duration + (end[previous] if previous is not None else 0))
    path = []
    last = max(range(len(end)), key=end.__getitem__, default=None)
    span = end[last] if last is not None else None
    while last is not None:
        path.append(last)
        last = parent[last]
    work = sum(durations) if complete else None
    return dict(depth=depth, level_width=dict(Counter(depth)), ready_concurrency=None,
                work_ns=work, span_lower_bound_ns=span, critical_path=path[::-1],
                optimistic_work_span=work / span if span else None)


def interval_union(intervals, start, end):
    """Measure duty over a fixed window and count intervals overlapping earlier ones."""
    if end <= start:
        raise ValueError("Observation window must be positive")
    blocks = sorted((max(a, start), min(b, end)) for a, b in intervals if a < end and b > start)
    if any(b <= a for a, b in blocks):
        raise ValueError("Invalid GPU interval")
    busy = overlaps = 0
    previous_end = start
    for a, b in blocks:
        overlaps += a < previous_end
        busy += max(0, b - max(a, previous_end))
        previous_end = max(previous_end, b)
    return dict(start_ns=start, end_ns=end, window_ns=end-start, busy_union_ns=busy,
                overlaps=overlaps, intervals=len(blocks), duty=busy / (end-start))


def timing_intervals(buffers):
    values = [(cb["seq"], Decimal(str(cb["gpu_start_s"])), Decimal(str(cb["gpu_end_s"])))
              for cb in buffers if cb.get("gpu_start_s") is not None and cb.get("gpu_end_s") is not None
              and 0 < cb["gpu_start_s"] < cb["gpu_end_s"]]
    if not values:
        return {}, {"duty": None, "excluded": [cb["seq"] for cb in buffers]}
    origin = min(a for _, a, _ in values)
    intervals = {cb: (round((a-origin)*10**9), round((b-origin)*10**9)) for cb, a, b in values}
    coverage = interval_union(intervals.values(), 0, max(b for _, b in intervals.values()))
    coverage.update(excluded=[cb["seq"] for cb in buffers if cb["seq"] not in intervals],
                    med_buffer_ns=median(b-a for a,b in intervals.values()),
                    clock="GPU command-buffer timestamps within the clean instrumented capture "
                          "relative to first valid GPU start; CPU alignment unavailable")
    return intervals, coverage


def decode_words(encoded, count):
    if encoded is None or len(encoded) != 8 * count:
        return None
    return struct.unpack("<" + "i" * count, bytes.fromhex(encoded))


def runtime_dimensions(key, grid, inline):
    """Read shape-sensitive controls from verified Qwen shaders, preserving all inline bytes."""
    if key is None:
        return None
    slots = {"gdn_chain": (6, ("rows", "save_all")),
             "attn_partial": (4, ("past_tokens", "rows", "cache_capacity", "chunk_count",
                                  "mask_depth", "query_stride", "query_offset", "reserved")),
             "attn_merge": (3, ("past_tokens", "rows", "cache_capacity", "chunk_count",
                                "mask_depth", "query_stride", "query_offset", "reserved")),
             "head_norm": (3, ("rows", "heads", "row_stride", "head_stride")),
             "queries": (2, ("past_tokens", "row_stride", "row_offset", "reserved")),
             "keys": (4, ("past_tokens", "cache_capacity", "row_offset", "reserved"))}
    if key.startswith("qmm_"):
        slot, names = 1, ("rows", "input_width")
    elif key in slots:
        slot, names = slots[key]
    else:
        return {"rows": grid[2 if key in {"gdn_pre", "gdn_post"} else 1]} if grid else None
    values = decode_words(inline.get(slot), len(names))
    if values is None:
        return None
    result = dict(zip(names, values, strict=True))
    if key in {"queries", "keys"}:
        if not grid:
            return None
        result["rows"] = grid[2]
    return result


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def manifest_hashes(base):
    return {name.strip().removeprefix("./"): checksum
            for checksum, name in (row.split(maxsplit=1) for row in (base/"SHA256SUMS").read_text().splitlines())}


def checked(path, expected, inputs, label):
    actual = digest(path)
    if not expected or expected != actual:
        raise ValueError(f"Input hash mismatch or missing receipt for {label}")
    inputs[label] = actual


def report_data(path):
    match = re.search(r'<script id="data" type="application/json">(.*?)</script>', path.read_text(), re.S)
    if not match:
        raise ValueError("Saved timeline has no launch data")
    return json.loads(match[1])


def archive_metadata(path):
    for pre in re.findall(r"<pre>(.*?)</pre>", path.read_text(), re.S):
        if '"hashes"' in (body := unescape(pre)):
            return json.loads(body)
    raise ValueError("Saved report has no input manifest")


def source_reference(path, digest_value, name):
    line, _ = source_access(path, digest_value, name)
    if not line:
        raise ValueError(f"Verified shader is missing {name}")
    return line


def captured_signature(record, pipeline, key, device_slots, no_specialization):
    inline = {c["index"]: c["hex"] for c in record.get("constants", ())
              if c.get("hex") and 2*c["length"] == len(c["hex"])}
    grid = record.get("grid")
    dims = runtime_dimensions(key, grid, inline)
    return dict(function=pipeline["function"], shader_sha256=pipeline.get("source_sha256"),
                dispatch_kind=record.get("dispatch_kind"), grid=grid, group=record.get("group"),
                rows=dims.get("rows") if dims else None,
                function_constants={} if no_specialization else pipeline.get("function_constants"),
                runtime_dimensions=dims, inline_bytes=inline,
                device_control_bytes={slot: inline.get(slot) for slot in device_slots})


def replay_signature(case, shader_sha, dispatch_kind, no_specialization):
    inline, device = {}, {}
    for slot, binding in enumerate(case["buffers"]):
        if isinstance(binding, dict) and "hex" in binding:
            (device if binding.get("device") else inline)[slot] = binding["hex"]
    dims = runtime_dimensions(case["key"], case["grid"], inline)
    if dims and case["rows"] != dims["rows"]:
        raise ValueError(f"Inconsistent replay row count for {case['name']}")
    return dict(function=case["name"], shader_sha256=shader_sha, dispatch_kind=dispatch_kind,
                grid=case["grid"], group=case["group"], rows=case["rows"],
                function_constants={} if no_specialization else None,
                runtime_dimensions=dims, inline_bytes=inline, device_control_bytes=device)


def role_family(role, layer=None):
    label = role.lower()
    if "head" in label or "embedding" in label:
        return "head"
    if "norm" in label:
        return "norm"
    if "mlp" in label:
        return "MLP"
    if "projection" in label or "proj" in label:
        return "projection"
    if any(word in label for word in ("gdn", "attention", "rotate")) or (layer or "").endswith("Attn"):
        return "recurrence/attention"
    return "other"


def load_replay(origin, archive, successor, inputs):
    report = archive/"report/index.html"
    checked(report, manifest_hashes(archive).get("report/index.html"), inputs, "historical roles/report/index.html")
    metadata = archive_metadata(report)
    names = ("gpumetrics/w7-batched.json", "gpumetrics/w7-sequence.json", "gpumetrics/w7-replay.json")
    for name in names:
        checked(origin/name, metadata["hashes"].get(name), inputs, name)
    batched, sequence, calibration = [read_json(origin/name) for name in names]
    if batched["device"] != calibration["device"]:
        raise ValueError("Replay and calibration devices differ")
    for name in ("gpumetrics/replay.m", "gpumetrics/peak.metal"):
        inputs[name] = digest(origin/name)
    legacy_capture, = [name for name in metadata["hashes"] if name.startswith("frida/results/")]
    checked(origin/legacy_capture, metadata["hashes"][legacy_capture], inputs, legacy_capture)
    legacy = read_json(origin/legacy_capture)
    legacy_kernels = {k["function"]: k for k in legacy["kernels"]}

    timeline = successor/"report/timeline.html"
    checked(timeline, manifest_hashes(successor).get("report/timeline.html"), inputs,
            "corrected roles/report/timeline.html")
    data = report_data(timeline)
    archived_rows = defaultdict(list)
    for variant, _, _, round_id in data["rows"]:
        node = data["variants"][variant]
        if node["kind"] == "gpu_kernel":
            archived_rows[round_id].append(node)
    if not archived_rows or any(len(rows) != len(sequence["sequence"]) for rows in archived_rows.values()):
        raise ValueError("Corrected roles and replay dispatch counts differ")

    cases = sequence["cases"]
    refs = {case_key(c): (c, r) for c, r in zip(batched["cases"], batched["results"], strict=True)}
    replay_rows = []
    bandwidth = metadata["peaks"]["GB/s"]
    for index, case_index in enumerate(sequence["sequence"]):
        case = cases[case_index]
        batch_case, timing = refs[case_key(case)]
        if batch_case != case:
            raise ValueError("Sequence and batched replay disagree on recipe")
        recorded = [rows[index] for rows in archived_rows.values()]
        if any(row["name"] != case["name"] or row["args"]["launch_index"] != index for row in recorded):
            raise ValueError("Corrected roles and replay launch order differ")
        spec = legacy_kernels[case["name"]]
        shader = spec.get("source_sha256")
        path = origin/case["source"]
        checked(path, shader, inputs, case["source"])
        if any(Path(row["source"]["file"]).stem != shader for row in recorded):
            raise ValueError("Corrected roles and replay shader identity differ")
        # The archived replay harness uses dispatchThreads for each recipe.
        shape = next((s for s in spec["shapes"] if s["grid"] == case["grid"] and s["group"] == case["group"]
                      and s["kind"] == "threads"), {})
        specialization_absent = not re.search(r"\bfunction_constant\b", path.read_text())
        sig = replay_signature(case, shader, shape.get("kind"), specialization_absent)
        ns = round(timing["stage_median_s"]*1e9/batched["repeat"]) if timing else None
        role, layer = [recorded[0]["args"].get(field) for field in ("role", "layer")]
        historical = [dict(command_buffer=row["args"]["command_buffer"],
                           time_ns=row["args"].get("replay_ns"), method=row["args"].get("replay_method"),
                           placement_source=row["time_source"], counters=row["counters"],
                           counter_source=row["counter_source"]) for row in recorded]
        footprint = {"flops": case["flops"], "bytes_read": case["read_bytes"],
                     "bytes_written": case["write_bytes"]}
        if case["key"] == "gdn_chain":
            footprint["bytes_written"] = recorded[0]["counters"]["bytes_written"]
        old = historical[0]["time_ns"]
        if ns != old and ("replay_bounds_ns" not in recorded[0]["args"]):
            raise ValueError(f"Unexplained replay timing difference at index {index}")
        budget = kernel_budget(ns, footprint["flops"], footprint["bytes_read"], footprint["bytes_written"],
                               None, bandwidth)
        replay_rows.append(dict(index=index, case_index=case_index, key=case["key"], signature=sig,
                                role=role, role_family=role_family(role or "", layer), layer=layer,
                                timing_source="batched back-to-back replay of this recipe divided by repeat",
                                footprint=footprint, footprint_source="corrected roles" if case["key"] == "gdn_chain"
                                else "replay recipe", footprint_basis=case["reason"], budget=budget,
                                original_roles_rows=historical))
    return replay_rows, metadata, calibration


def build(origin, clean, archive, successor):
    inputs = {}
    for name in CORE_FILES:
        checked(clean/name, manifest_hashes(clean).get(name), inputs, "clean/" + name)
    replay, metadata, calibration = load_replay(origin, archive, successor, inputs)
    path = clean/"raw/capture.json"
    raw, reflection = read_json(path), read_json(clean/"reflection.json")
    if reflection["capture_sha256"] != inputs["clean/raw/capture.json"] or raw["incomplete"] or raw["sequence_capped"]:
        raise ValueError("Expected matching, complete clean capture and reflection")
    residual_report = read_json(clean/"w7-residual.json")
    filtered = apply_reflection(raw, reflection["pipelines"])
    model = load_model("qwen35")
    framework = Path(__file__).resolve().parents[1]
    for name in ("models/qwen35.toml", "models/qwen35_cost.py", "dbtp/graph.py", "dbtp/gpu/reflection.py"):
        inputs["framework/" + name] = digest(framework/name)
    pipeline_data = {p["pipeline_id"]: p for p in filtered["kernels"]}
    pipeline_identity = {}
    for pid, pipeline in pipeline_data.items():
        if pipeline["arguments"] is None:
            raise ValueError("Clean reflection does not cover every pipeline")
        name = pipeline["function"]
        shader_path = path.parent/pipeline["source_file"]
        shader = pipeline["source_sha256"]
        checked(shader_path, shader, inputs, "clean/raw/" + pipeline["source_file"])
        pipeline_identity[pid] = dict(
            function=name, source_file=pipeline["source_file"], source_sha256=shader,
            source_line=source_reference(shader_path, shader, name),
            no_metal_function_constants=not re.search(r"\bfunction_constant\b", shader_path.read_text()))

    records = defaultdict(list)
    for record in filtered["sequence"]:
        records[record["cb"]].append(record)
    intervals, duty = timing_intervals(raw["command_buffers"])
    capture_rows = []
    steps = []
    representative = []
    stat = Counter()
    graph_receipt = {row["command_buffer"]: row for row in residual_report["rows"]}
    signatures = {}
    signature_index = {}

    def register_signature(sig):
        key = json.dumps(sig, sort_keys=True)
        if key not in signature_index:
            signature_index[key] = len(signatures)
            signatures[signature_index[key]] = sig
        return signature_index[key]

    for cb, measured_ns, launches in read_frida_rounds(path, model=model, capture_data=filtered):
        source = records[cb]
        if len(source) != len(launches):
            raise ValueError("Dispatch inventory does not close")
        same_sequence = len(launches) == len(replay) and all(
            a.name == b["signature"]["function"] for a,b in zip(launches, replay))
        joined, local = [], Counter()
        for index, (record, launch) in enumerate(zip(source, launches, strict=True)):
            candidate = replay[index] if same_sequence else None
            identity = pipeline_identity[record["pipeline_id"]]
            key = candidate["key"] if candidate else None
            slots = candidate["signature"]["device_control_bytes"] if candidate else {}
            sig = captured_signature(record, pipeline_data[record["pipeline_id"]], key, slots,
                                     identity["no_metal_function_constants"])
            decision = compare_signatures(sig, candidate["signature"]) if candidate else {
                "status":"unavailable", "missing":["ordered_sequence"], "different":[]}
            if cb == 0 and key == "attn_partial":
                representative.append(dict(step=cb, launch=index,
                                           capture=sig["runtime_dimensions"],
                                           replay=candidate["signature"]["runtime_dimensions"], **decision))
            local[decision["status"]] += 1
            for outcome in ("missing", "different"):
                local.update(f"{outcome}:{field}" for field in decision[outcome])
            budget = candidate["budget"] if decision["status"] == "matched" else kernel_budget(
                None, None, None, None, None, None)
            joined.append(budget)
            capture_rows.append(dict(step=cb, launch=index, pipeline_id=record["pipeline_id"],
                                     replay_candidate=index if candidate else None, signature=register_signature(sig),
                                     layer=candidate["layer"] if candidate else None,
                                     role=candidate["role"] if candidate else None,
                                     role_family=candidate["role_family"] if candidate else None,
                                     time_ns=budget["time_ns"], time_source="shape-matched replay estimate"
                                     if budget["time_ns"] is not None else None, join=decision))

        graph_edges = list(capture_edges(launches))
        exact = {"exact (same start)", "exact range"}
        edge_counts = Counter(e.kind for e in graph_edges)
        receipt = graph_receipt[cb]
        counts = {"exact": sum(edge_counts[k] for k in exact), "modeled": edge_counts["modeled range"],
                  "possible": edge_counts["possible"], "unresolved": edge_counts["?"]}
        if counts != {k: receipt[k] for k in counts}:
            raise ValueError(f"Graph differs from the clean evidence receipt for CB {cb}")
        graph = graph_metrics([budget["time_ns"] for budget in joined],
                              [(e.before,e.after) for e in graph_edges if e.kind in exact])
        graph.update(edge_counts=edge_counts,
                     edges=[[e.before, e.after, e.kind, e.start, e.end, e.before_argument,
                             e.after_argument, e.earlier_candidates] for e in graph_edges],
                     external_reads=receipt["reads"],
                     missing_binding_launches=sum(not launch.bindings_available for launch in launches))
        steps.append(dict(step=cb, launch_count=len(launches), same_name_sequence=same_sequence,
                          coverage=dict(local), budget=step_budget(joined), graph=graph,
                          captured_gpu_elapsed_ns=measured_ns, gpu_interval_ns=intervals.get(cb)))
        stat.update(local)
    if len(steps) != len(raw["command_buffers"]) or len(capture_rows) != len(raw["sequence"]):
        raise ValueError("Capture coverage does not close")
    if not representative or any(r["status"] != "mismatch" or r["capture"]["past_tokens"] != 0
                                 or r["replay"]["past_tokens"] != 52 for r in representative):
        raise ValueError("Expected explicit denial of the P=52/P=0 join")
    peak_cases = {c["name"]: result["stage_median_s"] for c,result in zip(
        calibration["cases"], calibration["results"], strict=True) if c["phase"] == "peak"}
    baseline = step_budget([row["budget"] for row in replay])
    if baseline["baseline_ns"] != metadata["calibration"]["batched_sum_ns"]:
        raise ValueError("Archived batched replay baseline does not close at 1x/1x")
    archived = metadata["calibration"]
    native_token_ns = 10**9 / archived["baseline_tps"]
    cross_run = dict(native_token_ns=native_token_ns, archived_profiled_gpu_median_ns=archived["median_round_ns"],
                     difference_ns=native_token_ns - archived["median_round_ns"],
                     meaning="cross-run residual; CPU elapsed, overlap and idle cause unavailable")
    baseline["scaled_scenarios_available"] = baseline["recommendations_available"]
    return dict(schema="dbtp.kernels/1", workload=raw["workload"], clean_run=raw["run_id"], inputs=inputs,
                units=dict(time="ns", size="B", compute_rate="GFLOP/s", copy_rate="GB/s", giga=10**9),
                references=dict(device=calibration["device"], copy_gbs=metadata["peaks"]["GB/s"],
                                copy_operation="FP32 streaming copy, combined",
                                fp32_fma_gflops=metadata["peaks"]["GFLOP/s"], peak_recipe_medians_s=peak_cases,
                                compute_compatibility="no compatible kernel-work reference established",
                                footprint="modeled logical arithmetic and distinct tensor payload B",
                                dram_traffic=None),
                thresholds=dict(floor_share=0.5, unknown_elapsed_share=UNKNOWN_LIMIT),
                graph_contract=dict(edge_columns=["before","after","evidence","range_start_B","range_end_B",
                                                  "writer_argument","reader_argument","earlier_candidates"],
                                    RAW="subset verified by same-start/exact-range overlap; possible and modeled excluded",
                                    WAR="unavailable in accepted read-after-write graph",
                                    WAW="unavailable in accepted read-after-write graph",
                                    synchronization="unavailable; no scheduling or concurrency inference",
                                    edge_range="address-range bounds", critical_span="lower bound under fixed replay weights"),
                gpu_duty=duty, cross_run_token_comparison=cross_run,
                replay_baseline=dict(name="sum of per-shape back-to-back replay estimates at 1x/1x", **baseline),
                coverage=stat, context_rejections=representative, pipelines=pipeline_identity,
                captured_signatures=signatures, replay=replay, steps=steps, kernels=capture_rows)


def coverage_report(data):
    rows = data["steps"]
    total = sum(step["launch_count"] for step in rows)
    coverage = data["coverage"]
    exact_steps = sum(step["budget"]["missing_duration_count"] == 0 for step in rows)
    edges = Counter()
    for step in rows:
        edges.update(step["graph"]["edge_counts"])
    first = rows[0]["coverage"]
    context = data["context_rejections"][0]
    baseline = data["replay_baseline"]
    duty = data["gpu_duty"]
    flags = [row for row in data["replay"] if row["budget"]["status"] == "negative_residual"]
    flagged_time = sum(row["budget"]["time_ns"] for row in flags)
    missing = sum(step["budget"]["missing_duration_count"] for step in rows)
    return f"""# w7 insight data checkpoint

## Capture and join

| Evidence | Result |
| --- | ---: |
| Captured launches | {total:,} |
| Clean command buffers | {len(rows)} |
| Ordered names and length match | {sum(s["same_name_sequence"] for s in rows)} buffers |
| Shape-matched replay estimates available | {coverage["matched"]:,} ({coverage["matched"]/total:.2%}) |
| Different geometry or runtime controls | {coverage["mismatch"]:,} |
| Required evidence unavailable | {coverage["unavailable"]:,} |
| Launch durations unavailable | {missing:,} |
| Fully timed clean command buffers | {exact_steps}/{len(rows)} |

The join checks launch order, shader hash, dispatch mode, grid, threadgroup,
row count, Metal specialization and runtime controls. Shader hashes match the
referenced sources. The replay evidence is source-level; the archive supplies
no separately pinned compiled shader binaries. The check conservatively
requires the recorded inline bytes to agree in full. GDN preparation uses a
window-index device buffer that the clean capture does not snapshot. It leaves
{coverage["missing:device_control_bytes"]:,} candidate rows with missing device-control evidence,
including rows that already mismatch for another reason. Warm-up CB 4
has {rows[4]["launch_count"]} launches and does not align with the replay sequence.

CB 0 has {first["matched"]} matched, {first["mismatch"]} mismatched and
{first["unavailable"]} unavailable launch timings. Launch {context["launch"]} is
one of {len(data["context_rejections"])} same-name attention partial rejections in
CB 0. The raw capture has P={context["capture"]["past_tokens"]}, CAP={context["capture"]["cache_capacity"]};
the replay has P={context["replay"]["past_tokens"]}, CAP={context["replay"]["cache_capacity"]}.
Both have one row and one chunk. The clean launch has no replay time assigned.
Per-step denominators and per-launch missing and differing fields are in
`kernels.json`. The input receipts are in `input-hashes.json`.

## Replay baseline and cost evidence

The sum of 357 shape-specific back-to-back replay times is
{baseline["baseline_ns"]:,} ns at 1× compute and 1× bandwidth, matching the
accepted historical calibration sum. This includes {flagged_time:,} ns for
{len(flags)} GDN recurrence launches with an above-copy-reference flag.
Head-normalization uses the individual shape's measured batch sample divided
by repeat. The original report's name-level estimates remain in the replay
provenance. The sum describes a collection of replay observations. The clean
capture reports measured command-buffer intervals separately.

The archived FP32 FMA reference has no demonstrated correspondence to
whole-kernel logical arithmetic in these recipes. The known replay elapsed
time therefore has {baseline["unknown_share_of_known_elapsed"]:.0%} unknown
limiter coverage. Full-step projections and hardware recommendations are
unavailable at this checkpoint. GDN's modeled footprint above the copy
reference invalidates its budget and preserves elapsed time. The copy reference
represents combined streaming read and write. Distinct tensor payload B,
address-range B and DRAM traffic have separate meanings. Executed FLOPs and
DRAM traffic are unavailable.

## Dependency and time coverage

The reflection-filtered RAW graph reproduces the clean receipt for all
{len(rows)} buffers. There are {edges["exact (same start)"] + edges["exact range"]:,}
exact RAW evidence edges, {edges["modeled range"]:,} modeled ranges and
{edges["possible"] + edges["?"]:,} possible or unresolved edges. The latter
two groups are excluded from graph levels and weighted paths. WAR, WAW and
encoder/queue synchronization are outside this evidence. Level width is the
number of nodes at a topological depth. Runnable concurrency would require
a schedule. A weighted critical path and work/span are unavailable for every
clean step due to missing launch timings.

The clean instrumented GPU observation window runs from the first valid
GPU start to the last valid GPU end. The union of {duty["intervals"]} paired
command-buffer intervals covers {duty["busy_union_ns"]:,} of
{duty["window_ns"]:,} ns ({duty["duty"]:.2%}). Intervals overlapping an
earlier interval: {duty["overlaps"]}. Excluded command buffers:
{len(duty["excluded"])}. The capture supplies neither CPU/GPU clock alignment
nor a separate end-to-end window per step. The native-token comparison is
labelled a cross-run residual.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("origin", "clean", "archive", "successor", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    data = build(args.origin, args.clean, args.archive, args.successor)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"kernels.json").write_text(json.dumps(data, separators=(",",":"), allow_nan=False) + "\n")
    (args.output/"input-hashes.json").write_text(json.dumps(data["inputs"], indent=2, sort_keys=True) + "\n")
    (args.output/"join-coverage.md").write_text(coverage_report(data))


if __name__ == "__main__":
    main()
