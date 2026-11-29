# SPDX-License-Identifier: MIT
"""Use the same Metal analysis for a new run and an imported capture."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from .flame import call_site_frames, frame_limit
from .gpu.model import calibration_for, load_model
from .gpu.reflection import capture_incomplete, reflected_capture
from .graph import (WITHDRAWN, ambiguous_capture, graph_library_metadata, layer_annotations,
                    layer_segments, logical_steps, read_frida_rounds, write_capture_report)
from .run import ROOT
from .trace import validate


def case_key(case):
    return case["phase"], case["name"], tuple(case["grid"]), tuple(case["group"])


def calibration(config, replay, metrics=None):
    batched = replay.with_name(config["batched"])
    ablation = replay.with_name(config["ablation"])
    sequence = replay.with_name(config["sequence"])
    metrics = metrics or ROOT / config["metrics"]
    baseline = ROOT / config["baseline"]
    batch_data = json.loads(batched.read_text())
    warm_ns = {case_key(case): round(result["stage_median_s"] * 1e9 / batch_data["repeat"])
               for case, result in zip(batch_data["cases"], batch_data["results"], strict=True)
               if result and result.get("stage_median_s", 0) > 0}
    isolated_data = json.loads(replay.read_text())
    replay_phase = config.get("replay_phase", "decode")
    # Keyed by exact shape, and by name for launches recorded without a grid.
    by_name = defaultdict(list)
    for case in isolated_data["cases"]:
        key = case_key(case)
        if case["phase"] == replay_phase and key in warm_ns:
            by_name[case["name"]].append(warm_ns[key])
            by_name[case["name"], tuple(case["grid"]), tuple(case["group"])].append(warm_ns[key])
    sequence_data = json.loads(sequence.read_text())
    sequence_cases = [sequence_data["cases"][i] for i in sequence_data["sequence"]]
    ablation_data = json.loads(ablation.read_text())["sequences"]
    full_time = ablation_data["full"]["stage_median_s"]
    # The metrics log appends the capture path after its JSON record.
    metrics_data, _ = json.JSONDecoder().raw_decode(metrics.read_text().lstrip())
    calibration = dict(
        batched_sum_ns=sum(warm_ns[case_key(case)] for case in sequence_cases),
        sequence_ns=round(full_time * 1e9),
        median_round_ns=config["median_ns"],
        profiled_tps=metrics_data["median_tps"],
        baseline_tps=json.loads(baseline.read_text())["baseline"]["median_tps"],
        floor_ns=[next(warm_ns[case_key(c)] for c in sequence_cases if c["key"] == key)
                  for key in config["floor_keys"]],
        ablation_patterns=config.get("ablation_patterns", {}),
        ablations={key: dict(delta_ns=round((full_time - result["stage_median_s"]) * 1e9),
                             launches=sum(c["key"] == key for c in sequence_cases))
                   for key, result in ablation_data.items() if key != "full"},
    )
    return calibration, by_name, {"GB/s": config["peak_gbs"], "GFLOP/s": config["peak_gflops"]}, (
        replay, batched, sequence, ablation, metrics, baseline)


def capture_options(path, manifest):
    capture = path / manifest.get("metal_capture", "raw/capture.json")
    if not capture.is_file():
        return None
    data = reflected_capture(capture, path / "raw" / "reflection")
    if not data.get("sequence"):
        return None
    pack = manifest.get("spec", {}).get("model")
    config = calibration_for(pack, manifest.get("spec"))
    replay_path = manifest.get("metal_replay") or config.get("replay")
    replay = ROOT / replay_path if replay_path else None
    if replay is not None and not replay.is_file():
        replay = None
    return capture, data, pack, replay


def prepare_replay(path, manifest):
    options = capture_options(path, manifest)
    if not options:
        return
    capture, data, _, reference = options
    if reference:
        return
    from .gpu.replay import replay_capture

    timings, omissions, untimed = replay_capture(capture, path / "raw" / "replay",
                                                ROOT / "framework/build/replay-skips.json", capture=data)
    manifest.update(zero_data_timings=timings, replay_omissions=omissions, replay_untimed=untimed)


def ordered_trace(path, trace, manifest):
    options = capture_options(path, manifest)
    if not options:
        if any(row["kind"] == "gpu_kernel" for row in trace["slices"]):
            manifest.setdefault("coverage_note", "No ordered launch sequence is available. "
                                "The timeline and activity table show the measured command buffers and kernel totals available.")
        return trace, manifest
    capture, data, pack, replay = options
    model = load_model(pack)
    timings = manifest.get("zero_data_timings", {})
    metadata = dict(manifest)
    warm = {}
    cal_config = calibration_for(pack, manifest.get("spec"))
    if replay and "batched" in cal_config:
        metrics = manifest.get("metal_metrics")
        cal, warm, peaks, files = calibration(cal_config, replay, Path(metrics) if metrics else None)
        metadata.update(calibration=cal, peaks=peaks, rate_mode="back-to-back",
                        hashes={str(item): sha256(item.read_bytes()).hexdigest() for item in (capture, *files)})
    buffers = {row["seq"]: row for row in data["command_buffers"]}
    slices = []
    sequenced = Counter()
    raw_buffers = list(read_frida_rounds(capture, replay, model=model, timings=timings, capture_data=data,
                                         untimed=manifest.get("replay_untimed"),
                                         calibration=cal_config))
    boundary = manifest.get("spec", {}).get("step_boundary")
    steps, step_note, labels = logical_steps(raw_buffers, boundary)
    memberships = defaultdict(list)
    for step, _, launches in steps:
        for cb in sorted({launch.command_buffer if launch.command_buffer is not None else step for launch in launches}):
            memberships[cb].append(step)
    buffer_ids = {}
    for cb, elapsed, launches in raw_buffers:
        buffer_id = len(slices)
        buffer_ids[cb] = buffer_id
        dispatches = sum(launch.kind == "dispatch" for launch in launches)
        start = round(buffers[cb]["gpu_start_s"] * 1e9) if elapsed else None
        first_step = memberships[cb][0]
        slices.append(dict(id=buffer_id, track="gpu:command-buffers", kind="command_buffer", name=f"CB {cb}",
                           start_ns=start, dur_ns=elapsed, time_source="measured" if elapsed else "none",
                           args=dict(round=first_step, step_label=labels[first_step], step_aliases=memberships[cb][1:],
                                     launches=dispatches, membership_complete=True)))
    timed = 0
    for step, _, launches in steps:
        annotations = layer_annotations(launches, layer_segments(launches, model), model)
        for index, launch in enumerate(launches):
            if launch.kind != "dispatch":
                continue
            sequenced[launch.pipeline_id or launch.name] += 1
            layer, role = annotations[index]
            cb = launch.command_buffer if launch.command_buffer is not None else step
            args = dict(round=step, step_label=labels[step], command_buffer=buffer_ids[cb],
                        launch_index=index, layer=layer, role=role, phase=launch.phase)
            if launch.grid:
                args.update(grid=list(launch.grid), group=list(launch.group))
            if launch.call_site:
                args["call_site_id"] = launch.call_site
            if launch.untimed:
                args["untimed_reason"] = launch.untimed
            if not launch.bindings_available:
                args["bindings_available"] = False
            warm_cases = warm.get((launch.name, launch.grid, launch.group) if launch.grid else launch.name, ())
            if launch.replay_ns is not None:
                args.update(replay_ns=launch.replay_ns, replay_method=launch.replay_method)
                if len(warm_cases) == 1:
                    args.update(replay_ns=warm_cases[0], isolated_ns=launch.replay_ns, replay_method="back-to-back")
            elif launch.replay_bounds is not None:
                low, high = (min(warm_cases), max(warm_cases)) if warm_cases else launch.replay_bounds
                args.update(replay_ns=(low + high) // 2, replay_bounds_ns=[low, high],
                            replay_method="back-to-back" if warm_cases else "isolated")
            timed += "replay_ns" in args
            counters, tags = {}, {}
            if model.cost and len(launch.model) == 1 and not launch.replay_bounds:
                counters = dict(zip(("flops", "bytes_read", "bytes_written"), launch.model[0]))
                tags = dict.fromkeys(counters, "modeled")
            elif not model.cost and launch.bindings:
                accesses = {"bytes_read": {"read", "read_write", "constant"}, "bytes_written": {"write", "read_write"}}
                for key, modes in accesses.items():
                    if all(binding.access != "unknown" for binding in launch.bindings):
                        counters[key] = sum(binding.length for binding in launch.bindings if binding.access in modes)
                tags = dict.fromkeys(counters, "bound")
            location = dict(file=str(launch.source.resolve()), line=launch.source_line) if launch.source else None
            slices.append(dict(id=len(slices), track="gpu:q0", kind="gpu_kernel", name=launch.name, short_name=launch.short_name,
                               start_ns=None, dur_ns=None, time_source="none", source=location,
                               args=args, counters=counters, counter_source=tags))
    if not steps:
        metadata["coverage_note"] = "No complete command-buffer launch sequences. Per-kernel timing and dependencies are unavailable."
        metadata["dependency_report"] = "dependencies.html"
        return trace, metadata
    if "calibration" not in metadata:
        for cb, buffer in sorted(buffers.items()):
            if cb in buffer_ids:
                continue
            start, end = buffer.get("gpu_start_s"), buffer.get("gpu_end_s")
            measured = start is not None and end is not None and end > start
            slices.append(dict(id=len(slices), track="gpu:command-buffers", kind="command_buffer", name=f"CB {cb}",
                               start_ns=round(start * 1e9) if measured else None,
                               dur_ns=round((end - start) * 1e9) if measured else None,
                               time_source="measured" if measured else "none",
                               args=dict(round=f"CB {cb}" if steps is not raw_buffers else cb,
                                         launches=buffer["launches"])))
        totals = Counter()
        names = {}
        for kernel in data["kernels"]:
            key = kernel.get("pipeline_id") or kernel["function"]
            totals[key] += kernel["launches"]
            names[key] = kernel["function"]
        for key, total in totals.items():
            name = names[key]
            remaining = total - sequenced[key]
            if remaining > 0:
                slices.append(dict(id=len(slices), track="gpu:q0", kind="gpu_kernel", name=name,
                                   start_ns=None, dur_ns=None, time_source="none", args=dict(unsequenced=True),
                                   counters=dict(launches=remaining), counter_source=dict(launches="counted")))
    covered = sum(sequenced.values())
    note = (f"{len(buffer_ids)} of {len(buffers)} command buffers have an ordered launch sequence. "
            f"{step_note} "
            f"{timed:,} of {covered:,} sequenced launches have replay timing. "
            "Kernel positions are estimated only where a complete sequence and its timing are available.")
    if replay is None and ambiguous_capture(data):
        note += f" GPU replay timings and buffer-span bounds {WITHDRAWN}."
    elif ambiguous_capture(data):
        note += f" Dependencies and critical-path metrics {WITHDRAWN}. Independent replay calibration is retained."
    if data.get("schema") == "dbtp.capture/2":
        missing = sum(kernel.get("arguments") is None for kernel in data["kernels"])
        if capture_incomplete(data):
            note += " The hook recorded unsupported resource bindings. Binding metrics and replay are unavailable."
        elif missing:
            note += f" Reflection unavailable for {missing} pipelines. Their binding metrics and replay are unavailable."
        if data.get("sequence_capped"):
            note += " The capture reached its ordered launch limit."
    if not model.cost:
        note += " Where source qualifiers are available, byte counts bound the bound-buffer spans. FLOP counts require a cost model."
    if manifest.get("replay_omissions"):
        note += " Replay omissions and their causes are listed in the report manifest."
    metadata.update(note=note, coverage_note=note, dependency_report="dependencies.html",
                    graph_library=graph_library_metadata())
    return validate({**trace, "call_sites": call_site_frames(data), "call_site_frame_limit": frame_limit(data), "tracks": [
        {"id": "gpu:command-buffers", "kind": "gpu_queue", "name": "GPU · measured command buffer"},
        {"id": "gpu:q0", "kind": "gpu_queue"}], "slices": slices, "flows": []}), metadata


def write_graph(path, manifest):
    options = capture_options(path, manifest)
    if options:
        capture, data, pack, replay = options
        write_capture_report(capture, replay, path / "report" / "dependencies.html", timeline=True,
                             pack=pack, timings=manifest.get("zero_data_timings"),
                             step_boundary=manifest.get("spec", {}).get("step_boundary"),
                             untimed=manifest.get("replay_untimed"),
                             capture_data=data,
                             calibration=calibration_for(pack, manifest.get("spec")))


def import_capture(workload, capture, output, replay=None, metrics=None, no_model=False):
    from .backends.frida import _convert_capture
    from .cli import render, write
    from .run import specs
    from .trace import SCHEMA

    spec = dict(specs()[workload])
    if no_model:
        spec.pop("model", None)
        spec.pop("calibration", None)
    data = json.loads(capture.read_text())
    tracks, slices, flows, aggregates = _convert_capture(data, capture.parent, ROOT)
    trace = validate(dict(schema=SCHEMA, run=dict(workload=workload, tool="frida", manifest="manifest.json"),
                          tracks=tracks, slices=[{"id": i, **row} for i, row in enumerate(slices)],
                          flows=flows, aggregates=aggregates))
    metadata = dict(spec=spec, mode="metal", metal_capture=str(capture.resolve()),
                    commands=[["framework/bin/dbtp", "report", str(output)]])
    if replay:
        metadata["metal_replay"] = str(replay.resolve())
    if metrics:
        metadata["metal_metrics"] = str(metrics.resolve())
    output.mkdir(parents=True, exist_ok=True)
    prepare_replay(output, metadata)
    write(output / "trace.json", trace)
    write(output / "manifest.json", metadata)
    render(output, trace, metadata, analysis=True, html=True)
