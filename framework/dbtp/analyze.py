# SPDX-License-Identifier: MIT
from collections import defaultdict
from .gpu.model import measured_work, short_name, load_model

def place_kernels(slices):
    """Distribute a measured buffer interval over explicitly ordered members."""
    buffers = {}
    members = defaultdict(list)
    for event in slices:
        args = event.get("args", {})
        if event["kind"] == "command_buffer" and event["time_source"] == "measured":
            buffers[event["id"]] = event
        if event["kind"] == "gpu_kernel" and "command_buffer" in args:
            members[args["command_buffer"]].append(event)
    placements = {}
    for key, kernels in members.items():
        buffer = buffers.get(key)
        if not buffer or not buffer.get("dur_ns") or buffer["args"].get("launches") != len(kernels):
            continue
        launch_data = [(k["args"].get("launch_index"), k["args"].get("replay_ns")) for k in kernels]
        if not all(type(i) is int and type(d) is int and d > 0 for i, d in launch_data):
            continue
        if len({i for i, _ in launch_data}) != len(kernels):
            continue
        total = sum(d for _, d in launch_data)
        offset = elapsed = 0
        for index in sorted(range(len(kernels)), key=lambda i: launch_data[i][0]):
            elapsed += launch_data[index][1]
            boundary = buffer["dur_ns"] * elapsed // total
            if kernels[index]["time_source"] == "none":
                placements[kernels[index]["id"]] = dict(start_ns=buffer["start_ns"] + offset,
                    dur_ns=boundary - offset, time_source="estimated_placement")
            offset = boundary
    return placements

def analyze(trace, manifest):
    peaks = manifest.get("peaks", {})
    pack = manifest.get("spec", {}).get("model")
    model = load_model(pack)
    placements = place_kernels(trace["slices"])
    rows = []
    for event in trace["slices"]:
        row = dict(event)
        row.update(placements.get(event["id"], {}))
        counters = dict(event.get("counters", {}))
        provenance = dict(event.get("counter_source", {}))
        args = event.get("args", {})
        if event["kind"] == "gpu_kernel" and len(args.get("grid") or ()) == 3:  # indirect grids may be null
            values, detail = measured_work(pack, event["name"], tuple(args["grid"]), args.get("phase"))
            row.update(detail)
            for key, value in values.items():
                if counters.get(key) is None and value is not None:
                    counters[key], provenance[key] = value, "modeled"
        if event["kind"] == "gpu_kernel":
            row.setdefault("short_name", short_name(event["name"], model))
        row.update(counters=counters, counter_source=provenance)
        flops, read, write = (counters.get(k) for k in ("flops", "bytes_read", "bytes_written"))
        size = read + write if read is not None and write is not None else None
        duration = args.get("replay_ns", row.get("dur_ns"))
        metrics = {}
        if flops is not None and size:
            metrics["FLOPs/B"] = [flops / size, f"{provenance['flops']} FLOPs / {provenance['bytes_read']} reads + {provenance['bytes_written']} writes"]
        rate_source = "replayed" if args.get("replay_ns") else row["time_source"]
        if rate_source == "replayed" and args.get("replay_method"):
            method = args["replay_method"]
            rate_source = "replayed (zero data)" if method == "zero data" else method + " replayed"
        if duration and rate_source != "none":
            for key, value, source in (
                ("GFLOP/s", flops, provenance.get("flops")),
                ("GB/s", size, f"{provenance.get('bytes_read')} reads + {provenance.get('bytes_written')} writes"),
            ):
                if value is not None:
                    metrics[key] = [value / duration, f"{source} workload, {rate_source} duration"]
                    if peaks.get(key):
                        metrics[f"% reference {key}"] = [100 * value / duration / peaks[key], "relative to measured reference"]
        row["metrics"] = metrics
        rows.append(row)
    return {**trace, "slices": rows, "peaks": peaks}
