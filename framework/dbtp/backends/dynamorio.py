# SPDX-License-Identifier: MIT
"""Run the existing dbtprof collectors and normalize their output to dbtp.trace/1."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import signal
from statistics import median
import subprocess
import time

from ..trace import SCHEMA, validate

CAPABILITIES = ("CPU function and block counts", "CPU operand bytes",
                "Metal launch aggregates", "Metal command-buffer GPU time")


def run_command(argv, cwd, env, raw, label, timeout=60):
    stdout = raw / f"{label}.stdout.log"
    stderr = raw / f"{label}.stderr.log"
    started = time.perf_counter_ns()
    with stdout.open("wb") as output, stderr.open("wb") as errors:
        with subprocess.Popen(argv, cwd=cwd, env=env, stdout=output, stderr=errors,
                              start_new_session=True) as child:
            try:
                status = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired as error:
                raise ValueError(f"{label} timed out after {timeout}s; see {stderr}") from error
            finally:
                # Also stop descendants when the target exits without reaping them.
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    elapsed = time.perf_counter_ns() - started
    if status:
        raise ValueError(f"{label} exited {status}; see {stderr}")
    return stdout.read_bytes().decode("utf-8", errors="surrogateescape"), elapsed


def source_index(root, spec):
    files = defaultdict(set)
    for folder in spec.get("source_roots", []):
        source_root = (root / folder).resolve()
        paths = [source_root] if source_root.is_file() else source_root.rglob("*")
        for path in paths:
            if path.is_file():
                files[path.name].add(path)
    return {name: next(iter(paths)) for name, paths in files.items() if len(paths) == 1}


def symbolize(locations, files):
    """Resolve location -> absolute source file and line when local DWARF has it."""
    images = defaultdict(set)
    for image, slide, pc in locations:
        if Path(image).is_file():
            images[image, slide].add(pc)
    symbols = {}
    for (image, slide), pcs in sorted(images.items()):
        addresses = sorted(pcs)
        for offset in range(0, len(addresses), 256):
            batch = addresses[offset:offset + 256]
            result = subprocess.run(
                ["/usr/bin/xcrun", "atos", "-arch", "arm64", "-o", image,
                 "-l", hex(slide), *map(hex, batch)],
                capture_output=True, text=True, timeout=20, check=False,
            )
            lines = result.stdout.splitlines()
            if result.returncode or len(lines) != len(batch):
                continue
            for pc, output in zip(batch, lines):
                match = re.search(r"\(([^()]+):(\d+)\)$", output)
                if not match or int(match[2]) <= 0:
                    continue
                path = Path(match[1])
                if not path.is_absolute() or not path.is_file():
                    path = files.get(path.name)
                if path is not None:
                    symbols[image, slide, pc] = {"file": str(path), "line": int(match[2])}
    return symbols


def event(kind, track, name, counters=None, args=None, source=None, **timing):
    counters = counters or {}
    return {"kind": kind, "track": track, "name": name, "counters": counters,
            "counter_source": dict.fromkeys(counters, "counted"), "args": args or {},
            "source": source, "start_ns": None, "dur_ns": None, "time_source": "none",
            **timing}


def cpu_events(trace_file, tool, files):
    parse = runpy.run_path(str(tool / "scripts/aggregate.py"))["parse"]
    blocks, records = parse(trace_file)
    if len(records["summary"]) != 1 or not any(block["count"] for block in blocks):
        raise ValueError(f"No complete DynamoRIO CPU capture in {trace_file}")
    functions = defaultdict(Counter)
    addresses = {}
    for block in blocks:
        if not block["count"]:
            continue
        image, function = block["mod"], block["sym"]
        key = (image, function)
        totals = functions[key]
        count = block["count"]
        totals["basic_blocks"] += count
        totals["instructions"] += count * block["ninstr"]
        totals["flops"] += count * sum(block[field] for field in ("flops16", "flops32", "flops64"))
        totals["bytes_read"] += count * block["ld_bytes"]
        totals["bytes_written"] += count * block["st_bytes"]
        totals["undecoded_instructions"] += count * block["xx"]
        if function != "?":
            pc = block["start"]
            entry = pc - block["symoff"]
            slide = pc - block["offs"]
            addresses.setdefault(key, (image, slide, entry))
            if block["symoff"] == 0:
                totals["calls"] += count

    locations = symbolize(addresses.values(), files)
    slices, aggregates = [], []
    for (image, name), counts in sorted(functions.items()):
        counters = dict(counts)
        source = locations.get(addresses.get((image, name)))
        args = {"module": Path(image).name, "call_count_basis": "function entry block executions",
                "bytes_basis": "executed instructions × decoded memory operand widths"}
        if "calls" in counters:
            args["calls"] = counters["calls"]
        if name == "?":
            name = "<unresolved>"
        slices.append(event("cpu_function", "cpu:process", name, counters, args, source))
        aggregates.append({"kind": "cpu_function", "name": name, "module": args["module"],
                           "calls": counters.get("calls"), "count": counters.get("calls"),
                           "counters": counters})
    return [{"id": "cpu:process", "kind": "cpu_thread", "name": "CPU process totals"}], slices, aggregates


def metal_callers(raw_file):
    callers = defaultdict(set)
    all_locations = set()
    for row in raw_file.read_text().splitlines():
        if not row.startswith("launch\t"):
            continue
        _, pipeline, kind, *values = row.split("\t")
        dimensions = tuple(map(int, values[:6]))
        address, name, _, image, slide = values[7:]
        # LR is the instruction after BL on AArch64.
        location = (image, int(slide, 16), int(address, 16) - 4)
        callers[pipeline, int(kind), dimensions].add((location, name))
        all_locations.add(location)
    return callers, all_locations


def metal_events(capture, raw_file, files, raw):
    callers, addresses = metal_callers(raw_file)
    locations = symbolize(addresses, files)
    slices, aggregates = [], []
    gpu_track = "gpu:metal"
    commands = capture["command_buffers"]
    anchor_ns = min((round(row["gpu_start_s"] * 1e9) for row in commands
                     if 0 < row["gpu_start_s"] < row["gpu_end_s"]), default=0)
    for row in commands:
        begin = round(row["gpu_start_s"] * 1e9)
        end = round(row["gpu_end_s"] * 1e9)
        timing = {}
        if end > begin > 0:
            timing = {"start_ns": begin - anchor_ns, "dur_ns": end - begin,
                      "time_source": "measured"}
        slices.append(event("command_buffer", gpu_track, f"Command buffer {row['seq']}",
                            {"launches": row["launches"]}, {"command_buffer": row["seq"]},
                            **timing))
    kinds = ("threadgroups", "threads", "indirect")
    for kernel in capture["kernels"]:
        source = {"file": str(raw / kernel["source_file"]), "line": 1} if kernel["source_file"] else None
        args = {key: kernel[key] for key in ("pipeline", "buffers", "constants", "call_sites", "source_sha256")}
        for shape in kernel["shapes"]:
            dimensions = (*shape["grid"], *shape["group"])
            key = (kernel["pipeline"], kinds.index(shape["kind"]), dimensions)
            launch_sites = callers[key]
            call_site = None
            if len(launch_sites) == 1:
                location, name = next(iter(launch_sites))
                if location in locations:
                    call_site = {**locations[location], "function": name}
            slices.append(event("gpu_kernel", gpu_track, kernel["function"],
                                {"launches": shape["count"]},
                                {**args, "dispatch_kind": shape["kind"], "grid": shape["grid"],
                                 "group": shape["group"]}, source, call_site=call_site))
            aggregates.append({"kind": "gpu_kernel", "name": kernel["function"],
                               "dispatch_kind": shape["kind"], "grid": shape["grid"],
                               "group": shape["group"], "launches": shape["count"],
                               "count": shape["count"]})
    return [{"id": gpu_track, "kind": "gpu_queue", "name": "Metal command buffers"}], slices, aggregates


def collect(*, spec, root, run_dir, mode):
    if mode not in {"cpu", "metal"}:
        raise ValueError(f"DynamoRIO mode must be cpu or metal, received {mode!r}")
    if "driver" in spec or "ready" in spec or not spec.get("identity", {}).get("stdout"):
        raise ValueError("DynamoRIO supports finite workloads with stdout identity. "
                         "The TensorFold server failed during DynamoRIO startup in the w7 evaluation.")

    tool = root / "dynamorio"
    raw = run_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    cwd = (root / spec["cwd"]).resolve()
    requested = spec["command"]
    binary = Path(os.path.abspath(cwd / requested[0]))
    workload = [str(binary), *requested[1:]]
    drrun = tool / "build/release/bin64/drrun"
    config = tool / "build/release/cmake"
    build = tool / "build/dbtprof-metal-v2"
    client = build / "libdbtprof.dylib"
    if not drrun.is_file() or not config.is_dir():
        raise ValueError("Build the project-local DynamoRIO release using dynamorio/scripts/build.sh.")
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
           "LANG": "C", "LC_ALL": "C", "TZ": "UTC", "PYTHONHASHSEED": "0",
           "PYTHONDONTWRITEBYTECODE": "1"}
    env.update(spec.get("env", {}))
    commands = []

    def execute(argv, label, directory=cwd, timeout=60):
        command = list(map(str, argv))
        commands.append({"argv": command, "cwd": str(directory)})
        return run_command(command, directory, env, raw, label, timeout)

    if not client.is_file():
        execute(["cmake", "-G", "Ninja", "-S", tool / "scripts/clients", "-B", build,
                 f"-DDynamoRIO_DIR={config}"], "configure", tool, 120)
        execute(["cmake", "--build", build], "build", tool, 120)

    version, _ = execute([drrun, "-version"], "version")
    repetitions = spec.get("reps", 3)
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("DynamoRIO repetitions must be a positive integer")
    samples = {"baseline": [], "profiled": []}
    identity = {"baseline": [], "profiled": []}
    for rep in range(repetitions):
        trial = raw if rep == 0 else raw / f"trial-{rep + 1}"
        trial.mkdir(exist_ok=True)
        trial_trace = trial / "dbtprof.big.log"
        options = ["-nocount", "-metal", trial / "metal"] if mode == "metal" else []
        baseline, baseline_ns = execute(workload, f"baseline-{rep + 1}")
        profiled, profiled_ns = execute([drrun, "-c", client, "-out", trial_trace,
                                         *options, "--", *workload], f"profiled-{rep + 1}")
        identity["baseline"].append(baseline)
        identity["profiled"].append(profiled)
        samples["baseline"].append(baseline_ns)
        samples["profiled"].append(profiled_ns)
        if baseline != profiled or baseline != identity["baseline"][0]:
            raise ValueError(f"Workload stdout changed between DynamoRIO trials; see {raw}")

    trace_file = raw / "dbtprof.big.log"
    prefix = raw / "metal"
    files = source_index(root, spec)
    if mode == "cpu":
        tracks, slices, aggregates = cpu_events(trace_file, tool, files)
    else:
        convert = runpy.run_path(str(tool / "scripts/metal_capture.py"))["convert"]
        capture = convert(prefix, spec["name"], binary)
        prefix.with_suffix(".json").write_text(json.dumps(capture, indent=2) + "\n")
        launches = sum(row["launches"] for row in capture["kernels"])
        if launches != sum(row["launches"] for row in capture["command_buffers"]):
            raise ValueError(f"Metal command buffers do not account for all dispatches in {raw}")
        tracks, slices, aggregates = metal_events(capture, prefix.with_suffix(".raw.tsv"), files, raw)

    trace = {"schema": SCHEMA, "run": {"workload": spec["name"], "tool": "dynamorio",
                                     "manifest": "manifest.json"},
             "tracks": tracks, "slices": [{"id": i, **row} for i, row in enumerate(slices)],
             "flows": [], "aggregates": aggregates}
    note = (
        "This trace shows totals from the first profiled trial. The timing summary includes startup "
        "and covers interleaved native and profiled trials. CPU bytes are decoded operand sizes "
        "multiplied by execution counts. Metal timing is per command buffer; kernel aggregates "
        "have no timestamps or recorded command-buffer membership."
    )
    hashes = {}
    for label, path in (("workload", binary), ("drrun", drrun), ("client", client)):
        with path.open("rb") as handle:
            hashes[label] = hashlib.file_digest(handle, "sha256").hexdigest()
    revision = None
    if (tool / "src/.git").exists():
        revision, _ = execute(["git", "-C", tool / "src", "rev-parse", "HEAD"], "revision")
    metadata = {"display_name": "DynamoRIO", "commands": commands,
                "version": version.strip(), "mode": mode,
                "environment": env, "binary_sha256": hashes["workload"],
                "input_sha256s": hashes, "source_revision": revision.strip() if revision else None,
                "identity": identity, "note": note,
                "timing_ns": {key: {"samples": times, "min": min(times), "median": median(times)}
                              for key, times in samples.items()}}
    return validate(trace), metadata
