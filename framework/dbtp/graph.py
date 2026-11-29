# SPDX-License-Identifier: MIT
"""Infer buffer dependencies from an ordered sequence of verified kernel launches."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import re

from .gpu.model import calibration_for, load_model, shared_kernel_prefix, short_name
from .symbols import vscode


UNCERTAIN_EDGES = {"?", "possible"}


@dataclass(frozen=True)
class Binding:
    buffer: str
    offset: int
    length: int
    argument: int
    access: str = "unknown"
    source_line: int | None = None
    extent: str = "exact"
    argument_name: str | None = None

    def __post_init__(self):
        if self.offset < 0 or self.length <= 0 or self.argument < 0:
            raise ValueError("Expected a nonnegative offset and argument and a positive binding length")
        if self.access not in {"read", "write", "read_write", "constant", "unknown"}:
            raise ValueError(f"Unsupported buffer access {self.access!r}")


@dataclass(frozen=True)
class Launch:
    name: str
    bindings: tuple[Binding, ...]
    replay_ns: int | None = None
    source: Path | None = None
    source_line: int | None = None
    slice_id: int | None = None
    round: int | None = None
    indirect: bool = False
    intensity: float | None = None
    replay_bounds: tuple[int, int] | None = None
    model: tuple[tuple[int, int, int], ...] = ()
    kind: str = "dispatch"
    short_name: str = ""
    replay_method: str = "isolated"
    command_buffer: int | None = None
    untimed: str | None = None
    pipeline_id: str | None = None
    grid: tuple = ()
    bindings_available: bool = True
    group: tuple = ()
    phase: str = "unknown"
    call_site: str | None = None

    def __post_init__(self):
        if self.replay_ns is not None and self.replay_ns <= 0:
            raise ValueError("Replay duration must be positive")


@dataclass(frozen=True)
class Edge:
    before: int
    after: int
    buffer: str
    start: int
    end: int
    kind: str
    before_argument: int
    after_argument: int
    before_line: int | None
    after_line: int | None
    earlier_candidates: int = 0


def source_access(path, digest, function):
    """Resolve explicitly annotated buffer arguments in a verified Metal definition."""
    content = path.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"Kernel source hash mismatch for {path}")
    source = content.decode()
    # Keep offsets stable so source links survive multiline comments.
    clean = re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m[0]), source, flags=re.S)
    signature = re.search(r"(?:\bkernel|\[\[kernel\]\])\s+\w+\s+" + re.escape(function) + r"\s*\(", clean)
    if not signature:
        return None, {}
    start = signature.end()
    depth = 1
    for end in range(start, len(clean)):
        depth += (clean[end] == "(") - (clean[end] == ")")
        if not depth:
            break
    else:
        return None, {}
    if not re.match(r"\s*\{", clean[end + 1:]):
        return None, {}
    args = {}
    previous = start
    for slot in re.finditer(r"\[\[\s*buffer\s*\(\s*(\d+)\s*\)\s*\]\]", clean[start:end]):
        at = start + slot.start()
        decl = clean[previous:at].rsplit(",", 1)[-1].strip()
        if re.search(r"\bdevice\b", decl):
            # Pointer-level const says nothing about writes to the pointee.
            access = "read" if re.search(r"\bconst\b", decl.split("*", 1)[0]) else "write"
        elif re.search(r"\bconstant\b", decl):
            access = "constant"
        else:
            access = "unknown"
        name = re.search(r"\b([A-Za-z_]\w*)$", decl)
        args[int(slot[1])] = access, clean.count("\n", 0, at)+1, name[1] if name else None
        previous = start + slot.end()
    return clean.count("\n", 0, signature.start())+1, args


def dependency_edges(launches):
    # Partition each buffer at every recorded boundary, so partial overwrites
    # replace the most recent writer only for the bytes actually overwritten.
    accesses = defaultdict(list)
    for index, launch in enumerate(launches):
        for binding in launch.bindings:
            if binding.access != "constant":
                accesses[binding.buffer].append((index, binding))
    spans = defaultdict(list)
    for buffer, records in accesses.items():
        boundaries = sorted({p for _, b in records for p in (b.offset, b.offset + b.length)})
        slot = {value: i for i, value in enumerate(boundaries)}
        segments = [defaultdict(list) for _ in boundaries[1:]]
        for index, b in records:
            for i in range(slot[b.offset], slot[b.offset + b.length]):
                segments[i][index].append(b)
        for i, segment in enumerate(segments):
            writer = None
            readers = {}
            unknown = {}
            def add(prior, current, kind):
                left, a = prior
                right, b = current
                key = (left, right, buffer, kind, a.argument, b.argument, a.source_line, b.source_line)
                ranges = spans[key]
                if ranges and ranges[-1][1] == boundaries[i]:
                    ranges[-1][1] = boundaries[i+1]
                elif not ranges or ranges[-1][0] != boundaries[i]:
                    ranges.append([boundaries[i], boundaries[i+1]])
            for index, bindings in segment.items():
                read = next((b for b in bindings if b.access in {"read", "read_write"}), None)
                write = next((b for b in bindings if b.access in {"write", "read_write"}), None)
                unresolved = next((b for b in bindings if b.access == "unknown"), None)
                if unresolved:
                    candidates = {**readers, **unknown}
                    if writer:
                        candidates[writer[0]] = writer
                    for prior in candidates.values():
                        add(prior, (index, unresolved), "?")
                    unknown[index] = index, unresolved
                if read or write:
                    for prior_index, prior in unknown.items():
                        if prior_index != index:
                            add(prior, (index, read or write), "?")
                if read and writer:
                    add(writer, (index, read), "RAW")
                if write:
                    if writer:
                        add(writer, (index, write), "WAW")
                    for prior in readers.values():
                        add(prior, (index, write), "WAR")
                    writer = index, write
                    readers.clear()
                elif read:
                    readers[index] = index, read
    edges = [Edge(a, b, buf, start, end, kind, ai, bi, al, bl)
             for (a, b, buf, kind, ai, bi, al, bl), ranges in spans.items()
             for start, end in ranges]
    return sorted(edges, key=lambda e: (e.before, e.after, e.kind, e.buffer, e.start,
                                        e.before_argument, e.after_argument))


def graph_library():
    try:
        import networkx as nx
    except ModuleNotFoundError as error:
        raise ValueError("Graph rendering requires NetworkX from framework/requirements-graph.txt") from error
    return nx


def graph_library_metadata():
    from importlib.metadata import distribution

    nx = graph_library()
    record = distribution("networkx").read_text("RECORD")
    lock = Path(__file__).resolve().parents[1] / "requirements-graph.txt"
    return {"version": nx.__version__, "installed_record_sha256": sha256(record.encode()).hexdigest(),
            "requirements_sha256": sha256(lock.read_bytes()).hexdigest()}


def launch_dag(launches, edges):
    nx = graph_library()
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(launches)))
    graph.add_edges_from(sorted({(e.before, e.after) for e in edges if e.kind not in UNCERTAIN_EDGES}))
    return graph


def schedule(launches, edges):
    nx = graph_library()
    graph = launch_dag(launches, edges)
    generations = list(nx.topological_generations(graph))
    depth = [0] * len(launches)
    for i, layer in enumerate(generations):
        for index in layer:
            depth[index] = i
    ready = {i: len(layer) for i, layer in enumerate(generations)}
    complete = all(launch.replay_ns is not None or launch.kind == "copy" for launch in launches)
    if not complete:
        return dict(depth=depth, ready=ready, critical=[], critical_ns=None, parallelism=None)

    duration = [launch.replay_ns or 0 for launch in launches]
    weighted = nx.DiGraph()
    weighted.add_nodes_from([-1, *graph.nodes])
    weighted.add_weighted_edges_from((-1, index, duration[index]) for index in graph if not graph.in_degree(index))
    weighted.add_weighted_edges_from((before, after, duration[after]) for before, after in graph.edges)
    critical = [i for i in nx.dag_longest_path(weighted, topo_order=[-1, *graph.nodes]) if i != -1]
    peak = sum(duration[index] for index in critical)
    return dict(depth=depth, ready=ready, critical=critical, critical_ns=peak,
                parallelism=sum(duration) / peak if peak else None)


def launch_signature(launch):
    return launch.pipeline_id or launch.name, launch.grid


def repeated_layers(launches):
    names = [launch_signature(launch) for launch in launches]
    blocks = []
    i = 0
    while i + 3 < len(names):
        matches = []
        for size in range(2, (len(names)-i)//2+1):
            unit = names[i:i+size]
            if len(set(unit)) < 2:
                continue
            end = i+size
            while names[end:end+size] == unit:
                end += size
            if end >= i+2*size:
                matches.append((end-i, -size))
        if not matches:
            i += 1
            continue
        length, negative_size = max(matches)
        blocks.append((i, -negative_size, length//-negative_size))
        i += length
    return blocks


def layer_segments(launches, model=None):
    """Identify repeated blocks and their repeated sub-units in launch order."""
    rule = model.data.get("layer") if model else None
    layers = []
    groups = repeated_layers(launches)
    for group, (start, size, count) in enumerate(groups, 1):
        if rule and (size, count) == (rule["size"], rule["count"]):
            offsets = [i + 1 - start for i in range(start, start + size)
                       if re.search(rule["marker_pattern"], launches[i].name)][rule["stride"]-1::rule["stride"]]
            if offsets == rule["offsets"]:
                for block in range(count):
                    base = start + block * size
                    for first, last, kind in zip([0, *offsets], offsets, rule["kinds"]):
                        layers.append((base + first, base + last, kind))
                continue
        nested = repeated_layers(launches[start:start + size])
        for block in range(count):
            base = start + block * size
            # Several repeated groups would otherwise share the labels "Block 1", "Block 2", ...
            label = (f"Group {group} block {block + 1}" if len(groups) > 1 else f"Block {block + 1}") + f" ({size} launches)"
            if not nested:
                layers.append((base, base + size, label))
                continue
            boundaries = {0, size}
            for first, unit, repeats in nested:
                boundaries.update(first + i * unit for i in range(repeats + 1))
            ordered = sorted(boundaries)
            layers.extend((base + first, base + last, f"{label} · part {part}")
                          for part, (first, last) in enumerate(zip(ordered, ordered[1:]), 1))
    return layers


UNIT_LABEL = re.compile(r"(?:Group (\d+) )?Block \d+ \(\d+ launches\)(?: · part (\d+))?$")
GAP_PLACES = {"Prologue": "in prologue", "Between blocks": "between blocks", "Epilogue": "in epilogue",
              "Command buffer": "in command buffer"}


def unit_name(kind):
    """Name a repeated unit without its copy number, so copies share role names but units do not."""
    match = UNIT_LABEL.match(kind)
    if not match:
        return kind
    group, part = match.groups()
    return (f"group {group} " if group else "") + "block" + (f" part {part}" if part else "")


def layer_annotations(launches, layers, model=None):
    config = model.data if model else {}
    annotations = {}
    roles_by_kind = config.get("roles", {})
    for layer, (start, end, kind) in enumerate(layers):
        roles = roles_by_kind.get(kind, ())
        label = f"L{layer} {kind}" if roles else kind
        for slot, index in enumerate(range(start, end)):
            label_name = launches[index].short_name or short_name(launches[index].name)
            role = roles[slot] if slot < len(roles) else f"{label_name} #{slot + 1} of {unit_name(kind)}"
            annotations[index] = (label, role)
    first, last = (layers[0][0], layers[-1][1]) if layers else (0, 0)
    gaps = [(0, first, "Prologue"), (first, last, "Between blocks"),
            (last, len(launches), "Epilogue")] if layers else [(0, len(launches), "Command buffer")]
    for start, end, label in gaps:
        roles = config.get(label.lower() + "_roles", ())
        for slot, index in enumerate(range(start, end)):
            name = launches[index].short_name or short_name(launches[index].name)
            if index not in annotations:
                # Default names carry their section, so a prologue launch never merges with a block role.
                annotations[index] = (label, roles[slot] if slot < len(roles)
                                      else f"{name} #{slot + 1} {GAP_PLACES[label]}")
    if layers and config.get("last_layer_final_role"):
        final = layers[-1][1] - 1
        annotations[final] = (annotations[final][0], config["last_layer_final_role"])
    patterns = config.get("role_patterns", {})
    for index, (label, role) in annotations.items():
        if role in patterns and not re.search(patterns[role], launches[index].name):
            annotations[index] = (label, role + "?")
    return annotations


WITHDRAWN = "withdrawn: capture binding bug, recapture pending"


def ambiguous_capture(capture):
    for row in capture.get("sequence", ()):
        buffers = {binding["index"] for binding in row.get("buffers", ())}
        if any(item["index"] in buffers for item in row.get("constants", ())):
            return True
    return False


# A replayed case times a launch only if the launch does about the same work; beyond this FLOP ratio
# (for example 29 prefill rows against a 1-row replay with the same grid) the replay time is not reused.
REPLAY_WORK_TOLERANCE = 2.0


def launch_phase(frames, phase_frames):
    """Name the phase of a launch from its CPU stack, innermost matching frame first."""
    for frame in frames or ():
        for phase, pattern in phase_frames.items():
            if re.search(pattern, frame):
                return phase
    return "unknown"


def modeled_work(model, name, grid, phase, constants=()):
    """Return the cost model's (FLOPs, bytes read, bytes written) for this exact launch, or None."""
    if not model.cost or len(grid) != 3:
        return None
    inline = {c["index"]: bytes.fromhex(c["hex"]) for c in constants if c.get("hex")}
    estimate = model.cost(name, tuple(grid), {"function": name, "constants": inline,
                                              "phase": None if phase == "unknown" else phase})
    return tuple(estimate[:3]) if estimate else None


def read_frida_rounds(path, replay=None, *, model=None, timings=None, untimed=None, calibration=None, capture_data=None):
    """Load complete command buffers from a Frida graph-mode capture."""
    import json

    if capture_data is None:
        from tempfile import TemporaryDirectory
        from .gpu.reflection import reflected_capture

        with TemporaryDirectory() as directory:
            capture_data = reflected_capture(path, Path(directory))
    capture = capture_data
    if capture.get("schema") == "dbtp.capture/2" and any(
        "bindings_available" not in record
        for record in capture.get("sequence", ())
        if record.get("kind", "dispatch") == "dispatch"
    ):
        raise ValueError("Version-2 Metal graphs require a capture filtered by offline reflection")
    withdraw = ambiguous_capture(capture)
    calibration = calibration or {}
    if withdraw and replay is None:
        timings = {}
    model = model or load_model(None)
    timings = timings or {}
    untimed = untimed or {}
    recipes = defaultdict(list)
    metrics = defaultdict(set)
    if replay is not None:
        profile = json.loads(replay.read_text())
        for case, result in zip(profile["cases"], profile["results"]):
            if case.get("phase", "decode") == calibration.get("replay_phase", "decode") or (
                    not model.data and case.get("phase") != "peak"):
                if all(isinstance(case.get(k), int) for k in ("flops", "read_bytes", "write_bytes")):
                    metrics[case["name"]].add(tuple(case[k] for k in ("flops", "read_bytes", "write_bytes")))
                if result and result.get("stage_median_s", 0) > 0:
                    recipes[case["name"]].append((case, round(result["stage_median_s"] * 1e9)))
    sources = {}
    sources_by_id = {}
    pipeline_names = {}
    site_frames = {}
    phase_frames = model.data.get("phase_frames", {})
    replay_phase = calibration.get("replay_phase", "decode")
    for kernel in capture["kernels"]:
        name = kernel["function"]
        for site in kernel.get("call_sites") or ():
            if site.get("id"):
                site_frames[site["id"]] = site.get("frames", ())
        file = kernel.get("source_file")
        digest = kernel.get("source_sha256")
        source = (path.parent / file).resolve() if file and digest else None
        if source and (not source.is_relative_to(path.parent.resolve()) or not source.is_file()):
            source = None
        line, access = source_access(source, digest, name) if source else (None, {})
        access = dict(access)
        for arg in kernel.get("arguments") or ():
            if arg.get("type") not in (0, "buffer") or arg["index"] in access:
                continue
            # Reflection exposes permitted access. A read-write pointer alone proves neither operation.
            mode = {0: "read", 2: "write", "read_only": "read", "write_only": "write",
                    "readOnly": "read", "writeOnly": "write", "read": "read", "write": "write"}
            access[arg["index"]] = mode.get(arg.get("access"), "unknown"), None, arg.get("name")
        indirect = any(shape["kind"] == "indirect" for shape in kernel.get("shapes", ()))
        sources[name] = (source if line else None, line, access, indirect)
        if kernel.get("pipeline_id"):
            pipeline_names[kernel["pipeline_id"]] = name
            sources_by_id[kernel["pipeline_id"]] = sources[name]

    prefix = "" if model.data else shared_kernel_prefix(sources)
    rounds = defaultdict(list)
    for sequence_index, record in enumerate(capture.get("sequence", ())):
        cb = record["cb"]
        kind = record.get("kind", "dispatch")
        if kind == "copy":
            size = record["size"]
            bindings = tuple(Binding(record[buffer], record[f"{buffer}_offset"], size, argument, access,
                                     argument_name=buffer)
                             for argument, (buffer, access) in enumerate((("src", "read"), ("dst", "write"))))
            rounds[cb].append(Launch(f"copy {size:,} B", bindings, replay_ns=record.get("replay_ns"),
                                     round=cb, kind=kind))
            continue
        if kind == "exec_icb":
            rounds[cb].append(Launch("Execute indirect command buffer", (), round=cb, indirect=True, kind=kind))
            continue
        if kind != "dispatch":
            raise ValueError(f"Unknown sequence entry kind {kind!r}")
        pipeline_id = record.get("pipeline_id")
        name = pipeline_names.get(pipeline_id) or record.get("pipeline") or pipeline_id or "<unresolved>"
        if name not in sources and len(name) == 127:
            matches = [candidate for candidate in sources if candidate.startswith(name)]
            if len(matches) == 1:
                name = matches[0]
        origin = sources_by_id.get(pipeline_id) or sources.get(name, (None, None, {}, False))
        source, line, access, indirect = origin
        constants = {c["index"] for c in record.get("constants", ())}
        bindings = []
        phase = launch_phase(site_frames.get(record.get("call_site")), phase_frames)
        candidates = recipes[name]
        if "grid" in record and "group" in record:
            candidates = [(case, ns) for case, ns in candidates
                          if case["grid"] == record["grid"] and case["group"] == record["group"]]
        if phase not in ("unknown", replay_phase):
            # The replay measured another phase's launch; its bindings and work can differ.
            candidates = []
        case, replay_ns = candidates[0] if len(candidates) == 1 else ({}, None)
        # Model this exact launch from its grid and inline constants; never borrow another shape's cost.
        work = modeled_work(model, name, record["grid"], phase, record.get("constants", ())) if record.get("grid") else None
        if work and case and isinstance(case.get("flops"), int) and case["flops"] > 0 and work[0] > 0:
            if max(work[0], case["flops"]) / min(work[0], case["flops"]) > REPLAY_WORK_TOLERANCE:
                case, replay_ns = {}, None
        ranges = case.get("buffers", ())
        durations = [duration for _, duration in candidates]
        bounds = (min(durations), max(durations)) if len(durations) > 1 else None
        for buffer in () if withdraw else record.get("buffers", ()):
            index = buffer["index"]
            size, offset = buffer.get("buffer_length", buffer.get("length")), buffer["offset"]
            if size <= offset or (line and index not in access):
                continue
            usage, argument_line, argument_name = access.get(index, ("unknown", None, None))
            if usage == "unknown" and index in constants:
                continue
            # Metal reports the allocation length, including bytes before the offset.
            span = buffer.get("range_length")
            extent = "exact" if span else "unknown"
            if span is None and index < len(ranges) and type(ranges[index]) is int and 0 < ranges[index] <= size - offset:
                span, extent = ranges[index], "modeled"
            if span is None and model.write_extent and usage in {"write", "read_write"}:
                modeled = model.write_extent(name, tuple(record.get("grid") or ()), index)
                if type(modeled) is int and 0 < modeled <= size - offset:
                    span, extent = modeled, "modeled"
            if buffer["id"] in calibration.get("unknown_writes", ()) and usage in {"write", "read_write"}:
                usage = "unknown"
            bindings.append(Binding(buffer["id"], offset, span or size - offset, index, usage, argument_line,
                                    extent, argument_name))
        observed = timings.get(str(sequence_index))
        if work:
            selected_metrics = {work}
        elif case and all(isinstance(case.get(k), int) for k in ("flops", "read_bytes", "write_bytes")):
            selected_metrics = {tuple(case[k] for k in ("flops", "read_bytes", "write_bytes"))}
        elif record.get("grid"):
            selected_metrics = set()
        else:
            selected_metrics = metrics[name]
        rounds[cb].append(Launch(name, tuple(bindings), replay_ns=observed or replay_ns, source=source,
                                 source_line=line, round=cb, indirect=indirect, replay_bounds=bounds,
                                 model=tuple(sorted(selected_metrics)) if model.cost else (),
                                 short_name=short_name(name, model, prefix), replay_method="zero data" if observed else "isolated",
                                 untimed=untimed.get(str(sequence_index)) or (WITHDRAWN if withdraw and replay is None else None),
                                 pipeline_id=pipeline_id, grid=tuple(record.get("grid") or ()),
                                 bindings_available=record.get("bindings_available", True),
                                 group=tuple(record.get("group") or ()), phase=phase,
                                 call_site=record.get("call_site")))
    buffers = {cb["seq"]: cb for cb in capture["command_buffers"]}
    for cb, launches in sorted(rounds.items()):
        buffer = buffers.get(cb)
        if not buffer or sum(launch.kind == "dispatch" for launch in launches) != buffer["launches"]:
            continue
        start, end = buffer.get("gpu_start_s"), buffer.get("gpu_end_s")
        elapsed = round((end - start) * 1e9) if start is not None and end is not None and end > start else None
        yield cb, elapsed, launches


def repeating_buffer_period(signatures):
    for start in range(len(signatures) - 1):
        if len(set(signatures[start:])) == 1:
            # Every remaining command buffer runs the same launches: a period of one.
            return start, 1, len(signatures)
        for period in range(2, (len(signatures) - start) // 2 + 1):
            unit = signatures[start:start + period]
            if len(set(unit)) == 1:
                continue
            if all(signatures[i] == unit[(i - start) % period] for i in range(start, len(signatures))):
                return start, period, len(signatures) - (len(signatures) - start) % period
    return None


def logical_steps(buffers, boundary):
    """Return labelled steps and preserve each launch's actual command buffer."""
    def by_buffer(note):
        return buffers, note, {cb: f"CB {cb}" for cb, _, _ in buffers}

    if boundary == "cb" or not buffers:
        return by_buffer("Each command buffer is one step.")
    if any(right[0] != left[0] + 1 for left, right in zip(buffers, buffers[1:])):
        return by_buffer("The ordered capture has gaps. Showing the available command buffers individually.")
    elapsed = {cb: ns for cb, ns, _ in buffers}
    groups = []
    if boundary:
        marker = re.compile(boundary)
        pending = []
        hits = 0
        for cb, _, launches in buffers:
            for launch in launches:
                pending.append(launch)
                if launch.kind == "dispatch" and marker.search(launch.name):
                    groups.append((pending, f"Step {hits + 1}"))
                    pending = []
                    hits += 1
        if hits:
            if pending:
                groups.append((pending, "Incomplete step"))
            note = f"{hits} logical steps ended at kernel pattern {boundary!r}."
            if pending:
                note += " The captured tail is incomplete."
        else:
            return by_buffer(f"Kernel pattern {boundary!r} was absent. Showing one command buffer per step.")
    else:
        signatures = [tuple(launch_signature(launch) for launch in launches) for _, _, launches in buffers]
        match = repeating_buffer_period(signatures)
        if match is None:
            return by_buffer("No repeating group of command buffers was detected. Showing one command buffer per step.")
        start, period, end = match
        if period == 1:
            # Grouping identical command buffers in ones adds nothing; keep their own numbers.
            return by_buffer(f"All {len(buffers) - start} command buffers"
                             + (f" after the first {start}" if start else "")
                             + " run the same launch sequence. Each command buffer is one step.")
        if start:
            groups.append(([launch for _, _, launches in buffers[:start] for launch in launches], "Capture prefix"))
        for offset in range(start, end, period):
            unit = buffers[offset:offset + period]
            groups.append(([launch for _, _, launches in unit for launch in launches], f"Step {(offset - start) // period + 1}"))
        if end < len(buffers):
            groups.append(([launch for _, _, launches in buffers[end:] for launch in launches], "Capture tail"))
        note = f"Inferred logical steps from repeated groups of {period} command buffers."
    memberships = Counter(cb for launches, _ in groups for cb in {launch.round for launch in launches})
    steps = []
    for step, (launches, label) in enumerate(groups):
        cbs = {launch.round for launch in launches}
        duration = sum(elapsed[cb] for cb in cbs) if all(elapsed[cb] and memberships[cb] == 1 for cb in cbs) else None
        steps.append((step, duration, [replace(launch, command_buffer=launch.round, round=step) for launch in launches]))
    return steps, note, dict(enumerate(label for _, label in groups))


def capture_edges(launches):
    """Track the most recent producer with a supported overlap per read."""
    writers = defaultdict(list)
    for after, launch in enumerate(launches):
        for b in launch.bindings:
            if b.access not in {"read", "read_write", "unknown"}:
                continue
            candidates = iter(reversed(writers[b.buffer]))
            for before, a in candidates:
                start = max(a.offset, b.offset)
                end = min(a.offset + a.length, b.offset + b.length)
                if start >= end:
                    continue
                if "unknown" in (a.access, b.access):
                    kind = "?"
                elif a.offset == b.offset:
                    # Same start offset proves overlap at the first byte only, whatever the extents say.
                    kind, end = "same start", start + 1
                elif a.extent != "unknown" and a.offset <= b.offset < a.offset + a.length:
                    # An unknown read length still proves an access at its first byte.
                    if b.extent == "unknown":
                        end = start + 1
                    kind = "modeled range" if "modeled" in (a.extent, b.extent) else "exact range"
                elif "unknown" in (a.extent, b.extent):
                    kind = "possible"
                else:
                    kind = "modeled range" if "modeled" in (a.extent, b.extent) else "exact range"
                earlier = 0
                if kind in UNCERTAIN_EDGES:
                    earlier = sum(max(prior.offset, b.offset) < min(prior.offset + prior.length, b.offset + b.length)
                                  for _, prior in candidates)
                yield Edge(before, after, b.buffer, start, end, kind,
                           a.argument, b.argument, a.source_line, b.source_line, earlier)
                break
        for binding in launch.bindings:
            if binding.access in {"write", "read_write", "unknown"}:
                writers[binding.buffer].append((after, binding))


# Viz guide §2: five density bins relative to the ridge, <1/64 · 1/64–1/8 · 1/8–1/2 · 1/2–2 · >2 × ridge.
DENSITY_LIMITS = (1 / 64, 1 / 8, 1 / 2, 2)
# The viz guide's measured ridge (13.31 TFLOP/s ÷ 450.4 GB/s, FP32 FMA), used only when a run has no peaks.
GUIDE_RIDGE = 29.6
# Average glyph advance of the system sans, in em, for fitting labels into nodes.
GLYPH_EM = 0.56
# Stands for the step number in step templates that several identical steps share.
CB = "@CB@"


def run_ridge(calibration):
    """Ridge point in FLOP/B from the run's measured peaks, as the timeline computes it."""
    gflops, gbs = (calibration or {}).get("peak_gflops"), (calibration or {}).get("peak_gbs")
    if gflops and gbs:
        return gflops / gbs, f"{gflops / 1000:.2f} TFLOP/s ÷ {gbs:g} GB/s, measured peaks"
    return GUIDE_RIDGE, "the viz guide's reference ridge; this run records no peaks"


def density_fill(launches, ridge):
    bins = {1 + sum(f / (r + w) >= ridge * limit for limit in DENSITY_LIMITS)
            for launch in launches for f, r, w in launch.model if r + w}
    return f"d{next(iter(bins))}" if len(bins) == 1 else "axis"


def fit_label(text, width, size=13):
    room = int(width / (size * GLYPH_EM))
    if room < 2:
        return ""
    return text if len(text) <= room else text[:room - 1].rstrip() + "…"


def detail_label(name, width):
    """The full short name at 90px or wider, the family at 28–90px, nothing narrower (viz guide §4)."""
    if width >= 90:
        return fit_label(name, width - 8)
    if width >= 28:
        return fit_label(re.split(r"[ _]", name, maxsplit=1)[0], width - 8)
    return ""


def node_open(index, label, extra=""):
    from html import escape

    return (f'<g class="node" tabindex="0" role="button" data-card="card-{CB}-{index}" '
            f'aria-label="{escape(label, quote=True)}"{extra}>')


def source_url(launch):
    location = dict(file=launch.source.resolve().as_posix(), line=launch.source_line) if launch.source else None
    return vscode(location) or None


def step_ranges(numbers, noun="CB"):
    spans = []
    for number in sorted(numbers):
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    text = ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in spans)
    count = len(numbers)
    return f"{noun} {text}" + (f" ({count} {'steps' if noun != 'CB' else 'command buffers'})" if count > 1 else "")


def launch_card(launches, i, sections, annotations, inputs, missing, ridge, timeline, binding_base=0):
    """The hover card of one launch: value first, label after, a source tag on every number."""
    from html import escape

    launch = launches[i]
    label = launch.short_name or short_name(launch.name)
    parts = [f"<strong>Launch {i} · {escape(label)}</strong>"]
    if i in annotations:
        parts.append(f"<p>{escape(' · '.join(annotations[i]))} (position-derived)</p>")
    operation = "GPU kernel" if launch.kind == "dispatch" else "Metal operation"
    parts.append(f"<p>{operation} · <code>{escape(launch.name)}</code></p>")
    if launch.replay_ns:
        tag = "replayed (zero data)" if launch.replay_method == "zero data" else f"replayed · {launch.replay_method}"
        parts.append(f"<p>{launch.replay_ns / 1000:,.2f} µs [{tag}]</p>")
    elif launch.replay_bounds:
        low, high = launch.replay_bounds
        parts.append(f"<p>{low / 1000:,.2f}–{high / 1000:,.2f} µs [replayed · range over matching cases]</p>")
    else:
        parts.append("<p>Replay time unavailable" + (f" · {escape(launch.untimed)}" if launch.untimed else "") + "</p>")
    # Work can differ between steps that share this card (attention grows with the context); the page
    # replaces this block when the step's own model differs.
    work = []
    for flops, read, written in launch.model:
        work.append(f"<p>{flops:,} FLOPs [modeled] · {read:,} B read [modeled] · {written:,} B written [modeled]</p>")
        if read + written:
            value = flops / (read + written)
            ratio = value / ridge
            work.append(f"<p>{value:.3g} FLOP/B [modeled] · {'memory' if ratio < 1 else 'compute'}-bound "
                        f"({ratio:.2g}× ridge)</p>")
    if not launch.model and launch.kind == "dispatch":
        work.append("<p>Work and traffic unavailable</p>")
    parts.append(f'<div data-m="{i}">' + "".join(work) + "</div>")
    if launch.grid:
        parts.append(f"<p>Grid {' × '.join(map(str, launch.grid))}"
                     + (f" · group {' × '.join(map(str, launch.group))}" if launch.group else "")
                     + f" · phase {escape(launch.phase)}</p>")
    if launch.indirect:
        parts.append("<p>Indirect access · dependencies may be incomplete</p>")
    links = []
    if launch.source:
        parts.append(f"<p>{escape(launch.source.name)}:{launch.source_line}</p>")
        links.append(f'<a href="{escape(source_url(launch))}">Kernel source ↗</a>')
    links.append(f'<a href="#cb{CB}-{i}">Launch row</a>')
    if timeline and launch.kind == "dispatch":
        links.append(f'<a href="timeline.html?round={CB}&amp;launch={i}">Timeline ↗</a>')
    parts.append('<p class="links">' + " · ".join(links) + "</p>")
    rows = "".join(f"<li>From launch {before} · {escape(launches[before].short_name or short_name(launches[before].name))}"
                   f" · {escape(sections[before])}</li>" for before in sorted(inputs.get(i, ())))
    if i in missing:
        rows += "<li>? No producer captured for one input</li>"
    if rows:
        parts.append(f"<h3>Inputs across sections</h3><ul>{rows}</ul>")
    # Buffer ids and offsets differ between otherwise identical steps; the page fills these slots per step.
    arguments = "".join(f"<li>{escape(b.argument_name or f'Arg {b.argument}')} · {escape(b.access)} · "
                        f'<span data-b="{binding_base + n}"></span></li>' for n, b in enumerate(launch.bindings))
    if arguments:
        parts.append(f"<ul>{arguments}</ul>")
    return f'<template id="card-{CB}-{i}">' + "".join(parts) + "</template>"


def dependency_diagram(launches, edges, stats, start, end, sections, missing, ridge):
    from html import escape

    levels = stats["depth"][start:end]
    step = min(150, 995 / (max(levels) - min(levels) + 1))
    lanes = Counter()
    points = {}
    for i in range(start, end):
        level = stats["depth"][i] - min(levels)
        width = max(6, min(step - 6, replay_weight(launches[i]) / 360))
        points[i] = (26 + level * step, 40 + lanes[level] * 26, width)
        lanes[level] += 1
    critical = set(zip(stats["critical"], stats["critical"][1:]))
    on_path = set(stats["critical"])
    pairs = defaultdict(list)
    boundary = defaultdict(set)
    for edge in edges:
        if edge.before in points and edge.after in points:
            pairs[edge.before, edge.after].append(edge)
        elif edge.before < start and edge.after in points:
            boundary[edge.after].add(edge.before)
    lines = []
    for after in sorted(boundary.keys() | (missing.keys() & points.keys())):
        x, y, _ = points[after]
        end_y = y + 9
        for before in sorted(boundary[after]):
            origin = escape(launches[before].short_name or short_name(launches[before].name))
            label = f"← launch {before} {origin} ({escape(sections[before])})"
            lines.append(f'<a href="#cb{CB}-{before}"><title>{label}</title>'
                         f'<path d="M{x-14} {end_y-6} L{x} {end_y}" stroke="var(--ink2)" fill="none"/></a>')
        if after in missing:
            lines.append(f'<a href="#{missing[after]}"><title>No producer captured for launch {after}</title>'
                         f'<text x="{x-19}" y="{end_y-4}">?</text>'
                         f'<path d="M{x-14} {end_y} H{x}" stroke="var(--ink2)" stroke-width="2"/></a>')
    for (before, after), pair in sorted(pairs.items(), key=lambda item: item[0] in critical):
        x, y, width = points[before]
        a, b, _ = points[after]
        emphasized = (before, after) in critical
        # Viz guide §4b C: with a critical path shown, other edges recede to --deemph; otherwise --ink2 (≥3:1).
        color = "var(--ink2)" if emphasized or not critical else "var(--deemph)"
        dotted = ' stroke-dasharray="1 3"' if all(e.kind == "modeled range" for e in pair) else ""
        y, b = y + 9, b + 9
        path = f"M{x+width} {y} L{a} {b}"
        if stats["depth"][after] - stats["depth"][before] > 1 or a <= x + width:
            apex = max(4, min(y, b) - 51)
            path = f"M{x+width} {y} C{x+width} {apex} {a} {apex} {a} {b}"
        kinds = ", ".join(sorted({e.kind for e in pair}))
        lines.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{2 if emphasized else 1}"{dotted}>'
                     f'<title>{len({e.buffer for e in pair})} buffers · {kinds}</title></path>')
        if all(e.kind in UNCERTAIN_EDGES for e in pair):
            lines.append(f'<text x="{a-8}" y="{b-6}">?</text>')
    for i, (x, y, width) in points.items():
        launch = launches[i]
        label = launch.short_name or short_name(launch.name)
        fill = density_fill([launch], ridge)
        stroke = ' stroke="var(--ink)" stroke-width="2"' if i in on_path else ""
        if launch.kind == "copy":
            fill, stroke = "none", ' stroke="var(--ink2)" stroke-width="1"'
        inside = detail_label(label, width)
        text = (f'<text x="{x+4}" y="{y+13}" class="label on-{fill}">{escape(inside)}</text>' if inside else
                f'<text x="{x}" y="{y-7}" class="label">{escape(label)}</text>' if end - start <= 4 else "")
        lines.append(node_open(i, f"Launch {i} · {label}")
                     + f'<rect x="{x}" y="{y}" width="{width}" height="18" rx="3" fill="var(--{fill})"{stroke}/>'
                     + text + "</g>")
    width = max(x + w + 14 for x, _, w in points.values())
    height = max(y + 32 for _, y, _ in points.values())
    return (f'<div class="diagram"><svg viewBox="0 0 {max(1050, width)} {height}" role="group" '
            f'aria-label="Launch dependencies">' + "".join(lines) + "</svg></div>")


def layer_diagram(launches, edges, stats, start, end, title, annotations, ridge, input_label=None):
    """Show one layer large: every node labelled with its number, role and kernel, and a key below."""
    from html import escape

    first_level = min(stats["depth"][start:end])
    lanes = defaultdict(list)
    for index in range(start, end):
        lanes[stats["depth"][index] - first_level].append(index)
    width, node_width, node_height, per_row, row_step = 1050, 196, 46, 5, 112
    positions = {}
    y = 57
    for level in sorted(lanes):
        indices = lanes[level]
        # Wrap wide levels so nodes never overlap; dependencies always point to a later level.
        for chunk in range(0, len(indices), per_row):
            row = indices[chunk:chunk + per_row]
            for slot, index in enumerate(row):
                positions[index] = (width / 2 + (slot - (len(row) - 1) / 2) * (width / per_row), y)
            y += row_step
    numbers = {index: n for n, index in enumerate(range(start, end), 1)}
    arguments = {(index, binding.argument): binding.argument_name or f"arg {binding.argument}"
                 for index in positions for binding in launches[index].bindings}
    pairs = defaultdict(set)
    for edge in edges:
        if edge.before in positions and edge.after in positions and edge.kind not in UNCERTAIN_EDGES:
            pairs[edge.before, edge.after].add(
                f"{arguments[edge.before, edge.before_argument]} → {arguments[edge.after, edge.after_argument]}")
    outgoing = Counter(a for a, _ in pairs)
    incoming = Counter(b for _, b in pairs)
    used_out, used_in = Counter(), Counter()
    critical = set(zip(stats["critical"], stats["critical"][1:]))
    paths, labels = [], []
    boundary = next((e for e in edges if e.before == start - 1 and e.after == start and e.kind not in UNCERTAIN_EDGES), None)
    if boundary:
        x, top = positions[start]
        source = next((b.argument_name for b in launches[boundary.before].bindings
                       if b.argument == boundary.before_argument), None)
        if source:
            label = f"in: {source} from {input_label or 'previous unit'}"
            paths.append(f'<path d="M{x} 29 V{top}" stroke="var(--ink2)" fill="none"/>')
            labels.append(f'<text x="{x}" y="21" text-anchor="middle" class="edge-label">{escape(label)}</text>')
    skip = 0
    for (before, after), names in sorted(pairs.items()):
        x1, y1 = positions[before]
        x2, y2 = positions[after]
        used_out[before] += 1
        used_in[after] += 1
        x1 += node_width * (used_out[before] / (outgoing[before] + 1) - .5)
        x2 += node_width * (used_in[after] / (incoming[after] + 1) - .5)
        y1 += node_height
        label_y = y2 - 15 - (used_in[after] - 1) * 15
        if y2 - y1 > row_step:
            side = 12 + 10 * skip if skip % 2 == 0 else width - 12 - 10 * skip
            skip += 1
            path = f"M{x1} {y1} V{y1+8} H{side} V{label_y} H{x2} V{y2}"
            label_x = (side + x2) / 2
        else:
            bend = (y1 + label_y) / 2
            path = f"M{x1} {y1} C{x1} {bend} {x2} {bend} {x2} {y2}"
            label_x = (x1 + x2) / 2
        emphasized = (before, after) in critical
        color = "ink2" if emphasized or not critical else "deemph"
        values = " · ".join(sorted(names))
        paths.append(f'<path d="{path}" stroke="var(--{color})" stroke-width="{2 if emphasized else 1}" fill="none">'
                     f'<title>{escape(values)}</title></path>')
        labels.append(f'<text x="{label_x}" y="{label_y}" text-anchor="middle" class="edge-label">{escape(values)}</text>')
    nodes, key = [], []
    for index, (x, top) in positions.items():
        launch = launches[index]
        kernel = launch.short_name or short_name(launch.name)
        role = annotations[index][1]
        fill = density_fill([launch], ridge)
        number = numbers[index]
        nodes.append(node_open(index, f"{number}. {role} · {kernel} · launch {index}")
                     + f'<rect x="{x-node_width/2}" y="{top}" width="{node_width}" height="{node_height}" rx="4" fill="var(--{fill})"/>'
                     f'<text x="{x}" y="{top+19}" text-anchor="middle" class="label on-{fill}">'
                     f'{escape(fit_label(f"{number}. {role}", node_width - 12))}</text>'
                     f'<text x="{x}" y="{top+37}" text-anchor="middle" class="label on-{fill}">'
                     f'{escape(fit_label(kernel, node_width - 12))}</text></g>')
    for index in range(start, end):
        launch = launches[index]
        timing = (f"{launch.replay_ns / 1000:,.2f}" if launch.replay_ns else
                  "–".join(f"{t / 1000:,.2f}" for t in launch.replay_bounds) if launch.replay_bounds else "—")
        url = source_url(launch)
        link = f'<a href="{escape(url)}">Source ↗</a>' if url else "—"
        key.append(f'<tr><td class="num">{numbers[index]}</td><td>{escape(annotations[index][1])}</td>'
                   f'<td>{escape(launch.short_name or short_name(launch.name))}</td>'
                   f'<td class="num"><a href="#cb{CB}-{index}">{index}</a></td><td class="num">{timing}</td>'
                   f'<td>{link}</td></tr>')
    height = max(top for _, top in positions.values()) + node_height + 18
    return (f'<h3>{escape(title)}</h3><div class="diagram"><svg viewBox="0 0 {width} {height}" role="group" '
            f'aria-label="{escape(title)} dependencies">' + "".join(paths + labels + nodes) + "</svg></div>"
            '<details><summary>Layer table</summary><table><thead><tr><th class="num">#</th><th>Role</th>'
            '<th>Kernel</th><th class="num">Launch</th><th class="num">Replay (µs) [replayed]</th><th>Source</th>'
            '</tr></thead><tbody>' + "".join(key) + "</tbody></table></details>")


def replay_weight(launch):
    return launch.replay_ns or (launch.replay_bounds or (0, 0))[1]


def contract_launches(graph, chosen, durations):
    """Keep nearest visible descendants and the most expensive hidden path per pair."""
    nx = graph_library()
    projected = nx.DiGraph()
    projected.add_nodes_from(sorted(chosen))
    order = list(nx.topological_sort(graph))
    for before in sorted(chosen):
        hidden = {before: (0, 0)}
        for index in order:
            if index not in hidden:
                continue
            elapsed, count = hidden[index]
            for after in graph.successors(index):
                if after in chosen:
                    old = projected.get_edge_data(before, after, {}).get("hidden", (0, 0))
                    projected.add_edge(before, after, hidden=max(old, (elapsed, count)))
                else:
                    candidate = (elapsed + durations[after], count + 1)
                    hidden[after] = max(candidate, hidden.get(after, (0, 0)))
    reduced = nx.transitive_reduction(projected)
    for before, after in reduced.edges:
        reduced[before][after]["hidden"] = projected[before][after]["hidden"]
    return reduced


def role_diagrams(launches, edges, annotations, top, median_ns=None, ridge=GUIDE_RIDGE):
    """Fold repeated layers without treating their cross-layer inputs as cycles.

    Returns the views and, when there are none, the reason."""
    from html import escape

    if not annotations:
        return [], "no position-derived roles for this step"
    nx = graph_library()
    members = defaultdict(list)
    keys = {}
    for index, launch in enumerate(launches):
        _, role = annotations[index]
        key = (launch.name, role)
        members[key].append(index)
        keys[index] = key
    durations = {key: sum(replay_weight(launches[i]) for i in indices)
                 for key, indices in members.items()}
    graph = nx.DiGraph()
    graph.add_nodes_from(members)
    for edge in edges:
        src, dst = annotations[edge.before][0], annotations[edge.after][0]
        before, after = keys[edge.before], keys[edge.after]
        if before != after and (src == dst or src == "Prologue" or dst == "Epilogue"):
            graph.add_edge(before, after)
    if not nx.is_directed_acyclic_graph(graph):
        return [], "folding launches by kernel and role would form a cycle"

    order = sorted(members, key=lambda key: (-durations[key], members[key][0]))
    total = sum(durations.values())
    longest = max(max(durations.values()), 1)
    views = []
    for limit in ("10", "25", "50", "all"):
        chosen = set(order if limit == "all" else order[:int(limit)])
        reduced = contract_launches(graph, chosen, durations)
        positions = {}
        y = 18
        for group in nx.topological_generations(reduced):
            def rank(key):
                parents = [positions[parent][0] for parent in reduced.predecessors(key)]
                return (sum(parents) / len(parents) if parents else 525, key)

            ordered = sorted(group, key=rank)
            for start in range(0, len(ordered), 5):
                row = ordered[start:start+5]
                spacing = 1050 / len(row)
                for slot, key in enumerate(row):
                    width = min(spacing - 12, 175 + 42 * durations[key] / longest)
                    positions[key] = ((slot + .5) * spacing, y, width)
                y += 97

        edges_svg = []
        for before, after in sorted(reduced.edges):
            x, y, _ = positions[before]
            a, b, _ = positions[after]
            _, count = reduced[before][after]["hidden"]
            label = f"Through {count} omitted roles" if count else "Dependency within a layer or at a model boundary"
            dash = ' stroke-dasharray="5 4"' if count else ""
            mid = (y + 60 + b) / 2
            path = f"M{x} {y+60} C{x} {mid} {a} {mid} {a} {b-4}"
            edges_svg.append(f'<path d="{path}" fill="none" stroke="var(--ink2)"{dash} '
                             f'marker-end="url(#role-arrow-{CB}-{limit})"><title>{label}</title></path>')
        nodes = []
        for key, (x, y, width) in positions.items():
            name, role = key
            indices = members[key]
            fill = density_fill([launches[i] for i in indices], ridge)
            elapsed = durations[key]
            kernel = launches[indices[0]].short_name or short_name(name)
            weight = (f"×{len(indices)} · {elapsed / 1e6:.3f} ms · {elapsed / (median_ns or max(total, 1)):.1%}"
                      if elapsed else f"×{len(indices)} · untimed")
            room = width - 10
            nodes.append(node_open(indices[0], f"{role} · {kernel} · {weight}")
                         + f'<rect x="{x-width/2}" y="{y}" width="{width}" height="60" rx="4" fill="var(--{fill})"/>'
                         f'<text x="{x}" y="{y+17}" text-anchor="middle" class="label on-{fill}">{escape(fit_label(role, room))}</text>'
                         f'<text x="{x}" y="{y+35}" text-anchor="middle" class="label on-{fill}">{escape(fit_label(kernel, room))}</text>'
                         f'<text x="{x}" y="{y+52}" text-anchor="middle" class="label on-{fill}">{escape(fit_label(weight, room))}</text></g>')
        height = max(y for _, y, _ in positions.values()) + 75
        coverage = sum(durations[key] for key in chosen) / max(total, 1)
        shown = sum(len(members[key]) for key in chosen)
        views.append(
            f'<div data-top="{limit}" data-rank="role" hidden><p class="rank-summary"><strong>'
            f'Showing {len(chosen)} of {len(members)} roles · {shown} of {len(launches)} launches · '
            + (f'{coverage:.1%} of summed replay time [replayed]' if total else 'replay timing unavailable') + '</strong></p>'
            '<p class="note">Each node combines a kernel and its position-derived role. Node percentages use '
            + (f'the {median_ns/1e6:.3f} ms regular-capture median [measured].' if median_ns else 'summed replay time [replayed].') +
            ' Ambiguous timings use the upper replay bound. Arrows summarize dependencies within layers and at the '
            'model boundaries; layer-to-layer handoffs appear in the layer diagrams. Dashed arrows pass through omitted roles.</p>'
            '<div class="diagram">'
            f'<svg viewBox="0 0 1050 {height}" role="group" aria-label="Dependencies grouped by kernel and role">'
            f'<defs><marker id="role-arrow-{CB}-{limit}" orient="auto" markerWidth="6" markerHeight="6" '
            'refX="5" refY="3"><path d="M0 0 L6 3 L0 6 Z" fill="var(--ink2)"/></marker></defs>'
            + "".join(edges_svg + nodes) + "</svg></div></div>")
    return views, ""


def ranked_diagram(launches, graph, stats, annotations, limit, rank, ridge=GUIDE_RIDGE):
    from html import escape

    nx = graph_library()
    durations = [replay_weight(launch) for launch in launches]
    candidates = stats["critical"] if rank == "critical" else graph.nodes
    chosen = set(sorted((i for i in candidates if durations[i]),
                        key=lambda i: (-durations[i], i))[:limit])
    reduced = contract_launches(graph, chosen, durations)
    coverage = sum(durations[i] for i in chosen) / max(sum(durations), 1)
    title = (f"Showing {len(chosen)} of {len(launches)} launches · {coverage:.1%} of replayed time [replayed]"
             + (" · critical path only" if rank == "critical" else ""))
    heading = f'<p class="rank-summary"><strong>{title}</strong></p>'
    if not chosen:
        return heading + ("<p>No launch on this step's critical path has a replay time.</p>" if rank == "critical"
                          else "<p>No launch in this step has a replay time.</p>")

    generations = list(nx.topological_generations(reduced))
    position_in_layer = {}
    for i, generation in enumerate(generations):
        def barycenter(index):
            neighbors = [position_in_layer[parent] for parent in reduced.predecessors(index)]
            return (sum(neighbors) / len(neighbors) if neighbors else .5, index)
        generations[i] = sorted(generation, key=barycenter)
        position_in_layer.update({index: (j+1)/(len(generation)+1)
                                  for j, index in enumerate(generations[i])})

    columns = 4
    positions = {}
    band_y = 24
    for idx in range(0, len(generations), columns):
        band = generations[idx:idx+columns]
        for col, nodes in enumerate(band):
            for row, index in enumerate(nodes):
                width = 200 + 50 * durations[index] / max(durations)
                positions[index] = (30 + col * 260, band_y + row * 74, width)
        band_y += max(map(len, band)) * 74 + 38
    lines, labels, nodes = [], [], []
    for before, after in sorted(reduced.edges):
        x, y, width = positions[before]
        a, b, _ = positions[after]
        elapsed, count = reduced[before][after]["hidden"]
        label = f"via {count} launch{'es' if count != 1 else ''} · {elapsed / 1000:.2f} µs" if count else ""
        dash = ' stroke-dasharray="5 4"' if count else ""
        if a > x:
            mark_x, mark_y = (x+width+a)/2, min(y, b)-6
            mid = (x+width+a) / 2
            path = f"M{x+width} {y+23} C{mid} {y+23} {mid} {b+23} {a} {b+23}"
        else:
            mark_x, mark_y = 525, b-24
            path = f"M{x+width} {y+23} H{x+width+12} V{b-31} H{a-11} V{b+23} H{a}"
        lines.append(f'<path d="{path}" stroke="var(--ink2)" fill="none"{dash}>'
                     f'<title>{label or "Direct captured dependency"}</title></path>')
        if label:
            labels.append(f'<text x="{mark_x}" y="{mark_y}" class="edge-label" text-anchor="middle">{label}</text>')
    for index, (x, y, width) in positions.items():
        launch = launches[index]
        name = launch.short_name or short_name(launch.name)
        annotation = annotations.get(index, ())
        role = " · ".join(reversed(annotation)) if annotation else "Role unavailable"
        fill = density_fill([launch], ridge)
        first = f"{name} · {durations[index] / 1000:.1f} µs"
        nodes.append(node_open(index, f"Launch {index} · {first} · {role}")
                     + f'<rect x="{x}" y="{y}" width="{width}" height="46" rx="4" fill="var(--{fill})"/>'
                     f'<text x="{x+9}" y="{y+19}" class="label on-{fill}">{escape(fit_label(first, width - 14))}</text>'
                     f'<text x="{x+9}" y="{y+36}" class="label on-{fill}">{escape(fit_label(role, width - 14))}</text></g>')
    height = max(y for _, y, _ in positions.values()) + 58
    return (heading + '<p class="note">Dashed links show the highest replay-time hidden path between retained launches. '
            'Ambiguous durations use the upper replay bound.</p><div class="diagram">'
            f'<svg viewBox="0 0 1050 {height}" role="group" aria-label="Ranked launch dependencies">'
            + "".join(lines + labels + nodes) + "</svg></div>")


def ranked_bars(launches, annotations, limit, by_role, median_ns=None, ridge=GUIDE_RIDGE, table_only=False):
    """A ranked bar list, largest first, value at the bar tip; or, with table_only, its table twin (viz guide §3)."""
    from html import escape

    groups = defaultdict(list)
    for index, launch in enumerate(launches):
        groups[(launch.name, annotations.get(index, ("", ""))[1]) if by_role else (index,)].append(index)
    rows = [(sum(replay_weight(launches[i]) for i in members), members) for members in groups.values()]
    timed = any(elapsed for elapsed, _ in rows)
    rows.sort(key=lambda row: (-row[0], -len(row[1]), row[1][0]) if timed else (-len(row[1]), row[1][0]))
    total = sum(elapsed for elapsed, _ in rows)
    denominator = median_ns or total
    scale = max((elapsed if timed else len(members)) for elapsed, members in rows) or 1
    shown = rows if limit is None else rows[:limit]
    items, table = [], []
    for rank, (elapsed, members) in enumerate(rows, 1):
        first = launches[members[0]]
        kernel = first.short_name or short_name(first.name)
        role = annotations.get(members[0], ("", ""))[1]
        head = role if by_role and role else f"Launch {members[0]} · {kernel}"
        sub = f"{kernel} · ×{len(members)}" if by_role else (role or kernel)
        if timed:
            value = (f"{elapsed / 1e6:.3f} ms · {elapsed / denominator:.1%} [replayed]" if elapsed
                     else "replay unavailable")
            measure = elapsed
        else:
            value = f"{len(members)} launch{'es' if len(members) != 1 else ''} [counted] · untimed"
            measure = len(members)
        fill = density_fill([launches[i] for i in members], ridge)
        if limit is None or rank <= limit:
            swatch = (f'<span class="swatch" style="background:var(--{fill})" aria-hidden="true"></span>'
                      if fill != "axis" else "")
            items.append(f'<li class="node" tabindex="0" data-card="card-{CB}-{members[0]}">'
                         f'<span class="bar-name">{swatch}{escape(head)}<small>{escape(sub)}</small></span>'
                         '<span class="bar-cell">'
                         # Untimed rows keep launch order; equal counts drawn as bars would only suggest a ranking.
                         + (f'<span class="bar" style="width:calc((100% - 13rem) * {measure / scale:.4f})"></span>'
                            if timed else "")
                         + f'<span class="bar-value">{escape(value)}</span></span></li>')
        table.append(f'<tr><td class="num">{rank}</td><td>{escape(role)}</td><td>{escape(kernel)}</td>'
                     f'<td class="num">{len(members)}</td><td class="num">'
                     + (f"{elapsed / 1e6:.4f}" if elapsed else "—") + '</td><td class="num">'
                     + (f"{elapsed / denominator:.1%}" if elapsed and denominator else "—") + "</td></tr>")
    basis = (f"Shares divide by the {median_ns / 1e6:.3f} ms regular-capture median [measured]." if median_ns and timed
             else "Shares divide by summed replay time [replayed]." if timed
             else "No replay times: rows are in launch order.")
    if table_only:
        return ('<details><summary>Table</summary><div class="table-wrap"><table><thead><tr><th class="num">Rank</th>'
                '<th>Role</th><th>Kernel</th><th class="num">Launches [counted]</th>'
                '<th class="num">Replay time (ms) [replayed]</th><th class="num">Share</th></tr></thead><tbody>'
                + "".join(table) + "</tbody></table></div></details>")
    more = f'<p class="note">+{len(rows) - len(shown)} more in the table below.</p>' if len(shown) < len(rows) else ""
    return (f'<p class="rank-summary"><strong>Showing {len(shown)} of {len(rows)} '
            f'{"roles" if by_role else "launches"}</strong> · {basis}</p>'
            f'<ul class="bars">{"".join(items)}</ul>{more}')


def nice_ticks(maximum, count=4):
    """Whole-number ticks from 0 to at least maximum, about count steps apart."""
    from math import ceil, floor, log10

    maximum = max(1, maximum)
    raw = maximum / count
    magnitude = 10 ** floor(log10(raw))
    step = max(1, round(next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= raw)))
    return list(range(0, step * ceil(maximum / step) + 1, step))


def parallelism_chart(ready):
    maximum = max(ready.values(), default=1)
    ticks = nice_ticks(maximum)
    scale = ticks[-1]
    step = 960 / max(1, len(ready))
    y = lambda n: 112 - 86 * n / scale
    ref = y(1)
    path = " ".join(f'{"M" if not i else "V"} {40 if not i else y(n)} '
                    + (f'{y(n)} ' if not i else "") + f'H {40+(i+1)*step}'
                    for i, n in enumerate(ready.values()))
    rows = "".join(f'<tr><td class="num">{level}</td><td class="num">{n}</td></tr>' for level, n in ready.items())
    marks = "".join(f'<text x="30" y="{y(n)+4}" text-anchor="end">{n}</text>'
                    f'<path d="M35 {y(n)} H1000" stroke="var(--grid)"/>' for n in ticks)
    return (f'<h3>Launches ready by dependency depth</h3><div class="diagram"><svg viewBox="0 0 1050 158" role="img" '
            f'aria-label="Launches ready by dependency depth, maximum {maximum}">{marks}'
            f'<text x="40" y="14">Launches ready [counted] · max {maximum}</text>'
            f'<path d="M40 {ref} H1000" stroke="var(--ink2)"/><path d="{path}" fill="none" stroke="var(--tool)" stroke-width="2"/>'
            f'<text x="44" y="{ref-6}" class="edge-label">Executed at once (single serial encoder)</text>'
            f'<path d="M40 26 V112 H1000" fill="none" stroke="var(--axis)"/>'
            f'<text x="40" y="133">0</text><text x="520" y="151" text-anchor="middle">Dependency depth</text>'
            f'<text x="1000" y="133" text-anchor="end">{max(ready, default=0)}</text></svg></div>'
            f'<details><summary>Parallelism table</summary><table><thead><tr><th class="num">Depth</th>'
            f'<th class="num">Launches ready [counted]</th></tr></thead><tbody>{rows}</tbody></table></details>')


def step_analysis(cb, measured, launches, config, withdrawn, ridge=GUIDE_RIDGE):
    """Edges, schedules and the structural keys that the checks and the renderer share."""
    missing_bindings = sum(not launch.bindings_available for launch in launches)
    edges = list(capture_edges(launches))
    counts = Counter(e.kind for e in edges)
    uncertainty = [f'{count:,} {label} {"edge" if count == 1 else "edges"}'
                   for kind, label in (("possible", "possible"), ("?", "unresolved")) if (count := counts[kind])]
    known = [e for e in edges if e.kind not in UNCERTAIN_EDGES]
    stats = schedule(launches, known)
    bounds = [schedule([replace(launch, replay_ns=launch.replay_bounds[i]) if launch.replay_bounds else launch
                        for launch in launches], known) for i in (0, 1)]
    pattern = config.get("layer", {}).get("marker_pattern")
    multi_row = pattern and any(len(launch.grid) == 3 and launch.grid[1] > 1 and re.search(pattern, launch.name)
                                for launch in launches)
    untimed = sum(launch.replay_ns is None and not launch.replay_bounds and launch.kind != "copy"
                  for launch in launches)
    if withdrawn:
        reason = f"dependencies {WITHDRAWN}"
    elif missing_bindings:
        reason = f"bindings unavailable for {missing_bindings:,} launches"
    elif uncertainty:
        reason = "this step has " + " and ".join(uncertainty)
    elif multi_row:
        reason = "multi-row (prefill-shaped) layer launches; replay times are decode-shape measurements"
    elif bounds[1]["critical_ns"] is None:
        reason = f"replay timing unavailable for {untimed:,} of {len(launches):,} launches"
    else:
        reason = ""
    if reason:
        for result in (stats, *bounds):
            result.update(critical=[], critical_ns=None, parallelism=None)
    buffers = {}
    return dict(
        cb=cb, measured=measured, launches=launches, edges=edges, known=known, counts=counts,
        uncertainty=uncertainty, stats=stats, bounds=bounds, reason=reason, missing_bindings=missing_bindings,
        show_depth=not (uncertainty or withdrawn or missing_bindings),
        rank_reason=reason or ("" if known else "no dependency edges to follow"),
        lo=bounds[0]["critical_ns"], hi=bounds[1]["critical_ns"],
        signature=tuple((launch.kind, launch.name, launch.grid) for launch in launches),
        structure=frozenset((e.before, e.after, e.kind, e.before_argument, e.after_argument) for e in known),
        durations=tuple((launch.replay_ns, launch.replay_bounds) for launch in launches),
        produced={(e.after, e.after_argument) for e in known},
        # Everything the shared views draw, with buffer identities reduced to their order of appearance.
        shape=(tuple((launch.kind, launch.name, launch.grid, launch.group, launch.phase,
                      len(launch.model), density_fill([launch], ridge),
                      launch.replay_ns, launch.replay_bounds, launch.replay_method, launch.untimed,
                      launch.bindings_available, launch.indirect, str(launch.source), launch.source_line,
                      tuple((b.argument, b.access, b.argument_name) for b in launch.bindings))
                     for launch in launches),
               tuple((e.before, e.after, e.kind, buffers.setdefault(e.buffer, len(buffers)), e.before_argument,
                      e.after_argument, e.before_line, e.after_line, e.earlier_candidates) for e in edges)),
    )


def step_checks(records, calibration, config, withdrawn, noun):
    """Compare each step once with the first step of the same launch sequence (names and grids).

    Steps that repeat an earlier comparison exactly (same structure and the same replay table) share it,
    so the count reports unique checks rather than every pair."""
    from html import escape

    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[record["signature"]].append(index)
    structural = []      # (title, ok, text)
    details = []
    banner = []
    missing = defaultdict(dict)
    anchors = set()
    for members in groups.values():
        first = records[members[0]]
        # Without bindings there are no dependencies to compare; two empty sets would "agree" vacuously.
        if len(members) == 1 or withdrawn or any(records[i]["missing_bindings"] for i in members):
            continue
        cases = defaultdict(list)
        for index in members[1:]:
            cases[records[index]["structure"], records[index]["durations"]].append(index)
        for indices in cases.values():
            record = records[indices[0]]
            same = record["structure"] == first["structure"]
            gap = None
            if None not in (record["lo"], record["hi"], first["lo"], first["hi"]):
                gap = max(abs(a - b) / max(a, b, 1)
                          for a, b in zip((record["lo"], record["hi"]), (first["lo"], first["hi"])))
            ok = same and (gap is None or gap <= .01)
            text = (f"{step_ranges([records[i]['cb'] for i in indices], noun)} against {noun} {first['cb']}: "
                    + ("same dependencies" if same else
                       f"{len(record['structure'] ^ first['structure']):,} dependency differences")
                    + (f" · critical paths {gap:.2%} apart [replayed]" if gap is not None else " · critical path withheld"))
            structural.append(("Identical rounds agree", ok, text))
            if same:
                continue
            for index in indices:
                for one, other in ((index, members[0]), (members[0], index)):
                    a, b = records[one], records[other]
                    for launch, argument in sorted(b["produced"] - a["produced"]):
                        binding = next((x for x in a["launches"][launch].bindings if x.argument == argument), None)
                        target = f"missing-cb{a['cb']}-{launch}-{argument}"
                        if binding is None or target in anchors:
                            continue
                        anchors.add(target)
                        missing[one][launch] = target
                        banner.append((a["cb"], launch, argument, binding.offset, target))
                        details.append(f'<p id="{target}"><a href="#cb{a["cb"]}-{launch}">Launch {launch} in '
                                       f'{noun} {a["cb"]}</a> · input arg {argument} at offset {binding.offset:,} '
                                       'has no producer in this capture.</p>')
    if "verified_edge" in calibration and not withdrawn and "layer" in config:
        rule = config["layer"]
        producer, consumer = config["residual_edge_arguments"]
        expected = len(rule["offsets"]) * rule["count"] * rule["stride"] - 1
        outcomes = defaultdict(list)
        for record in records:
            if record["missing_bindings"]:
                continue
            markers = [i for i, launch in enumerate(record["launches"]) if re.search(rule["marker_pattern"], launch.name)]
            residual = {(e.before, e.after) for e in record["known"]
                        if e.before_argument == producer and e.after_argument == consumer}
            connected = sum(pair in residual for pair in zip(markers, markers[1:]))
            residual_ok = len(markers) == expected + 1 and connected == expected
            verified = next((e for e in record["known"] if [e.before, e.after, e.before_argument, e.after_argument,
                             e.before_line, e.after_line, e.start] == calibration["verified_edge"]), None)
            structure = (record["signature"], record["structure"])
            outcomes["Residual chain", residual_ok,
                     f"{connected}/{expected} consecutive links", structure].append(record["cb"])
            outcomes["Hand-checked edge", bool(verified),
                     calibration["verified_edge_label"] + (" found" if verified else " missing"),
                     structure].append(record["cb"])
        for (title, ok, text, _), cbs in outcomes.items():
            structural.append((title, ok, f"{step_ranges(cbs, noun)}: {text}"))
    timing = defaultdict(list)
    for record in records:
        if record["hi"] is not None and record["measured"] is not None:
            timing[record["hi"] <= record["measured"]].append(record["cb"])
    return structural, timing, details, banner, missing


def write_capture_report(capture, replay, output, *, timeline=False, top="25", pack=None, timings=None,
                         step_boundary=None, untimed=None, calibration=None, capture_data=None, validation=(),
                         title=None):
    from html import escape
    import json
    import shlex
    from datetime import datetime, timezone
    from .report import metal_reproduction

    model = load_model(pack)
    config = model.data
    calibration = calibration_for(pack) if calibration is None else calibration
    if capture_data is None:
        from tempfile import TemporaryDirectory
        from .gpu.reflection import reflected_capture

        with TemporaryDirectory() as directory:
            capture_data = reflected_capture(capture, Path(directory))
    withdrawn = ambiguous_capture(capture_data)
    ridge, ridge_source = run_ridge(calibration)
    libraries = graph_library_metadata()
    steps, step_note, labels = logical_steps(list(read_frida_rounds(
        capture, replay, model=model, timings=timings, untimed=untimed, calibration=calibration,
        capture_data=capture_data)), step_boundary)
    noun = "CB" if all(labels[cb] == f"CB {cb}" for cb, _, _ in steps) else "step"
    title = title or config.get("title") or run_title(capture)
    capture_limits = ""
    if capture_data.get("schema") == "dbtp.capture/2":
        capture_limits = (
            "<ul><li>If the hook misses function-constant setters, the pipeline ID may use Metal’s "
            "description text. Treat that capture as incomplete.</li>"
            "<li>The hook infers the <code>newDefaultLibrary</code> path beside the executable. "
            "Use an explicit library URL when replay needs verified provenance.</li>"
            "<li>Completion-handler and descriptor creation paths can go uncounted. "
            "Check coverage before using the graph for those workloads.</li></ul>"
        )
    if not steps:
        output.write_text(f'<!doctype html><meta charset="utf-8"><title>{escape(title)} · dependencies</title>'
                          '<p>No complete command-buffer launch sequences.</p>'
                          + ('<h2>Limits</h2>' + capture_limits if capture_limits else ""))
        return
    records = [step_analysis(cb, measured, launches, config, withdrawn, ridge) for cb, measured, launches in steps]
    structural, timing, failure_details, banner, missing = step_checks(records, calibration, config, withdrawn, noun)

    median_ns = calibration.get("median_ns")
    buffer_ids = {}
    slots = {}
    layout_cache = {}
    view_cache = {}
    parts = {}
    step_data = []
    for index, record in enumerate(records):
        cb, launches, edges, known, stats = (record[k] for k in ("cb", "launches", "edges", "known", "stats"))
        if record["signature"] not in layout_cache:
            blocks = repeated_layers(launches)
            segments = layer_segments(launches, model)
            layout_cache[record["signature"]] = (blocks, segments, layer_annotations(launches, segments, model),
                                                 section_names(blocks, len(launches)))
        blocks, segments, annotations, sections = layout_cache[record["signature"]]
        step_missing = missing.get(index, {})
        key = (record["shape"], tuple(sorted(step_missing.items())), record["reason"])
        if key not in view_cache:
            view_cache[key] = (*step_views(record, step_missing, blocks, segments, annotations, sections, config,
                                           median_ns, ridge, timeline), launches)
        views, roles, role_note, base = view_cache[key]
        # The shared views carry the work of the step that first drew them; send only this step's differences.
        work = {str(i): [list(m) for m in launch.model] for i, launch in enumerate(launches)
                if launch.model != base[i].model}
        # Per-step values for the shared template's slots: (buffer, offset) per binding, (buffer, start) per edge.
        slot = json.dumps({"b": [v for launch in launches for b in launch.bindings
                                 for v in (buffer_ids.setdefault(b.buffer, len(buffer_ids)), b.offset)],
                           "e": [v for e in edges for v in (buffer_ids.setdefault(e.buffer, len(buffer_ids)), e.start)]},
                          separators=(",", ":"), sort_keys=True)
        counts = record["counts"]
        lo, hi = record["lo"], record["hi"]
        if lo is not None and hi is not None:
            low, high = f"{lo / 1e6:.3f}", f"{hi / 1e6:.3f}"
            path_text = f"Critical path {low if low == high else f'{low}–{high}'} ms [replayed]"
            if any(launch.kind == "copy" and launch.replay_ns is None for launch in launches):
                path_text += " · lower bound, copy time unavailable"
        else:
            path_text = "Critical path unavailable" + (f": {record['reason']}" if record["reason"] else "")
        parallelism = ""
        if lo and hi:
            work_lo, work_hi = (result["parallelism"] * result["critical_ns"] for result in record["bounds"])
            low, high = f"{work_lo / hi:.2f}", f"{work_hi / lo:.2f}"
            parallelism = f"{low if low == high else f'{low}–{high}'}× available parallelism [replayed]"
        measured = record["measured"]
        readiness = (f'max {max(stats["ready"].values())} launches ready at one level [counted]'
                     if record["show_depth"] and stats["ready"] else "")
        extents = Counter(b.extent for launch in launches for b in launch.bindings if b.access != "constant")
        copies = sum(launch.kind == "copy" for launch in launches)
        if withdrawn:
            edge_summary = f"Dependency evidence unavailable ({WITHDRAWN})"
        else:
            edge_summary = (f'Dependencies [counted]: {counts["same start"]:,} same start offset · '
                            f'{counts["exact range"]:,} exact range · {counts["modeled range"]:,} modeled range · '
                            f'{counts["possible"]:,} possible · {counts["?"]:,} unresolved · '
                            f'{copies} {"copy" if copies == 1 else "copies"}')
            if record["missing_bindings"]:
                edge_summary += f" · bindings unavailable for {record['missing_bindings']:,} launches"
        extent_line = ("Byte extents of bound buffers [counted]: "
                       f'{extents["exact"]:,} recorded · {extents["modeled"]:,} modeled · {extents["unknown"]:,} unknown. '
                       "A same-start edge proves overlap at the first byte only." if extents else "")
        phases = sorted({launch.phase for launch in launches if launch.kind == "dispatch"} - {"unknown"})
        step_data.append(dict(
            cb=cb, label=labels[cb] + (" · " + " + ".join(phases) if phases else ""),
            lines=[line for line in (
                " · ".join(filter(None, (path_text,
                                         f"{measured / 1e6:.3f} ms GPU time [measured]" if measured is not None
                                         else "GPU time unavailable", parallelism, readiness))),
                edge_summary, extent_line) if line],
            parts=[parts.setdefault(views, len(parts))], slots=slots.setdefault(slot, len(slots)),
            roles=roles, roleNote=role_note, critical=record["rank_reason"], **({"work": work} if work else {}),
            timed=all(launch.replay_ns for launch in launches if launch.kind == "dispatch")))

    structural_total = len(structural)
    structural_pass = sum(ok for _, ok, _ in structural)
    timing_pass, timing_fail = timing[True], timing[False]
    external_fail = sum(not ok for ok, _ in validation)
    failed = structural_total - structural_pass + len(timing_fail) + external_fail
    pieces = []
    if structural_total:
        pieces.append(f"{structural_pass}/{structural_total} unique structural checks")
    if timing_pass or timing_fail:
        pieces.append(f"{len(timing_pass)}/{len(timing_pass) + len(timing_fail)} per-step timing checks")
    if validation:
        pieces.append(f"{len(validation) - external_fail}/{len(validation)} model checks")
    if pieces:
        check_summary = f"<strong>{'FAIL' if failed else 'PASS'}</strong> · " + " · ".join(pieces)
    elif withdrawn:
        check_summary = f"No dependency checks ({WITHDRAWN})"
    elif all(record["missing_bindings"] for record in records):
        check_summary = "No dependency checks (bindings unavailable)"
    else:
        check_summary = "No checks (no repeated launch sequence, measured critical path or model check)"
    check_lines = [f'<p><b>{"PASS" if ok else "FAIL"}</b> · {escape(label)}</p>' for ok, label in validation]
    for name in dict.fromkeys(title for title, _, _ in structural):
        check_lines.append(f"<h3>{escape(name)}</h3>")
        check_lines.extend(f'<p><b>{"PASS" if ok else "FAIL"}</b> · {escape(text)}</p>'
                           for title, ok, text in structural if title == name)
    sequence_counts = Counter(record["signature"] for record in records)
    unique_sequences = [record["cb"] for record in records if sequence_counts[record["signature"]] == 1]
    if unique_sequences and len(records) > 1:
        check_lines.append(f'<p class="note">{step_ranges(unique_sequences, noun)} '
                           f'{"has a launch sequence" if len(unique_sequences) == 1 else "have launch sequences"} '
                           'no other step repeats, so there is no identical round to compare with.</p>')
    if timing_pass or timing_fail:
        check_lines.append("<h3>Critical path ≤ measured GPU time</h3>")
        if timing_pass:
            check_lines.append(f"<p><b>PASS</b> · {escape(step_ranges(timing_pass, noun))}</p>")
        check_lines.extend(f'<p><b>FAIL</b> · <a href="#cb{cb}-0">{noun} {cb}</a></p>' for cb in timing_fail)
    check_lines.extend(failure_details)

    command = shlex.join(["framework/bin/dbtp", "report", str(output.parent.parent)] if timeline else
                         ["framework/bin/dbtp", "graph", str(capture), str(replay or "-"), str(output), "--top", top]
                         + (["--model", pack] if pack else []))
    links = '<a href="timeline.html">Machine: execution (timeline)</a> · <a href="index.html">Report</a>' if timeline else ""
    callout = (f'<p class="callout">Dependencies and critical-path metrics {WITHDRAWN}. '
               'The launch order and independent reference timings remain available.</p>' if withdrawn else "")
    stamp = datetime.fromtimestamp(capture.stat().st_mtime, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    # Open on the first step whose launches all have replay timing, so the first view is not empty.
    opening = next((step["cb"] for step in step_data if step["timed"]), step_data[0]["cb"] if step_data else None)
    options = "".join(f'<option value="{step["cb"]}"{" selected" if step["cb"] == opening else ""}>'
                      f'{escape(step["label"])}</option>' for step in step_data)
    top_options = "".join(f'<option value="{value}"{" selected" if value == top else ""}>{value}</option>'
                          for value in ("10", "25", "50", "all"))
    failure_banner = ""
    if banner:
        failure_banner = ('<p class="callout"><strong>Producer missing in capture</strong> · ' + " · ".join(
            f'<a href="#{target}">{noun} {cb} · launch {launch}, arg {arg} at byte {offset:,}</a>'
            for cb, launch, arg, offset, target in sorted(banner)) + "</p>")
    templates = "".join(f'<template id="part-{number}">{html}</template>' for html, number in parts.items())
    payload = ('{"buffers":' + json.dumps(list(buffer_ids), separators=(",", ":"), ensure_ascii=True)
               + ',"slots":[' + ",".join(slots) + '],"steps":'
               + json.dumps(step_data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
               + f',"ridge":{ridge!r}' + "}")
    timeline_limit = "" if timeline else " Timeline links await the live rebuild."
    output.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{escape(title)} · dependencies</title><style>{PAGE_STYLE}</style>'
        f'<h1>{escape(title)}</h1><p class="kicker">Program: dependencies · Frida · {escape(capture.name)} · '
        f'capture file dated {stamp}</p>'
        + (f"<p>{links}</p>" if links else "") + callout
        + f'<p>{escape(step_note)}</p><div class="controls"><label>Step <select id="buffer-picker">{options}</select></label>'
        f'<label>Show top <select id="top-picker">{top_options}</select></label>'
        '<label>Rank by <select id="rank-picker"><option value="role">Total time per role</option>'
        '<option value="time">Individual launches</option>'
        '<option value="critical">Individual launches on the critical path</option></select></label></div>'
        '<p id="rank-note" class="note" role="status" hidden></p>'
        + failure_banner
        + f'<details id="validation"><summary>Validation · {check_summary}</summary>' + "".join(check_lines) + '</details>'
        + density_legend(ridge, ridge_source)
        + '<div id="step-host" aria-live="polite"></div><noscript><p>This page builds each step with JavaScript.</p></noscript>'
        + f'<details><summary>Reproduce this by hand</summary><pre>{escape(command)}</pre>'
        + metal_reproduction(output, "report" if timeline else "graph") + '</details>'
        + '<h2>Limits</h2><p>Graph-mode intervals may include recording overhead. '
        'Critical paths use replay timing where available. Available parallelism is total replayed kernel time divided by critical path. '
        f'The single serial encoder is a reference. GPU overlap is unmeasured.{timeline_limit}</p>'
        + capture_limits
        + f'<details><summary>Graph library manifest</summary><pre>{escape(json.dumps(libraries, sort_keys=True, indent=2))}</pre></details>'
        '<aside id="node-card" hidden></aside>' + templates
        + '<script type="application/json" id="graph-data">' + payload.replace("<", "\\u003c") + "</script>"
        + f"<script>{PAGE_SCRIPT}</script></html>")


def withdrawn_step(record):
    return record["reason"] == f"dependencies {WITHDRAWN}"


def run_title(capture):
    """Name the page after the run's workload when no model pack names it."""
    import json

    for candidate in (capture.parent.parent / "manifest.json", capture.parent / "manifest.json"):
        try:
            spec = json.loads(candidate.read_text()).get("spec", {})
        except (OSError, ValueError):
            continue
        if spec.get("description"):
            return spec["description"]
    return capture.stem


def section_names(blocks, count):
    """Name every launch's section, keeping several repeated groups apart."""
    if not blocks:
        return ["command buffer"] * count
    names = ["prologue"] * blocks[0][0]
    for group, (start, size, repeats) in enumerate(blocks, 1):
        names += ["between groups"] * (start - len(names))
        prefix = f"group {group} " if len(blocks) > 1 else ""
        for block in range(repeats):
            names += [f"{prefix}block {block + 1}"] * size
    return names + ["epilogue"] * (count - len(names))


def density_legend(ridge, source):
    from html import escape

    limits = [ridge * limit for limit in DENSITY_LIMITS]
    ranges = [f"< {limits[0]:.3g}", *(f"{a:.3g}–{b:.3g}" for a, b in zip(limits, limits[1:])), f"> {limits[-1]:.3g}"]
    steps = "".join(f'<span class="ramp-step on-d{i}" style="background:var(--d{i})">D{i} · {r}</span>'
                    for i, r in enumerate(ranges, 1))
    return ('<div class="legend"><p><b>Node fill: compute density</b>, modeled FLOP per byte [modeled]</p>'
            f'<p class="ramp"><span>memory-bound ←</span>{steps}<span>→ compute-bound</span></p>'
            f'<p class="note">Ridge {ridge:.1f} FLOP/B ({escape(source)}) sits inside D4 (½–2× ridge). '
            'Gray: work unavailable, or a node whose launches span several bins.</p>'
            '<p class="note">Edges: a line means the later launch reads bytes the earlier one wrote. Dotted: the overlap '
            'relies on a modeled extent. ? marks a possible or unresolved overlap. When a critical path is shown, its '
            'launches are outlined, its edges are 2px, and other edges recede to gray. Dashed: the link passes through '
            'launches the top-N view hides.</p></div>')


def step_views(record, missing, blocks, segments, annotations, sections, config, median_ns, ridge, timeline):
    """Render everything about a step that identical steps share. Returns (html, has roles, role note)."""
    from html import escape

    launches, edges, known, stats = (record[k] for k in ("launches", "edges", "known", "stats"))
    upper = record["bounds"][1]
    views = []
    if known:
        roles, role_note = role_diagrams(launches, known, annotations, "25", median_ns, ridge)
        dag = launch_dag(launches, known)
        for n in ("10", "25", "50"):
            for rank in ("time", "critical"):
                views.append(f'<div data-top="{n}" data-rank="{rank}" hidden>'
                             + ranked_diagram(launches, dag, upper, annotations, int(n), rank, ridge) + "</div>")
        diagrams = []
        cursor = 0
        label = config.get("block_label", "") if len(blocks) == 1 else ""
        for group, (start, size, count) in enumerate(blocks, 1):
            if cursor < start:
                heading = "Prologue" if cursor == 0 else "Between block groups"
                diagrams.append(f"<h3>{heading}</h3>" + dependency_diagram(
                    launches, edges, upper, cursor, start, sections, missing, ridge))
            name = f"Block group {group} · " if len(blocks) > 1 else "Block "
            diagrams.append(f"<h3>{name}× {count}{escape(label)} · {size} launches each</h3>")
            signatures, additional = [], []
            for block in range(count):
                first = start + block * size
                last = first + size
                signature = {(e.before - first, e.after - first, e.kind, e.before_argument, e.after_argument)
                             for e in edges if first <= e.before < e.after < last}
                signatures.append(signature)
                difference = len(signature ^ signatures[0])
                note = (f" · {difference} internal dependency differences from block 1" if difference else
                        " · same internal dependencies as block 1 (checked)") if block else ""
                diagram = dependency_diagram(launches, edges, upper, first, last, sections, missing, ridge)
                html = (f'<details name="cb{CB}-blocks-{group}"{" open" if block == 0 else ""}>'
                        f'<summary>Block {block + 1}{note}</summary>{diagram}</details>')
                (additional if block else diagrams).append(html)
                cursor = last
            if additional:
                diagrams.append('<details><summary>Other blocks</summary>' + "".join(additional) + '</details>')
        if cursor < len(launches):
            diagrams.append(("<h3>Epilogue</h3>" if blocks else "") + dependency_diagram(
                launches, edges, upper, cursor, len(launches), sections, missing, ridge))
        unknown = Counter((launch.name, b.argument, "access not stated" if launch.source else "source parse failed")
                          for launch in launches for b in launch.bindings if b.access == "unknown")
        for after, argument in {(e.after, e.after_argument) for e in edges if e.kind in UNCERTAIN_EDGES}:
            if any(b.argument == argument and b.access != "unknown" for b in launches[after].bindings):
                unknown[launches[after].name, argument, "overlap unresolved"] += 1
        rows = "".join(f"<li>{escape(name)} · arg {argument} · {reason} · {n}</li>"
                       for (name, argument, reason), n in sorted(unknown.items()))
        unresolved = (f'<details><summary>Unresolved bindings</summary><ul>{rows}</ul></details>'
                      if rows else "<p>Unresolved bindings · None</p>")
        views.append(f'<div data-top="all" data-rank="time" hidden><p>Showing all {len(launches)} launches.</p>'
                     + "".join(diagrams) + (parallelism_chart(stats["ready"]) if record["show_depth"] else "")
                     + unresolved + "</div>")
        examples = defaultdict(list)
        for start, end, kind in segments:
            examples[kind].append((start, end))
        layers = [layer_diagram(launches, edges, upper, *ranges[min(1, len(ranges) - 1)],
                                f"{config['layer_titles'][kind]} ×{len(ranges)}", annotations, ridge,
                                config.get("layer_input"))
                  for kind, ranges in examples.items() if kind in config.get("layer_titles", ())]
        if layers:
            views.append('<h2>Inside a layer</h2><p class="note">Nodes are numbered in launch order; the table under '
                         'each diagram is the key. Arrows match a producer’s Metal argument to the consumer’s input. '
                         'Click a node to pin its card, which links to the kernel source.</p>' + "".join(layers))
    else:
        why = (WITHDRAWN if withdrawn_step(record) else
               f"bindings unavailable for {record['missing_bindings']:,} launches" if record["missing_bindings"] else
               "only possible or unresolved overlaps were found" if record["uncertainty"] else
               "no read-after-write dependencies were found")
        note = (f'<p class="callout">No dependency graph for this step: {escape(why)}. Launches are ranked '
                'by replay time instead, until dependency edges are available.</p>')
        by_role = bool(annotations)
        roles = [f'<div data-top="{n}" data-rank="role" hidden>{note}'
                 + ranked_bars(launches, annotations, None if n == "all" else int(n), True, median_ns, ridge) + "</div>"
                 for n in ("10", "25", "50", "all")] if by_role else []
        if roles:
            roles.append('<div data-top="any" data-rank="role" hidden>'
                         + ranked_bars(launches, annotations, None, True, median_ns, ridge, table_only=True) + "</div>")
        role_note = "" if roles else "no position-derived roles for this step"
        for n in ("10", "25", "50", "all"):
            views.append(f'<div data-top="{n}" data-rank="time" hidden>{note}'
                         + ranked_bars(launches, annotations, None if n == "all" else int(n), False, median_ns, ridge)
                         + "</div>")
        views.append('<div data-top="any" data-rank="time" hidden>'
                     + ranked_bars(launches, annotations, None, False, median_ns, ridge, table_only=True) + "</div>")
    table = launch_table(record, annotations, sections, missing, ridge, timeline, edges)
    return "".join(roles + views) + table, bool(roles), role_note


def launch_table(record, annotations, sections, missing, ridge, timeline, edges):
    """Launch rows and hover cards. Buffer ids, offsets and byte positions are slots the page fills per step."""
    from html import escape

    launches, known = record["launches"], record["known"]
    incoming = defaultdict(list)
    for edge in known:
        incoming[edge.after].append(edge)
    uncertain = defaultdict(list)
    boundary = defaultdict(set)
    for edge in edges:
        if edge.kind in UNCERTAIN_EDGES:
            uncertain[edge.after].append(edge)
        elif sections[edge.before] != sections[edge.after]:
            boundary[edge.after].add(edge.before)
    slot_of = {id(edge): n for n, edge in enumerate(edges)}
    rows, cards = [], []
    binding_base = 0
    for i, launch in enumerate(launches):
        links = []
        if launch.source:
            links.append(f'<a href="{escape(source_url(launch))}">Source ↗</a>')
        if timeline and launch.kind == "dispatch":
            links.append(f'<a href="timeline.html?round={CB}&amp;launch={i}">Timeline ↗</a>')
        deps = " · ".join(
            f'<a href="#cb{CB}-{e.before}">#{e.before}</a> {escape(e.kind)} '
            f'<span data-e="{slot_of[id(e)]}"></span> (source lines {e.before_line} → {e.after_line})'
            for e in incoming[i])
        for candidate in uncertain[i]:
            deps += (f' <span class="unknown">? {escape(candidate.kind)} writer #{candidate.before} '
                     f'for arg {candidate.after_argument} · {candidate.earlier_candidates:,} earlier candidates</span>')
        if not launch.bindings_available:
            deps = "Bindings unavailable"
        level = f'<td class="num">{record["stats"]["depth"][i]}</td>' if record["show_depth"] else ""
        rows.append(f'<tr id="cb{CB}-{i}"><td class="num">{i}</td><th scope="row" title="{escape(launch.name)}">'
                    f'{escape(launch.short_name or short_name(launch.name))}</th>'
                    f'{level}<td class="deps">{deps}</td><td>{" ".join(links)}'
                    + (" · timing bounded" if launch.replay_bounds else "")
                    + (f" · {escape(launch.untimed)}" if launch.untimed else "") + "</td></tr>")
        cards.append(launch_card(launches, i, sections, annotations, boundary, missing, ridge, timeline, binding_base))
        binding_base += len(launch.bindings)
    level_heading = '<th class="num">Level</th>' if record["show_depth"] else ""
    return ('<details class="launches"><summary>Launches and source links</summary><div class="table-wrap"><table><thead>'
            f'<tr><th class="num">Launch</th><th>Kernel</th>{level_heading}<th>Inputs</th><th>Links</th></tr>'
            '</thead><tbody>' + "".join(rows) + "</tbody></table></div></details>" + "".join(cards))


PAGE_STYLE = (
    ':root{color-scheme:light dark;--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;'
    '--axis:#c2c2c2;--deemph:#c2c2c2;--border:rgba(11,11,11,.10);--tool:#257de0;'
    '--d1:#84b9f3;--d2:#519ced;--d3:#257de0;--d4:#1b64be;--d5:#0f4a96;'
    '--on-d1:#191919;--on-d2:#191919;--on-d3:#fff;--on-d4:#fff;--on-d5:#fff;--on-axis:#191919;--on-none:#191919}'
    '@media(prefers-color-scheme:dark){:root{--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;'
    '--grid:#303030;--axis:#474747;--deemph:#474747;--border:rgba(255,255,255,.10);--tool:#338ced;'
    '--d1:#1757ac;--d2:#2370cd;--d3:#338ced;--d4:#6aabf1;--d5:#9dc8f7;'
    '--on-d1:#fff;--on-d2:#fff;--on-d3:#fff;--on-d4:#191919;--on-d5:#191919;--on-axis:#efefef;--on-none:#efefef}}'
    'body{font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;max-width:1050px;margin:1rem auto;'
    'padding:0 16px;background:var(--page);color:var(--ink);font-variant-numeric:tabular-nums}'
    'a{color:var(--tool)}h1{font-size:1.6rem;margin:.4rem 0 .1rem}h2{font-size:1.25rem;margin:1.1rem 0 .4rem}'
    'h3{font-size:1rem;margin:.9rem 0 .3rem}p{margin:.45rem 0}p,li{overflow-wrap:break-word}'
    '.kicker,.note{color:var(--ink2)}.note{font-size:.9rem}'
    '.controls{display:flex;flex-wrap:wrap;gap:.5rem 1.2rem;align-items:center;margin:.5rem 0}'
    '.callout{background:var(--surface);border:1px solid var(--border);border-radius:6px;padding:10px 12px}'
    '.diagram{overflow-x:auto;background:var(--surface);border:1px solid var(--border);border-radius:6px;margin:.4rem 0}'
    '.diagram svg{display:block;min-width:1000px;width:100%}'
    'svg text{fill:var(--ink);font-size:13px}svg .label{pointer-events:none}'
    'svg .edge-label{font-size:12px;fill:var(--ink2);paint-order:stroke;stroke:var(--surface);stroke-width:3px;pointer-events:none}'
    '.on-d1{fill:var(--on-d1);color:var(--on-d1)}.on-d2{fill:var(--on-d2);color:var(--on-d2)}'
    '.on-d3{fill:var(--on-d3);color:var(--on-d3)}.on-d4{fill:var(--on-d4);color:var(--on-d4)}'
    '.on-d5{fill:var(--on-d5);color:var(--on-d5)}.on-axis{fill:var(--on-axis)}.on-none{fill:var(--on-none)}'
    '.node{cursor:pointer;outline:none}.node:hover rect,.node:focus-visible rect,.node.pinned rect{stroke:var(--ink);stroke-width:2px}'
    'li.node:hover,li.node:focus-visible,li.node.pinned{background:var(--surface);outline:2px solid var(--ink2)}'
    '.legend{margin:.6rem 0}.ramp{display:flex;flex-wrap:wrap;gap:2px;align-items:center}'
    '.ramp>span:first-child{margin-right:.4rem}.ramp>span:last-child{margin-left:.4rem}'
    '.ramp-step{padding:2px 8px;font-size:.85rem;white-space:nowrap}'
    '.bars{list-style:none;padding:0;margin:.5rem 0}'
    '.bars li{display:grid;grid-template-columns:minmax(9rem,17rem) minmax(0,1fr);gap:.4rem .8rem;align-items:center;'
    'padding:.3rem .2rem;border-bottom:1px solid var(--grid)}'
    '.bars small{display:block;color:var(--ink2);font-size:.85rem}.bar-cell{display:flex;align-items:center;gap:.4rem;min-width:0}'
    '.bar{height:10px;background:var(--tool);border-radius:2px;flex:none}.bar-value{white-space:nowrap;font-size:.9rem}'
    '.swatch{display:inline-block;width:10px;height:10px;margin-right:.4rem;border-radius:2px}'
    '@media(max-width:600px){.bars li{grid-template-columns:minmax(0,1fr)}}'
    'table{border-collapse:collapse;width:100%;background:var(--surface)}'
    'td,th{text-align:left;padding:.3rem .45rem;border-bottom:1px solid var(--grid);vertical-align:top}'
    'th{font-weight:600}.num{text-align:right;white-space:nowrap}td.deps,th[scope=row]{overflow-wrap:anywhere}'
    '.table-wrap{overflow-x:auto}.table-wrap table{min-width:560px}tr:target{outline:2px solid var(--ink)}'
    'summary{cursor:pointer;padding:.4rem 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px ui-monospace,Menlo,monospace}'
    'aside{position:fixed;top:16px;right:16px;width:min(420px,calc(100vw - 32px));max-height:75vh;overflow:auto;'
    'background:var(--surface);border:1px solid var(--border);border-radius:8px;box-shadow:0 2px 18px #0004;'
    'padding:12px;pointer-events:none;z-index:2;overflow-wrap:break-word}aside.pinned{pointer-events:auto}'
    'aside code{font:12px ui-monospace,Menlo,monospace;overflow-wrap:anywhere}aside .close{float:right}'
    'aside h3{font-size:.95rem}aside ul{padding-left:1.1rem}'
    '@media(max-width:700px){aside{top:auto;bottom:8px;left:8px;right:8px;width:auto;max-height:45vh}}'
    '[hidden]{display:none!important}'
)

PAGE_SCRIPT = r"""(()=>{
const data=JSON.parse(document.getElementById('graph-data').textContent);
const $=id=>document.getElementById(id);
const host=$('step-host'),card=$('node-card'),picker=$('buffer-picker'),topPicker=$('top-picker'),rankPicker=$('rank-picker'),rankNote=$('rank-note');
const steps=new Map(data.steps.map(step=>[String(step.cb),step]));
const TOKEN='@CB@',ATTRS=['id','href','data-card','name','marker-end'];
let current=null,pinned=null;
function stamp(root,cb){
  for(const el of root.querySelectorAll('*'))for(const name of ATTRS){
    const value=el.getAttribute(name);
    if(value&&value.includes(TOKEN))el.setAttribute(name,value.split(TOKEN).join(cb));
  }
  return root;
}
function fill(root){
  const slot=data.slots[current.slots],format=n=>n.toLocaleString('en-US');
  for(const el of root.querySelectorAll('[data-b]')){const k=2*el.dataset.b;el.textContent=data.buffers[slot.b[k]]+' + '+format(slot.b[k+1])+' B';}
  for(const el of root.querySelectorAll('[data-e]')){const k=2*el.dataset.e;el.textContent=data.buffers[slot.e[k]]+' at byte '+format(slot.e[k+1]);}
  return root;
}
function build(cb){
  const step=steps.get(String(cb));
  if(!step||step===current)return;
  unpin();
  current=step;
  const section=document.createElement('section');
  section.dataset.buffer=step.cb;
  const heading=document.createElement('h2');
  heading.textContent=step.label;
  section.append(heading);
  for(const line of step.lines){const p=document.createElement('p');p.textContent=line;section.append(p);}
  for(const id of step.parts)section.append(stamp(document.getElementById('part-'+id).content.cloneNode(true),String(step.cb)));
  host.replaceChildren(fill(section));
  picker.value=String(step.cb);
  viewRank();
}
function viewRank(){
  const role=rankPicker.querySelector('[value=role]'),critical=rankPicker.querySelector('[value=critical]');
  role.disabled=!current.roles;
  critical.disabled=Boolean(current.critical)||topPicker.value==='all';
  const notes=[];
  if(!current.roles)notes.push('Role ranking unavailable: '+current.roleNote);
  if(current.critical)notes.push('Critical-path ranking unavailable: '+current.critical);
  else if(topPicker.value==='all')notes.push('Critical-path ranking needs top 10, 25 or 50');
  rankNote.textContent=notes.join(' · ');
  rankNote.hidden=!notes.length;
  if(rankPicker.selectedOptions[0].disabled)rankPicker.value=role.disabled?'time':'role';
  for(const view of host.querySelectorAll('[data-top]'))
    view.hidden=(view.dataset.top!=='any'&&view.dataset.top!==topPicker.value)||view.dataset.rank!==rankPicker.value;
}
function show(node){
  const template=document.getElementById(node.dataset.card);
  if(!template)return;
  const content=fill(stamp(template.content.cloneNode(true),String(current.cb)));
  const work=content.querySelector('[data-m]'),models=current.work?.[work?.dataset.m];
  if(models){
    const format=n=>n.toLocaleString('en-US'),line=text=>{const p=document.createElement('p');p.textContent=text;work.append(p);};
    work.replaceChildren();
    for(const [flops,read,written] of models){
      line(format(flops)+' FLOPs [modeled] · '+format(read)+' B read [modeled] · '+format(written)+' B written [modeled]');
      if(read+written){
        const value=flops/(read+written),ratio=value/data.ridge;
        line(Number(value.toPrecision(3))+' FLOP/B [modeled] · '+(ratio<1?'memory':'compute')+'-bound ('+Number(ratio.toPrecision(2))+'× ridge)');
      }
    }
    if(!models.length)line('Work and traffic unavailable');
  }
  card.replaceChildren(content);
  card.hidden=false;
}
function hide(){if(!pinned)card.hidden=true;}
function unpin(){
  if(pinned)pinned.classList.remove('pinned');
  pinned=null;
  card.classList.remove('pinned');
  card.hidden=true;
}
function pin(node){
  if(pinned)pinned.classList.remove('pinned');
  pinned=node;
  node.classList.add('pinned');
  show(node);
  card.classList.add('pinned');
  const close=document.createElement('button');
  close.type='button';close.className='close';close.textContent='Close';
  close.onclick=()=>{const last=pinned;unpin();last?.focus();};
  card.prepend(close);
}
const target=event=>event.target.closest?.('[data-card]');
host.addEventListener('pointerover',event=>{const node=target(event);if(node&&!pinned)show(node);});
host.addEventListener('pointerout',event=>{const node=target(event);if(node&&!node.contains(event.relatedTarget))hide();});
host.addEventListener('focusin',event=>{const node=target(event);if(node&&!pinned)show(node);});
host.addEventListener('focusout',event=>{if(target(event))hide();});
host.addEventListener('click',event=>{
  const node=target(event);
  if(!node||event.target.closest('a'))return;
  event.preventDefault();
  if(pinned===node)unpin();else pin(node);
});
host.addEventListener('keydown',event=>{
  const node=target(event);
  if(node&&(event.key==='Enter'||event.key===' ')){event.preventDefault();pin(node);}
});
document.addEventListener('keydown',event=>{if(event.key==='Escape')unpin();});
picker.addEventListener('change',()=>build(picker.value));
topPicker.addEventListener('change',viewRank);
rankPicker.addEventListener('change',viewRank);
function reveal(){
  const id=decodeURIComponent(location.hash.slice(1));
  const match=/^cb(.+)-\d+$/.exec(id);
  if(match&&steps.has(match[1]))build(match[1]);
  const row=id&&document.getElementById(id);
  if(!row)return;
  for(let details=row.closest('details');details;details=details.parentElement.closest('details'))details.open=true;
  row.scrollIntoView({block:'center'});
}
build(picker.value);
addEventListener('hashchange',reveal);
reveal();
})();"""


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Render dependencies from a Frida GPU capture")
    parser.add_argument("capture", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--top", choices=("10", "25", "50", "all"), default="25")
    options = parser.parse_args()
    write_capture_report(options.capture, options.replay, options.output, top=options.top)
