# SPDX-License-Identifier: MIT
"""Infer buffer dependencies from an ordered sequence of verified kernel launches."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import re

from .gpu.model import calibration_for, load_model, shared_kernel_prefix, short_name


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
    for start, size, count in repeated_layers(launches):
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
            label = f"Block {block + 1} ({size} launches)"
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


def layer_annotations(launches, layers, model=None):
    config = model.data if model else {}
    annotations = {}
    roles_by_kind = config.get("roles", {})
    for layer, (start, end, kind) in enumerate(layers):
        roles = roles_by_kind.get(kind, ())
        label = f"L{layer} {kind}" if roles else kind
        for slot, index in enumerate(range(start, end)):
            label_name = launches[index].short_name or short_name(launches[index].name)
            role = roles[slot] if slot < len(roles) else f"{label_name} #{slot + 1} in unit"
            annotations[index] = (label, role)
    first, last = (layers[0][0], layers[-1][1]) if layers else (0, 0)
    gaps = [(0, first, "Prologue"), (first, last, "Between blocks"),
            (last, len(launches), "Epilogue")] if layers else [(0, len(launches), "Command buffer")]
    for start, end, label in gaps:
        roles = config.get(label.lower() + "_roles", ())
        for slot, index in enumerate(range(start, end)):
            name = launches[index].short_name or short_name(launches[index].name)
            if index not in annotations:
                annotations[index] = (label, roles[slot] if slot < len(roles) else f"{name} #{slot + 1} in unit")
    return annotations


WITHDRAWN = "withdrawn: capture binding bug, recapture pending"


def ambiguous_capture(capture):
    for row in capture.get("sequence", ()):
        buffers = {binding["index"] for binding in row.get("buffers", ())}
        if any(item["index"] in buffers for item in row.get("constants", ())):
            return True
    return False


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
    for kernel in capture["kernels"]:
        name = kernel["function"]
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
        candidates = recipes[name]
        if "grid" in record and "group" in record:
            candidates = [(case, ns) for case, ns in candidates
                          if case["grid"] == record["grid"] and case["group"] == record["group"]]
        case, replay_ns = candidates[0] if len(candidates) == 1 else ({}, None)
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
        selected_metrics = metrics[name]
        if case and all(isinstance(case.get(k), int) for k in ("flops", "read_bytes", "write_bytes")):
            selected_metrics = {tuple(case[k] for k in ("flops", "read_bytes", "write_bytes"))}
        rounds[cb].append(Launch(name, tuple(bindings), replay_ns=observed or replay_ns, source=source,
                                 source_line=line, round=cb, indirect=indirect, replay_bounds=bounds,
                                 model=tuple(sorted(selected_metrics)) if model.cost else (),
                                 short_name=short_name(name, model, prefix), replay_method="zero data" if observed else "isolated",
                                 untimed=untimed.get(str(sequence_index)) or (WITHDRAWN if withdraw and replay is None else None),
                                 pipeline_id=pipeline_id, grid=tuple(record.get("grid") or ()),
                                 bindings_available=record.get("bindings_available", True)))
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
                    kind, end = "exact (same start)", start + 1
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


def dependency_diagram(launches, edges, stats, start, end, sections, missing, annotations):
    from html import escape

    levels = stats["depth"][start:end]
    step = min(150, 995 / (max(levels) - min(levels) + 1))
    lanes = Counter()
    points = {}
    for i in range(start, end):
        level = stats["depth"][i] - min(levels)
        duration = launches[i].replay_ns or (launches[i].replay_bounds or (0, 0))[1]
        width = max(6, min(step - 6, duration / 360))
        points[i] = (26 + level * step, 40 + lanes[level] * 26, width)
        lanes[level] += 1
    critical = set(zip(stats["critical"], stats["critical"][1:]))
    pairs = defaultdict(list)
    boundary = defaultdict(set)
    for edge in edges:
        if edge.before in points and edge.after in points:
            pairs[edge.before, edge.after].append(edge)
        elif edge.before < start and edge.after in points:
            boundary[edge.after].add(edge.before)
    lines = []
    cards = []
    cb = launches[start].round
    for after in sorted(boundary.keys() | (missing.keys() & points.keys())):
        x, y, _ = points[after]
        end_y = y + 9
        for before in sorted(boundary[after]):
            origin = escape((launches[before].short_name or short_name(launches[before].name)))
            section = escape(sections[before])
            label = f"← launch {before} {origin} ({section})"
            lines.append(f'<a href="#cb{cb}-{before}"><title>{label}</title>'
                         f'<path d="M{x-14} {end_y-6} L{x} {end_y}" stroke="var(--ink2)" fill="none"/></a>')
        if after in missing:
            target = missing[after]
            lines.append(f'<a href="#{target}"><title>No producer captured for launch {after}</title>'
                         f'<text x="{x-19}" y="{end_y-4}">?</text>'
                         f'<path d="M{x-14} {end_y} H{x}" stroke="var(--deemph)" stroke-width="2"/></a>')
    for (before, after), pair in sorted(pairs.items(), key=lambda item: item[0] in critical):
        x, y, width = points[before]
        a, b, _ = points[after]
        unresolved = all(e.kind in UNCERTAIN_EDGES for e in pair)
        modeled = all(e.kind == "modeled range" for e in pair)
        emphasized = (before, after) in critical
        color = "var(--ink2)" if emphasized else "var(--deemph)"
        y, b = y + 9, b + 9
        path = f"M{x+width} {y} L{a} {b}"
        if stats["depth"][after] - stats["depth"][before] > 1 or a <= x + width:
            apex = max(4, min(y, b) - 51)
            path = f"M{x+width} {y} C{x+width} {apex} {a} {apex} {a} {b}"
        kinds = ", ".join(sorted({e.kind for e in pair}))
        lines.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{2 if emphasized else 1}" '
                     f'opacity="{.6 if modeled else 1}"><title>{len({e.buffer for e in pair})} buffers · {kinds}</title></path>')
        if unresolved:
            lines.append(f'<text x="{a-8}" y="{b-6}">?</text>')
    for i, (x, y, width) in points.items():
        launch = launches[i]
        label = (launch.short_name or short_name(launch.name))
        detail = escape(launch.name)
        link = (f"vscode://file{launch.source.resolve().as_posix()}:{launch.source_line}"
                if launch.source else f"#cb{launch.round}-{i}")
        bins = {1 + sum(f / (r+w) >= threshold for threshold in (.4625, 3.7, 14.8, 59.2))
                for f, r, w in launch.model if r+w}
        density = f"d{next(iter(bins))}" if len(bins) == 1 else "axis"
        title = escape(f"Launch {i} · {label}", quote=True)
        key = f"card-{launch.round}-{i}"
        stroke = 'stroke="var(--ink)" stroke-width="2"' if i in stats["critical"] else ""
        fill = f"var(--{density})"
        if launch.kind == "copy":
            fill, stroke = "none", 'stroke="var(--ink2)" stroke-width="1"'
        lines.append(f'<a href="{escape(link)}" aria-label="{title}" data-card="{key}">'
                     f'<rect x="{x}" y="{y}" width="{width}" height="18" rx="3" fill="{fill}" {stroke}/>'
                     + (f'<text x="{x+3}" y="{y+13}" class="node-label">{escape(label)}</text>' if width >= max(40, len(label) * 7 + 6) else
                        f'<text x="{x}" y="{y-7}" class="node-label">{escape(label)}</text>' if end - start <= 4 else "") + "</a>")
        timing = (f"{launch.replay_ns / 1000:.2f}" if launch.replay_ns else
                  "–".join(f"{cost / 1000:.2f}" for cost in launch.replay_bounds or ()))
        model = " / ".join(f"{f:,} FLOPs · {r:,} B read · {w:,} B written" for f, r, w in launch.model)
        args = "".join(f"<li>{escape(b.argument_name or f'Arg {b.argument}')} · "
                       f"{escape(b.access)} · {escape(b.buffer)} + {b.offset:,} B</li>"
                       for b in launch.bindings)
        inputs = "".join(f"<li>From launch {before} · {escape((launches[before].short_name or short_name(launches[before].name)))} · "
                         f"{escape(sections[before])}</li>" for before in sorted(boundary[i]))
        if i in missing:
            inputs += "<li>? No producer captured for one input</li>"
        operation = "GPU kernel" if launch.kind == "dispatch" else "Metal operation"
        role = annotations.get(i)
        role_line = f"<p>{escape(' · '.join(role))} (position-derived)</p>" if role else ""
        density_text = f" · density {density}" if launch.kind == "dispatch" else ""
        cards.append(f'<template id="{key}"><strong>{title}</strong>{role_line}<p>{operation} · {detail}</p>'
                     f'<p>{timing + (" µs [replayed (zero data)]" if launch.replay_method == "zero data" else " µs [replayed]") if timing else "Replay unavailable"}{density_text}</p>'
                     f'<p>{model + " [modeled]" if model else "Work and traffic unavailable"}</p>'
                     f'<p>{escape(str(launch.source or "Source unavailable"))}:{launch.source_line or ""}</p>'
                     + ("<p>Indirect access · dependencies may be incomplete</p>" if launch.indirect else "")
                     + (f'<h3>Inputs across sections</h3><ul>{inputs}</ul>' if inputs else "")
                     + f'<ul>{args}</ul></template>')
    width = max(x+w+14 for x, _, w in points.values())
    height = max(y+32 for _, y, _ in points.values())
    # Keep a consistent viewBox width across prologue, block and epilogue.
    return (f'<svg viewBox="0 0 {max(1050, width)} {height}" aria-label="Dependency graph">'
            + "".join(lines) + "</svg>" + "".join(cards))


def layer_diagram(launches, edges, stats, start, end, title, annotations, input_label=None):
    """Show the intra-layer edges at a scale that has room for argument labels."""
    from html import escape

    first_level = min(stats["depth"][start:end])
    lanes = defaultdict(list)
    for index in range(start, end):
        lanes[stats["depth"][index] - first_level].append(index)
    positions = {}
    width, node_width, node_height = 1050, 174, 42
    for level, indices in lanes.items():
        for slot, index in enumerate(indices, 1):
            positions[index] = (width * slot / (len(indices) + 1), 57 + level * 118)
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
        x, y = positions[start]
        source = next(b.argument_name for b in launches[boundary.before].bindings
                      if b.argument == boundary.before_argument)
        if source:
            label = f"in: {source} from {input_label or 'previous unit'}"
            paths.append(f'<path d="M{x} 29 V{y}" stroke="var(--ink2)" fill="none"/>')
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
        if y2 - y1 > 118:
            side = 18 + 18 * skip if skip % 2 == 0 else width - 18 - 18 * skip
            skip += 1
            path = f"M{x1} {y1} V{y1+8} H{side} V{label_y} H{x2} V{y2}"
            label_x = (side + x2) / 2
        else:
            bend = (y1 + label_y) / 2
            path = f"M{x1} {y1} C{x1} {bend} {x2} {bend} {x2} {y2}"
            label_x = (x1 + x2) / 2
        color = "ink2" if (before, after) in critical else "axis"
        values = " · ".join(sorted(names))
        paths.append(f'<path d="{path}" stroke="var(--{color})" fill="none"><title>{escape(values)}</title></path>')
        labels.append(f'<text x="{label_x}" y="{label_y}" text-anchor="middle" class="edge-label">{escape(values)}</text>')
    nodes = []
    for index, (x, y) in positions.items():
        launch = launches[index]
        key = f"card-{launch.round}-{index}"
        label = escape((launch.short_name or short_name(launch.name)))
        role = escape(annotations[index][1])
        link = (f"vscode://file{launch.source.resolve().as_posix()}:{launch.source_line}" if launch.source
                else f"#cb{launch.round}-{index}")
        bins = {1 + sum(f / (r+w) >= threshold for threshold in (.4625, 3.7, 14.8, 59.2))
                for f, r, w in launch.model if r+w}
        fill = f"d{next(iter(bins))}" if len(bins) == 1 else "axis"
        nodes.append(f'<a href="{escape(link)}" data-card="{key}" aria-label="Launch {index} · {label}">'
                     f'<rect x="{x-node_width/2}" y="{y}" width="{node_width}" height="{node_height}" rx="4" fill="var(--{fill})"/>'
                     f'<text x="{x}" y="{y+17}" text-anchor="middle" class="node-label">{label}</text>'
                     f'<text x="{x}" y="{y+34}" text-anchor="middle" class="node-label">{role}</text></a>')
    height = max(y for _, y in positions.values()) + node_height + 18
    return (f'<h3>{escape(title)}</h3><div class="layer-detail" tabindex="0">'
            f'<svg viewBox="0 0 {width} {height}" aria-label="{escape(title)} dependencies">'
            + "".join(paths + labels + nodes) + "</svg></div>")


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


def role_diagrams(launches, edges, annotations, top, median_ns=None):
    """Fold repeated layers without treating their cross-layer inputs as cycles."""
    from html import escape

    if not annotations:
        return []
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
        return []

    order = sorted(members, key=lambda key: (-durations[key], members[key][0]))
    total = sum(durations.values())
    longest = max(max(durations.values()), 1)
    cb = launches[0].round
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
                             f'marker-end="url(#role-arrow-{cb}-{limit})"><title>{label}</title></path>')
        nodes = []
        for key, (x, y, width) in positions.items():
            name, role = key
            indices = members[key]
            bins = {1 + sum(f / (r+w) >= threshold for threshold in (.4625, 3.7, 14.8, 59.2))
                    for index in indices for f, r, w in launches[index].model if r+w}
            fill = f"d{next(iter(bins))}" if len(bins) == 1 else "axis"
            elapsed = durations[key]
            head = escape(role)
            kernel = escape(launches[indices[0]].short_name or short_name(name))
            weight = (f"×{len(indices)} · {elapsed / 1e6:.3f} ms · {elapsed / (median_ns or max(total, 1)):.1%}"
                      if elapsed else f"×{len(indices)} · untimed")
            nodes.append(f'<a href="#cb{cb}-{indices[0]}" data-card="card-{cb}-{indices[0]}" '
                         f'aria-label="{head} · {kernel} · {weight}">'
                         f'<rect x="{x-width/2}" y="{y}" width="{width}" height="60" rx="4" fill="var(--{fill})"/>'
                         f'<text x="{x}" y="{y+17}" text-anchor="middle" class="node-label">{head}</text>'
                         f'<text x="{x}" y="{y+35}" text-anchor="middle" class="node-label">{kernel}</text>'
                         f'<text x="{x}" y="{y+52}" text-anchor="middle" class="node-label">{weight}</text></a>')
        height = max(y for _, y, _ in positions.values()) + 75
        coverage = sum(durations[key] for key in chosen) / max(total, 1)
        shown = sum(len(members[key]) for key in chosen)
        hidden = "" if limit == top else " hidden"
        views.append(
            f'<div data-top="{limit}" data-rank="role"{hidden}><p class="rank-summary"><strong>'
            f'Showing {len(chosen)} of {len(members)} roles · {shown} of {len(launches)} launches · '
            + (f'{coverage:.1%} of summed replay time' if total else 'replay timing unavailable') + '</strong></p>'
            '<p>Each node combines a kernel and its position-derived role. Node percentages use '
            + (f'the {median_ns/1e6:.3f} ms regular-capture median.' if median_ns else 'summed replay time.') +
            ' Ambiguous timings use the upper replay bound.</p>'
            '<p>Arrows summarize dependencies within layers and at the model boundaries. Layer-to-layer '
            'handoffs appear in the layer diagrams. Dashed arrows pass through omitted roles.</p>'
            '<div class="layer-detail" tabindex="0">'
            f'<svg viewBox="0 0 1050 {height}" aria-label="Dependencies grouped by kernel and role">'
            f'<defs><marker id="role-arrow-{cb}-{limit}" orient="auto" markerWidth="6" markerHeight="6" '
            'refX="5" refY="3"><path d="M0 0 L6 3 L0 6 Z" fill="var(--ink2)"/></marker></defs>'
            + "".join(edges_svg + nodes) + "</svg></div></div>")
    return views


def ranked_diagram(launches, graph, stats, annotations, limit, rank):
    from html import escape

    nx = graph_library()
    durations = [replay_weight(launch) for launch in launches]
    candidates = stats["critical"] if rank == "critical" else graph.nodes
    chosen = set(sorted((i for i in candidates if durations[i]),
                        key=lambda i: (-durations[i], i))[:limit])
    reduced = contract_launches(graph, chosen, durations)
    coverage = sum(durations[i] for i in chosen) / max(sum(durations), 1)
    title = (f"Showing {len(chosen)} of {len(launches)} launches · {coverage:.1%} of replayed time"
             + (" · critical path only" if rank == "critical" else ""))
    heading = f'<p class="rank-summary"><strong>{title}</strong></p>'
    if not chosen:
        return heading + "<p>Replay timings unavailable for this selection.</p>"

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
                width = 175 + 52 * durations[index] / max(durations)
                positions[index] = (30 + col * 260, band_y + row * 74, width)
        band_y += max(map(len, band)) * 74 + 38
    lines, labels, nodes = [], [], []
    for before, after in sorted(reduced.edges):
        x, y, width = positions[before]
        a, b, _ = positions[after]
        elapsed, count = reduced[before][after]["hidden"]
        label = f"via {count} launch{'es' if count != 1 else ''} · {elapsed / 1000:.2f} µs" if count else ""
        stroke = "ink2" if count else "axis"
        dash = ' stroke-dasharray="5 4"' if count else ""
        if a > x:
            mark_x, mark_y = (x+width+a)/2, min(y, b)-6
            mid = (x+width+a) / 2
            path = f"M{x+width} {y+23} C{mid} {y+23} {mid} {b+23} {a} {b+23}"
        else:
            mark_x, mark_y = 525, b-24
            path = f"M{x+width} {y+23} H{x+width+12} V{b-31} H{a-11} V{b+23} H{a}"
        lines.append(f'<path d="{path}" stroke="var(--{stroke})" fill="none"{dash}>'
                     f'<title>{label or "Direct captured dependency"}</title></path>')
        if label:
            labels.append(f'<text x="{mark_x}" y="{mark_y}" class="edge-label" text-anchor="middle">{label}</text>')
    for index, (x, y, width) in positions.items():
        launch = launches[index]
        name = escape((launch.short_name or short_name(launch.name)))
        annotation = annotations.get(index, ())
        role = escape(" · ".join(reversed(annotation))) if annotation else "Role unavailable"
        key = f"card-{launch.round}-{index}"
        source = (f"vscode://file{launch.source.resolve().as_posix()}:{launch.source_line}" if launch.source
                  else f"#cb{launch.round}-{index}")
        bins = {1 + sum(f / (r+w) >= threshold for threshold in (.4625, 3.7, 14.8, 59.2))
                for f, r, w in launch.model if r+w}
        fill = f"d{next(iter(bins))}" if len(bins) == 1 else "axis"
        nodes.append(f'<a href="{escape(source)}" data-card="{key}" aria-label="Launch {index} · {name}">'
                     f'<rect x="{x}" y="{y}" width="{width}" height="46" rx="4" fill="var(--{fill})"/>'
                     f'<text x="{x+9}" y="{y+19}" class="node-label">{name} · {durations[index] / 1000:.1f} µs</text>'
                     f'<text x="{x+9}" y="{y+36}" class="node-label">{role}</text></a>')
    height = max(y for _, y, _ in positions.values()) + 58
    return (heading + '<p>Dashed links show the highest replay-time hidden path between retained launches. '
            'Ambiguous durations use the upper replay bound.</p><div class="layer-detail" tabindex="0">'
            f'<svg viewBox="0 0 1050 {height}" aria-label="Ranked launch dependencies">'
            + "".join(lines + labels + nodes) + "</svg></div>")


def parallelism_chart(ready):
    maximum = max(ready.values(), default=1)
    step = 960 / max(1, len(ready))
    y = lambda n: 112 - 86 * n / max(4, maximum)
    ref = y(1)
    path = " ".join(f'{"M" if not i else "V"} {40 if not i else y(n)} '
                    + (f'{y(n)} ' if not i else "") + f'H {40+(i+1)*step}'
                    for i, n in enumerate(ready.values()))
    rows = "".join(f"<tr><td>{level}</td><td>{n}</td></tr>" for level, n in ready.items())
    ticks = "".join(f'<text x="30" y="{y(n)+4}" text-anchor="end">{n}</text>'
                    f'<path d="M35 {y(n)} H40" stroke="var(--axis)"/>' for n in range(5))
    return (f'<h3>Launches ready by dependency depth</h3><svg viewBox="0 0 1050 158" role="img" '
            f'aria-label="Launches ready by dependency depth, maximum {maximum}">'
            f'<text x="40" y="14">Launches ready · max {maximum}</text>'
            f'<path d="M40 {ref} H1000" stroke="var(--deemph)"/><path d="{path}" fill="none" stroke="var(--ink2)" stroke-width="2"/>'
            f'<text x="44" y="{ref+14}">Executed at once (single serial encoder)</text>'
            f'{ticks}<path d="M40 26 V112 H1000" fill="none" stroke="var(--axis)"/>'
            f'<text x="40" y="133">0</text><text x="520" y="151" text-anchor="middle">Dependency depth</text>'
            f'<text x="1000" y="133" text-anchor="end">{max(ready, default=0)}</text></svg>'
            f'<details><summary>Parallelism table</summary><table><tr><th>Depth</th><th>Launches ready</th></tr>{rows}</table></details>')


def write_capture_report(capture, replay, output, *, timeline=False, top="25", pack=None, timings=None,
                         step_boundary=None, untimed=None, calibration=None, capture_data=None, validation=()):
    from html import escape
    from dataclasses import replace
    import json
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

    import shlex
    from datetime import datetime, timezone

    sections = []
    libraries = graph_library_metadata()
    checks = [f'<p><b>{"PASS" if ok else "FAIL"}</b> · {escape(label)}</p>' for ok, label in validation]
    failed_checks = sum(not ok for ok, _ in validation)
    comparisons = 0
    tests = len(validation)
    buffers = []
    missing_rounds = defaultdict(list)
    equivalent_rounds = defaultdict(list)
    failure_anchors = set()
    has_roles = False
    steps, step_note, labels = logical_steps(list(read_frida_rounds(
        capture, replay, model=model, timings=timings, untimed=untimed, calibration=calibration,
        capture_data=capture_data)), step_boundary)
    for cb, measured, launches in steps:
        missing_bindings = sum(not launch.bindings_available for launch in launches)
        edges = list(capture_edges(launches))
        counts = Counter(e.kind for e in edges)
        uncertainty = [
            f'{count:,} {label} {"edge" if count == 1 else "edges"}'
            for kind, label in (("possible", "possible"), ("?", "unresolved"))
            if (count := counts[kind])
        ]
        show_depth = not (uncertainty or withdrawn or missing_bindings)
        known = [e for e in edges if e.kind not in UNCERTAIN_EDGES]
        stats = schedule(launches, known)
        bound_schedules = [
            schedule([replace(launch, replay_ns=launch.replay_bounds[i]) if launch.replay_bounds else launch
                      for launch in launches], known) for i in (0, 1)
        ]
        layer_pattern = config.get("layer", {}).get("marker_pattern")
        multi_row = layer_pattern and any(
            len(launch.grid) == 3 and launch.grid[1] > 1 and re.search(layer_pattern, launch.name)
            for launch in launches
        )
        if not show_depth or multi_row:
            for result in (stats, *bound_schedules):
                result.update(critical=[], critical_ns=None, parallelism=None)
        lo, hi = [result["critical_ns"] for result in bound_schedules]
        path_text = "Critical path unavailable"
        if lo is not None and hi is not None:
            low, high = f"{lo / 1e6:.3f}", f"{hi / 1e6:.3f}"
            path_text = f"Critical path {low if low == high else f'{low}–{high}'} ms"
        copies = sum(launch.kind == "copy" for launch in launches)
        if any(launch.kind == "copy" and launch.replay_ns is None for launch in launches):
            path_text += " · lower bound, copy time unavailable"
        unknown = Counter((launch.name, b.argument, "access not stated" if launch.source else "source parse failed")
                          for launch in launches for b in launch.bindings if b.access == "unknown")
        for after, argument in {(e.after, e.after_argument) for e in edges if e.kind in UNCERTAIN_EDGES}:
            if any(b.argument == argument and b.access != "unknown" for b in launches[after].bindings):
                unknown[launches[after].name, argument, "overlap unresolved"] += 1
        unknown_rows = "".join(f"<li>{escape(name)} · arg {argument} · {reason} · {n}</li>"
                               for (name, argument, reason), n in sorted(unknown.items()))
        incoming = defaultdict(list)
        for edge in known:
            incoming[edge.after].append(edge)
        dispatches = [i for i, launch in enumerate(launches) if launch.kind == "dispatch"]
        signature = tuple(launches[i].name for i in dispatches)
        ordinals = {i: ordinal for ordinal, i in enumerate(dispatches)}
        produced = {(ordinals[edge.after], edge.after_argument) for edge in known if edge.after in ordinals}
        bindings = {(ordinal, binding.argument): (i, binding)
                    for ordinal, i in enumerate(dispatches) for binding in launches[i].bindings}
        missing = {}
        for prior_cb, prior_bounds, prior_produced, prior_bindings in equivalent_rounds[signature]:
            if None in (lo, hi, *prior_bounds):
                continue
            gap = max(abs(a - b) / max(a, b, 1) for a, b in zip((lo, hi), prior_bounds))
            status = "PASS" if gap <= .01 else "FAIL"
            comparisons += 1
            failed_checks += status == "FAIL"
            checks.append(f"<p><strong>{status}</strong> · Critical paths of identical rounds agree "
                          f"within 1% · CB {prior_cb} vs CB {cb}, {gap:.2%} difference.</p>")
            if status == "FAIL":
                missing_inputs = ((prior_cb, produced - prior_produced, prior_bindings),
                                  (cb, prior_produced - produced, bindings))
                for missing_cb, inputs, bindings_by_arg in missing_inputs:
                    for ordinal, arg in sorted(inputs & bindings_by_arg.keys()):
                        i, binding = bindings_by_arg[ordinal, arg]
                        target = f"missing-cb{missing_cb}-{i}-{arg}"
                        anchor = f' id="{target}"' if target not in failure_anchors else ""
                        failure_anchors.add(target)
                        if anchor:
                            missing_rounds[missing_cb].append((i, arg, binding.offset, target))
                        if missing_cb == cb:
                            missing[i] = target
                        checks.append(f'<p{anchor}><a href="#cb{missing_cb}-{i}">Launch {i} in CB {missing_cb}</a> · '
                                      f'input arg {arg} at offset {binding.offset} has no producer in this capture.</p>')
        equivalent_rounds[signature].append((cb, (lo, hi), produced, bindings))
        if hi is not None and measured is not None:
            timing_ok = hi <= measured
            tests += 1
            failed_checks += not timing_ok
            checks.append(f'<p>CB {cb} · <b>{"PASS" if timing_ok else "FAIL"}</b> · Critical path ≤ measured GPU time</p>')
        if "verified_edge" in calibration and not withdrawn and not missing_bindings:
            rule = config["layer"]
            markers = [i for i, launch in enumerate(launches) if re.search(rule["marker_pattern"], launch.name)]
            producer, consumer = config["residual_edge_arguments"]
            residual = {(e.before, e.after) for e in known
                        if e.before_argument == producer and e.after_argument == consumer}
            connected = sum(pair in residual for pair in zip(markers, markers[1:]))
            expected = len(rule["offsets"]) * rule["count"] * rule["stride"] - 1
            residual_ok = len(markers) == expected + 1 and connected == expected
            verified_edge = next((e for e in known if [e.before, e.after, e.before_argument, e.after_argument,
                                   e.before_line, e.after_line, e.start] == calibration["verified_edge"]), None)
            tests += 2
            failed_checks += sum(not value for value in (residual_ok, verified_edge))
            checks.append(f'<p>CB {cb} · <b>{"PASS" if residual_ok else "FAIL"}</b> · Residual chain '
                          f'({connected}/{expected} consecutive links)</p>'
                          f'<p>CB {cb} · <b>{"PASS" if verified_edge else "FAIL"}</b> · Hand-checked '
                          f'<a href="#cb{cb}-{calibration["verified_edge"][1]}">{escape(calibration["verified_edge_label"])}</a>'
                          + (f' · {escape(verified_edge.buffer)}' if verified_edge else '') + '</p>')
        parallelism = ""
        if lo and hi:
            work_lo, work_hi = (result["parallelism"] * result["critical_ns"] for result in bound_schedules)
            low, high = f"{work_lo / hi:.2f}", f"{work_hi / lo:.2f}"
            ratio = low if low == high else f"{low}–{high}"
            parallelism = f"{ratio}× available parallelism"
        dag = launch_dag(launches, known)
        ranked = []
        edge_summary = ("Dependency evidence unavailable" if withdrawn else
                        f'{counts["exact (same start)"] + counts["exact range"]} exact · {counts["modeled range"]} modeled · '
                        f'{counts["possible"]} possible · {counts["?"]} unresolved · '
                        f'{copies} {"copy" if copies == 1 else "copies"}')
        if missing_bindings:
            edge_summary += f" · bindings unavailable for {missing_bindings} launches"
        uncertain = defaultdict(list)
        for edge in edges:
            if edge.kind in UNCERTAIN_EDGES:
                uncertain[edge.after].append(edge)
        rows = []
        for i, launch in enumerate(launches):
            source = (f'<a href="vscode://file{escape(launch.source.resolve().as_posix())}:{launch.source_line}">Source ↗</a>'
                      if launch.source else "")
            if timeline and launch.kind == "dispatch":
                source += f' <a href="timeline.html?round={cb}&amp;launch={i}">Timeline ↗</a>'
            deps = " · ".join(
                f'<a href="#cb{cb}-{e.before}">#{e.before}</a> {escape(e.kind)} '
                f'{escape(e.buffer)} at byte {e.start:,} (source lines {e.before_line} → {e.after_line})'
                for e in incoming[i])
            for candidate in uncertain[i]:
                deps += (f' <span class="unknown">? {escape(candidate.kind)} writer #{candidate.before} '
                         f'for arg {candidate.after_argument} · {candidate.earlier_candidates:,} earlier candidates</span>')
            if not launch.bindings_available:
                deps = "Bindings unavailable"
            level = f'<td>{stats["depth"][i]}</td>' if show_depth else ""
            rows.append(f'<tr id="cb{cb}-{i}"><td>{i}</td><th>{escape(launch.name)}</th>'
                        f'{level}<td>{deps}</td><td>{source}'
                        + (" · timing bounded" if launch.replay_bounds else "")
                        + (f" · {escape(launch.untimed)}" if launch.untimed else "") + "</td></tr>")
        timing = f"{measured / 1e6:.3f} ms GPU time" if measured is not None else "GPU time unavailable"
        readiness = (" · ".join(["readiness unavailable", *uncertainty]) if not show_depth
                     else f'max {max(stats["ready"].values())} ready at one level')
        schedule_summary = " · ".join(filter(None, (path_text, timing, parallelism, readiness)))
        blocks = repeated_layers(launches)
        diagrams = []
        section_names = ["epilogue"] * len(launches)
        for start, size, count in blocks:
            section_names[:start] = ["prologue"] * start
            for block in range(count):
                first = start + block * size
                section_names[first:first + size] = [f"block {block + 1}"] * size
        cursor = 0
        segments = layer_segments(launches, model)
        annotations = layer_annotations(launches, segments, model)
        roles = role_diagrams(launches, known, annotations, top, calibration.get("median_ns"))
        has_roles |= bool(roles)
        for n in ("10", "25", "50"):
            for rank in ("time", "critical"):
                hidden_rank = "" if not roles and n == top and rank == "time" else " hidden"
                rendered = ranked_diagram(launches, dag, bound_schedules[1], annotations, int(n), rank)
                ranked.append(f'<div data-top="{n}" data-rank="{rank}"{hidden_rank}>{rendered}</div>')
        examples = defaultdict(list)
        for start, end, kind in segments:
            examples[kind].append((start, end))
        layers = [layer_diagram(launches, edges, bound_schedules[1], *ranges[min(1, len(ranges)-1)],
                                f"{config['layer_titles'][kind]} ×{len(ranges)}", annotations, config.get("layer_input"))
                  for kind, ranges in examples.items() if kind in config.get("layer_titles", ())]
        for start, size, count in blocks:
            if cursor < start:
                diagrams.append("<h3>Prologue</h3>" + dependency_diagram(
                    launches, edges, bound_schedules[1], cursor, start, section_names, missing, annotations))
            label = config.get("block_label", "")
            diagrams.append(f"<h3>Block × {count}{label}</h3>")
            signatures = []
            additional_blocks = []
            for block in range(count):
                first = start + block * size
                last = first + size
                signature = {(e.before-first, e.after-first, e.kind, e.before_argument, e.after_argument)
                             for e in edges if first <= e.before < e.after < last}
                signatures.append(signature)
                difference = len(signature ^ signatures[0])
                note = (f" · {difference} internal dependency differences from block 1" if difference else
                        " · same internal dependencies as block 1 (checked)") if block else ""
                diagram = dependency_diagram(launches, edges, bound_schedules[1], first, last, section_names, missing, annotations)
                opened = " open" if block == 0 else ""
                block_html = f'<details name="cb{cb}-blocks"{opened}><summary>Block {block+1}{note}</summary>{diagram}</details>'
                (additional_blocks if block else diagrams).append(block_html)
                cursor = last
            diagrams.append('<details><summary>Other blocks</summary>' + "".join(additional_blocks) + '</details>')
        if cursor < len(launches):
            diagrams.append(("<h3>Epilogue</h3>" if blocks else "") +
                            dependency_diagram(launches, edges, bound_schedules[1], cursor, len(launches),
                                               section_names, missing, annotations))
        unresolved = (f'<details><summary>Unresolved bindings</summary><ul>{unknown_rows}</ul></details>'
                      if unknown_rows else "<p>Unresolved bindings · None</p>")
        level_heading = "<th>Level</th>" if show_depth else ""
        table = ('<table><thead><tr><th>Launch</th><th>Kernel</th>'
                 f'{level_heading}<th>Inputs</th><th>Source</th></tr></thead><tbody>')
        hidden = " hidden" if buffers else ""
        buffers.append(cb)
        full_hidden = "" if top == "all" and not roles else " hidden"
        sections.append(f'<section data-buffer="{cb}" data-has-roles="{int(bool(roles))}"{hidden}><h2>{escape(labels[cb])}</h2>'
                        f'<p>{schedule_summary}</p>'
                        f'<p>{edge_summary}</p>'
                        + "".join(roles + ranked)
                        + f'<div data-top="all" data-rank="time"{full_hidden}><p>Showing all {len(launches)} launches.</p>'
                        + "".join(diagrams)
                        + (parallelism_chart(stats["ready"]) if show_depth else "") + unresolved + "</div>"
                        + ('<h2>Inside a layer</h2><p>Arrows match a producer’s Metal argument to the consumer’s input. '
                           'Select all individual launches to open the block map.</p>' + "".join(layers) if layers else "")
                        + f'<details><summary>Launches and source links</summary>{table}'
                        + "".join(rows) + "</tbody></table></details></section>")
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
    if not buffers:
        output.write_text('<!doctype html><title>Dependency graph</title><p>No complete command-buffer launch sequences.</p>'
                          + ('<h2>Limits</h2>' + capture_limits if capture_limits else ""))
        return
    command = shlex.join(["framework/bin/dbtp", "report", str(output.parent.parent)] if timeline else
                         ["framework/bin/dbtp", "graph", str(capture), str(replay or "-"), str(output), "--top", top]
                         + (["--model", pack] if pack else []))
    timeline_link = '<p><a href="timeline.html">Open timeline</a></p>' if timeline else ""
    if withdrawn:
        timeline_link += (f'<p class="callout">Dependencies and critical-path metrics {WITHDRAWN}. '
                          'The launch order and independent reference timings remain available.</p>')
    timeline_limit = "" if timeline else " Timeline links await the live rebuild."
    stamp = datetime.fromtimestamp(capture.stat().st_mtime, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    check_total = tests + comparisons
    if check_total:
        status = "FAIL" if failed_checks else "PASS"
        check_summary = f"<strong>{status}</strong> · {check_total-failed_checks}/{check_total} checks passed"
    else:
        check_summary = "no checks run"
    options = "".join(f'<option value="{cb}">{escape(labels[cb])}</option>' for cb in buffers)
    top_options = "".join(f'<option value="{value}"{" selected" if value == top else ""}>{value}</option>'
                          for value in ("10", "25", "50", "all"))
    failure_banner = ""
    if missing_rounds:
        details = " · ".join(f'<a href="#{target}">CB {cb} · launch {index}, arg {arg} at byte {offset:,}</a>'
                             for cb, items in sorted(missing_rounds.items()) for index, arg, offset, target in items)
        failure_banner = f'<p class="callout"><strong>Producer missing in capture</strong> · {details}</p>'
    legend = "".join(f'<span class="swatch" style="background:var(--d{i})">D{i}</span>' for i in range(1, 6))
    output.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>Program dependencies</title><style>'
        ':root{color-scheme:light dark;--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--deemph:#c2c2c2;--axis:#c2c2c2;'
        '--d1:#84b9f3;--d2:#519ced;--d3:#257de0;--d4:#1b64be;--d5:#0f4a96}'
        '@media(prefers-color-scheme:dark){:root{--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;'
        '--deemph:#474747;--axis:#474747;--d1:#1757ac;--d2:#2370cd;--d3:#338ced;--d4:#6aabf1;--d5:#9dc8f7}}'
        'body{font:15px system-ui;max-width:1050px;margin:1rem auto;padding:0 1rem;background:var(--page);color:var(--ink)}'
        'h1,h2,h3,p{margin:.55rem 0}h1{font-size:1.9rem}h2{font-size:1.3rem}h3{font-size:1rem}'
        'p,li{overflow-wrap:anywhere}svg{display:block;width:100%;background:var(--surface)}svg text{fill:var(--ink);font-size:13px}'
        'svg .node-label,.edge-label{font-size:13px;paint-order:stroke;stroke:var(--surface);stroke-width:3px;pointer-events:none}'
        'svg a:hover rect,svg a:focus rect{stroke:var(--ink);stroke-width:2px}'
        '.callout,aside{background:var(--surface);padding:12px}.layer-detail{overflow:auto}.layer-detail svg{min-width:1000px}'
        'aside{position:fixed;inset:16px 16px auto auto;width:min(420px,85vw);max-height:75vh;overflow:auto;'
        'box-shadow:0 2px 18px #0005;pointer-events:none;z-index:2}'
        'td,th{text-align:left;overflow-wrap:anywhere;padding:.4rem;border-bottom:1px solid var(--deemph)}'
        '.swatch{display:inline-block;padding:2px 8px;color:#191919;text-shadow:0 0 3px white,0 0 3px white}'
        'tr:target{outline:2px solid var(--ink)}summary{cursor:pointer;padding:.5rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}'
        '</style><h1>Program: dependencies</h1>'
        f'<p>Frida · {escape(capture.name)} · capture file dated {stamp}</p>'
        + timeline_link
        + f'<p>{escape(step_note)}</p><label>Step <select id="buffer-picker">{options}</select></label>'
        + f' <label>Show top <select id="top-picker">{top_options}</select></label>'
        ' <label>Rank by <select id="rank-picker">'
        + ('<option value="role">Total time per role</option>' if has_roles else '')
        + '<option value="time">Individual launches</option>'
        '<option value="critical">Individual launches on the critical path</option></select></label>'
        + failure_banner
        + f'<details id="validation"><summary>Validation · {check_summary}</summary>' + "".join(checks) + '</details>'
        + f'<p>Compute density {legend} · increasing FLOP/B · gray means unavailable or spans bins</p>'
        '<p>Edges · exact solid · modeled lighter · possible and unresolved ? · critical path has heavier edges and outlines</p>'
        + "".join(sections)
        + f'<details><summary>Reproduce this by hand</summary><pre>{escape(command)}</pre>'
        + metal_reproduction(output, "report" if timeline else "graph") + '</details>'
        + '<h2>Limits</h2><p>Graph-mode intervals may include recording overhead. '
        'Critical paths use replay timing where available. Available parallelism is total replayed kernel time divided by critical path. '
        f'The single serial encoder is a reference. GPU overlap is unmeasured.{timeline_limit}</p>'
        + capture_limits
        + f'<details><summary>Graph library manifest</summary><pre>{escape(json.dumps(libraries, sort_keys=True, indent=2))}</pre></details>'
        '<aside id="node-card" hidden></aside><script>'
        'const card=document.querySelector("#node-card");'
        'for(const node of document.querySelectorAll("[data-card]")){'
        'const show=()=>{card.replaceChildren(document.getElementById(node.dataset.card).content.cloneNode(true));card.hidden=false};'
        'const hide=()=>{card.hidden=true};'
        'node.addEventListener("pointerenter",show);node.addEventListener("focus",show);'
        'node.addEventListener("pointerleave",hide);node.addEventListener("blur",hide);}'
        'const picker=document.querySelector("#buffer-picker");'
        'const panels=document.querySelectorAll("[data-buffer]");'
        'function select(value){picker.value=value;for(const panel of panels)panel.hidden=panel.dataset.buffer!==value}'
        'const topPicker=document.querySelector("#top-picker"),rankPicker=document.querySelector("#rank-picker");'
        'function viewRank(){const panel=[...panels].find(p=>!p.hidden);'
        'const role=rankPicker.querySelector("[value=role]");'
        'if(role)role.disabled=panel.dataset.hasRoles==="0";'
        'const critical=rankPicker.querySelector("[value=critical]");'
        + f'critical.disabled={str(withdrawn).lower()}||topPicker.value==="all";'
        'if(rankPicker.selectedOptions[0].disabled)rankPicker.value="time";'
        'for(const view of document.querySelectorAll("[data-top]"))'
        'view.hidden=view.dataset.top!==topPicker.value||view.dataset.rank!==rankPicker.value}'
        'picker.addEventListener("change",()=>{select(picker.value);viewRank()});'
        'topPicker.addEventListener("change",viewRank);rankPicker.addEventListener("change",viewRank);viewRank();'
        'function reveal(){const id=location.hash.slice(1);const row=document.getElementById(id);if(!row)return;'
        'const panel=row.closest("[data-buffer]");if(panel){select(panel.dataset.buffer);viewRank()}'
        'const details=row.closest("details");if(details)details.open=true;row.scrollIntoView()}'
        'addEventListener("hashchange",reveal);reveal();</script>')


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Render dependencies from a Frida GPU capture")
    parser.add_argument("capture", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--top", choices=("10", "25", "50", "all"), default="25")
    options = parser.parse_args()
    write_capture_report(options.capture, options.replay, options.output, top=options.top)
