# SPDX-License-Identifier: MIT
"""Flame view payload: every ordered GPU launch with the CPU code path that encoded it."""
from collections import Counter
import json
from pathlib import Path
import re
import shutil

from .graph import GUIDE_RIDGE
from .report import step_kinds
from .symbols import vscode

FORMAT = 1
# frida/scripts/fprof_v2.c keeps the 8 innermost frames of each Metal call site (char frames[8][256]).
FRIDA_FRAME_LIMIT = 8


def call_site_frames(capture):
    """{call-site id: frames, innermost first} from a dbtp.capture/2 kernel table."""
    return {site["id"]: list(site["frames"]) for kernel in capture.get("kernels", ())
            for site in kernel.get("call_sites") or () if site.get("id") and site.get("frames")}


def frame_limit(capture):
    """How many innermost frames the capture keeps per call site, or None when unknown."""
    if capture.get("call_site_frame_limit"):
        return capture["call_site_frame_limit"]
    return FRIDA_FRAME_LIMIT if capture.get("tool") == "frida" else None


def display_frame(frame):
    """Drop the image name: 'tensorfold-native!forward.run' -> 'forward.run'."""
    return frame.split("!", 1)[1] if "!" in frame else frame


def layer_kind(label):
    """'L12 Attn' -> 'Attn layers', so the merged view can fold layers of one type."""
    if label is None:
        return None
    match = re.match(r"^L\d+ (.+)$", label)
    return f"{match.group(1)} layers" if match else label


class Interned(list):
    def __init__(self):
        super().__init__()
        self.ids = {}

    def id(self, value):
        if value not in self.ids:
            self.ids[value] = len(self)
            self.append(value)
        return self.ids[value]


def shared_leaf(stacks):
    """Innermost frames every stack ends in, keeping at least each stack's outermost frame."""
    if not stacks:
        return []
    leaf = []
    for frames in zip(*stacks):
        if len(set(frames)) != 1 or len(leaf) + 1 >= min(map(len, stacks)):
            break
        leaf.append(frames[0])
    return leaf


def grafted(stacks, limit):
    """{site: (root-first frames, inferred count)}.

    The capture keeps `limit` innermost frames, so a stack of exactly that depth may have lost its outer
    callers. When every other stack that calls through its outermost frame agrees on the callers above it,
    those callers are prepended and counted as inferred. Conflicting callers, shorter stacks and an unknown
    limit leave stacks as recorded.
    """
    result = {}
    for site, frames in stacks.items():
        prefix = ()
        if limit and len(frames) == limit:
            prefixes = [other[:other.index(frames[0], 1)] for other in stacks.values() if frames[0] in other[1:]]
            longest = max(prefixes, key=len, default=())
            if all(longest[len(longest) - len(p):] == p for p in prefixes):
                prefix = longest
        result[site] = (prefix + frames, len(prefix))
    return result


def ridge_of(peaks):
    gflops, gbs = peaks.get("GFLOP/s"), peaks.get("GB/s")
    if gflops and gbs:
        return gflops / gbs, f"measured peaks: {gflops / 1000:.2f} TFLOP/s ÷ {gbs:g} GB/s"
    return GUIDE_RIDGE, "the viz guide's reference ridge; this run records no peaks"


def step_order(value):
    return (0, value) if isinstance(value, (int, float)) else (1, str(value))


def shape_text(args):
    grid = args.get("grid")
    if not grid:
        return None
    text = "grid " + "×".join(map(str, grid))
    return text + " · group " + "×".join(map(str, args["group"])) if args.get("group") else text


def flame_payload(slices, call_sites, peaks, frame_limit=None):
    """Columnar payload for flame.html and flame-graph.html, or None without ordered launches."""
    launches = [s for s in slices if s["kind"] == "gpu_kernel" and "launch_index" in s.get("args", {})]
    if not launches:
        return None
    launches.sort(key=lambda s: (step_order(s["args"].get("round")), s["args"]["launch_index"]))
    buffers = {s["id"]: s for s in slices if s["kind"] == "command_buffer"}
    used = {s["args"]["call_site_id"] for s in launches if s["args"].get("call_site_id") in call_sites}
    leaf = shared_leaf([call_sites[site] for site in sorted(used)])
    frames, stacks, kernels, layers, roles, phases, shapes, sources = (Interned() for _ in range(8))
    stacks.id(())
    site_stack, inferred = {}, {}
    for site, (rooted, extra) in grafted({site: tuple(reversed(call_sites[site])) for site in sorted(used)}, frame_limit).items():
        stack = stacks.id(tuple(frames.id(display_frame(f)) for f in rooted[:len(rooted) - len(leaf)]))
        site_stack[site] = stack
        inferred[stack] = min(extra, inferred.get(stack, extra))
    kernel_names, source_urls = [], []
    columns = {key: [] for key in ("step", "index", "kernel", "stack", "layer", "role", "phase", "shape",
                                   "source", "start", "dur", "flops", "bytes")}
    steps, step_ids = [], {}
    for row in launches:
        args, counters = row["args"], row.get("counters", {})
        step = args.get("round")
        if step not in step_ids:
            step_ids[step] = len(steps)
            steps.append(dict(round=step, label=args.get("step_label") or f"step {step}", first=len(columns["step"]),
                              count=0, buffers=set(), phases=Counter(), timed=True))
        current = steps[step_ids[step]]
        current["count"] += 1
        current["buffers"].add(args.get("command_buffer"))
        phase = args.get("phase") or "unknown"
        current["phases"][phase] += 1
        kernel = kernels.id((row.get("short_name") or row["name"], row["name"]))
        if kernel == len(kernel_names):
            kernel_names.append(row["name"])
            source_urls.append(vscode(row.get("source")))
        timed = row.get("start_ns") is not None and row.get("dur_ns") is not None
        current["timed"] &= timed
        read, written = counters.get("bytes_read"), counters.get("bytes_written")
        tags = row.get("counter_source", {})
        source = tags.get("flops") or tags.get("bytes_read")
        shape = shape_text(args)
        for key, value in (
                ("step", step_ids[step]), ("index", args["launch_index"]), ("kernel", kernel),
                ("stack", site_stack.get(args.get("call_site_id"), 0)),
                ("layer", layers.id(args["layer"]) if args.get("layer") else -1),
                ("role", roles.id(args["role"]) if args.get("role") else -1),
                ("phase", phases.id(phase)), ("shape", shapes.id(shape) if shape else -1),
                ("source", sources.id(source) if source else -1),
                ("start", row["start_ns"] if timed else None), ("dur", row["dur_ns"] if timed else None),
                ("flops", counters.get("flops")),
                ("bytes", read + written if read is not None and written is not None else None)):
            columns[key].append(value)
    for step in steps:
        members = [buffers.get(cb) for cb in step.pop("buffers")]
        measured = all(b and b.get("time_source") == "measured" and b.get("start_ns") is not None
                       and b.get("dur_ns") is not None for b in members)
        start = min(b["start_ns"] for b in members) if measured else None
        step.update(phase=step.pop("phases").most_common(1)[0][0], kind=-1, start=start,
                    dur=max(b["start_ns"] + b["dur_ns"] for b in members) - start if measured else None)
    by_label = {step["label"]: i for i, step in enumerate(steps)}
    kinds = []
    # step_kinds expects a layer label on every launch; unlabelled steps get kind -1.
    for label, labels, _ in step_kinds([s for s in launches if s["args"].get("layer")]):
        members = [by_label[name] for name in labels if name in by_label]
        if not members:
            continue
        for i in members:
            steps[i]["kind"] = len(kinds)
        kinds.append(dict(label=label, phase=steps[members[0]]["phase"], steps=members))
    ridge, ridge_source = ridge_of(peaks)
    return dict(format=FORMAT, ridge=ridge, ridgeSource=ridge_source, hasStacks=any(columns["stack"]),
                leaf=[display_frame(f) for f in leaf], frames=list(frames), stacks=[list(s) for s in stacks],
                stackInferred=[inferred.get(i, 0) for i in range(len(stacks))],
                kernels=[short for short, _ in kernels], kernelNames=kernel_names, sourceUrls=source_urls,
                layers=list(layers), layerKinds=[layer_kind(label) for label in layers], roles=list(roles),
                phases=list(phases), shapes=list(shapes), sources=list(sources), steps=steps, kinds=kinds,
                launches=columns)


VIEWER = Path(__file__).parent / "viewer"


GPU_PAGES = (("flame.html", "flame.html", "code flame chart", "Code flame chart"),
             ("flame-graph.html", "flame-graph.html", "merged flame graph", "Merged flame graph"))
CPU_PAGES = (("cpu-flame.html", "flame.html", "code flame chart", "Code flame chart"),
             ("cpu-flame-graph.html", "flame-graph.html", "merged flame graph", "Merged flame graph"))


def _write_pages(directory, payload, title, identity, pages, templates):
    from .theme import header, inline_theme, report_pages
    data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    (directory / "flame-data.js").write_text(f"const FLAME = {data};\n")
    for name in ("flame-core.js", "flame.css"):
        shutil.copyfile(VIEWER / name, directory / name)
    pages = pages or report_pages(flame=True)
    for template, name, view, label in templates:
        top = header("", identity, pages, label, title_html=f"{title} · {view}")
        page = inline_theme((VIEWER / template).read_text()).replace("@HEADER@", top)
        (directory / name).write_text(page.replace("@TITLE@", title))


def write_flame_pages(directory, payload, title, identity=(), pages=None):
    """Write flame-data.js, flame-core.js and the GPU flame pages into a report directory.

    title is HTML-escaped already; identity is the header's workload · tool · run line and pages the
    run's sibling pages (dbtp.theme.report_pages)."""
    _write_pages(directory, payload, title, identity, pages, GPU_PAGES)


def write_cpu_flame_pages(directory, payload, title, identity=(), pages=None):
    """The CPU flame chart and merged flame graph (dbtp.callpaths.cpu_flame_payload), at the same paths.

    The ordered events go to flame-events.js, which only the flame chart loads."""
    _write_pages(directory, {k: v for k, v in payload.items() if k != "events"}, title, identity, pages, CPU_PAGES)
    events = json.dumps(payload.get("events", []), separators=(",", ":"))
    (directory / "flame-events.js").write_text(f"const FLAME_EVENTS = {events};\n")
