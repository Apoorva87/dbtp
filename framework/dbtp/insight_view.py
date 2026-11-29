# SPDX-License-Identifier: MIT
"""Render an interactive, offline Metal evidence report."""

from collections import defaultdict
from hashlib import sha256
from html import escape
import json
from pathlib import Path

from .gpu.model import short_name
from .insight_supplement import load_replay_supplement
from .report import json_text
from .symbols import vscode


def shader_links(output, shaders, pipeline, written):
    if shaders is None or not pipeline.get("source_file"):
        return None
    source = (shaders / Path(pipeline["source_file"]).name).resolve()
    if not source.is_relative_to(shaders.resolve()) or not source.is_file():
        return None
    content = source.read_bytes()
    fingerprint = sha256(content).hexdigest()
    if fingerprint != pipeline.get("source_sha256"):
        raise ValueError(f"Shader source hash differs for {source.name}")
    lines = content.decode().splitlines()
    line = pipeline.get("source_line")
    if not isinstance(line, int) or not 1 <= line <= len(lines):
        return None
    target = f"shader-{fingerprint}.html"
    path = output / target
    if target not in written:
        listing = "\n".join(f'<span id="L{i}"><a href="#L{i}">{i:4}</a>  {escape(value)}</span>'
                            for i, value in enumerate(lines, 1))
        path.write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Metal shader · dbtp</title>
<style>
:root {{ color-scheme:light dark }}
body {{ margin:24px; font-family:system-ui }}
pre {{ overflow:auto }}
pre span {{ display:block }}
span:target {{ background:Highlight; color:HighlightText }}
a {{ color:inherit }}
</style>
<h1>Metal shader</h1><p>Verified SHA-256 <code>{fingerprint}</code></p>
<pre>{listing}</pre>
</html>
""", encoding="utf-8")
        written.add(target)
    return {"line": line, "html": f"{target}#L{line}",
            "editor": vscode({"file": str(source), "line": line})}


def render_insight(input_path, output, shaders=None, replay_supplement=None):
    raw = input_path.read_bytes()
    actual = json.loads(raw)
    if actual.get("schema") != "dbtp.kernels/1":
        raise ValueError("Expected dbtp.kernels/1 evidence")
    fingerprint = sha256(raw).hexdigest()
    supplement = (load_replay_supplement(actual, fingerprint, *replay_supplement, output)
                  if replay_supplement else None)
    output.mkdir(parents=True, exist_ok=True)
    written = set()
    pipelines = [{
        "name": pipeline["function"],
        "short": short_name(pipeline["function"]),
        "sha256": pipeline.get("source_sha256"),
        "links": shader_links(output, shaders, pipeline, written),
    } for pipeline in actual["pipelines"].values()]
    pipeline_index = {key: i for i, key in enumerate(actual["pipelines"])}
    joins, graphs = [], []
    join_indexes, graph_indexes = {}, {}

    def index(values, indexes, item):
        key = json_text(item)
        if key not in indexes:
            indexes[key] = len(values)
            values.append(item)
        return indexes[key]

    launches = defaultdict(list)
    for row in actual["kernels"]:
        entries = launches[row["step"]]
        if row["launch"] != len(entries):
            raise ValueError("Expected consecutive launch indices within each command buffer")
        atlas = index(joins, join_indexes, row["join"])
        entries.append([pipeline_index[row["pipeline_id"]], row["signature"],
                        row["replay_candidate"], row["time_ns"], atlas])
    steps = []
    for step in actual["steps"]:
        entry = step["step"]
        if len(launches[entry]) != step["launch_count"]:
            raise ValueError(f"Launch counts differ for command buffer {entry}")
        graph = step["graph"]
        graph_id = index(graphs, graph_indexes, {k: graph[k] for k in (
            "depth", "edges", "edge_counts", "span_lower_bound_ns", "ready_concurrency")})
        steps.append({"id": entry, "interval": step["gpu_interval_ns"], "coverage": step["coverage"],
                      "budget": step["budget"], "graph": graph_id, "launches": launches[entry]})
    if not steps or sum(len(step["launches"]) for step in steps) != len(actual["kernels"]):
        raise ValueError("The report cannot account for every captured launch")
    payload = {
        "sha256": fingerprint, "supplement": supplement,
        "pipelines": pipelines, "joins": joins, "graphs": graphs, "steps": steps,
        "signatures": actual["captured_signatures"],
        "coverage": actual["coverage"], "duty": actual["gpu_duty"],
        "references": actual["references"], "baseline_ns": actual["replay_baseline"]["baseline_ns"],
        "replay": [{key: replay[key] for key in ("role", "layer", "key", "footprint", "footprint_basis",
                                                "budget", "signature")} for replay in actual["replay"]],
    }
    text = (Path(__file__).parent / "viewer/insight.html").read_text()
    path = output / "index.html"
    path.write_text(text.replace("@DATA@", json_text(payload).replace("<", "\\u003c")), encoding="utf-8")
    return path
