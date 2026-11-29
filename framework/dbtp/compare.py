# SPDX-License-Identifier: MIT
"""Cross-tool counts with explicit scope and explanations for differences."""
from collections import defaultdict
from html import escape
from itertools import combinations
import json
from math import ceil, floor, log2
from pathlib import Path
import re

from .backends.frida import _parse_stalker_report
from .backends.qemu_support import report as qemu_report
from .report import command_line, relative_href, short_name
from .run import ROOT
from .trace import load

TOOL_NAMES = {"frida": "Frida", "dynamorio": "DynamoRIO", "qemu": "QEMU"}
METRICS = {
    "calls": "Calls", "flops": "FLOPs", "bytes_read": "Read bytes",
    "bytes_written": "Written bytes", "blocks": "Blocks / TBs", "launches": "Launches",
}


EXPECTED = (("calls", re.compile(r"^expected calls: (.*)$", re.M)),
            ("flops", re.compile(r"^expected FLOPs[^:]*: (.*)$", re.M)),
            ("bytes", re.compile(r"^expected bytes: (.*)$", re.M)))


def program_expectations(paths):
    """Per-function counts the workload prints about itself, from the first run output that has them."""
    for path in paths:
        for log in sorted((path / "raw").rglob("*")):
            if not log.is_file() or log.stat().st_size > 1 << 20:
                continue
            text = log.read_text(errors="replace")
            if "expected " not in text:
                continue
            expected = defaultdict(dict)
            for kind, pattern in EXPECTED:
                match = pattern.search(text)
                if not match:
                    continue
                if kind == "bytes":
                    for part in match[1].split(";"):
                        function, *pairs = part.split()
                        for key, _, value in (pair.partition("=") for pair in pairs):
                            metric = {"read": "bytes_read", "write": "bytes_written"}.get(key)
                            if metric and value.isdigit():
                                expected[function][metric] = int(value)
                    continue
                for function, _, value in (pair.partition("=") for pair in match[1].split()):
                    if function != "total" and value.isdigit():
                        expected[function][kind] = int(value)
            if expected:
                return expected, log
    return {}, None


def collect_counts(path, trace, scope, aliases):
    tool = trace["run"]["tool"]
    stalker = path / "raw/stalker.log"
    # Frida traces written before 2026-11-29 omit zero counters, FP32, FP16 and block counts, so those
    # runs fall back to the raw report. Newer traces carry every counter per module-qualified slice; the
    # name-keyed raw report would double-count a function name that appears in two modules.
    complete = any("entries" in row.get("counters", {}) for row in trace["slices"] if row["kind"] == "cpu_function")
    raw = {r["function"].split("!", 1)[-1]: r for r in _parse_stalker_report(stalker)} if (
        tool == "frida" and stalker.is_file() and not complete
    ) else {}
    groups = defaultdict(lambda: defaultdict(int))
    for row in trace["slices"]:
        kind = row["kind"]
        if kind not in {"cpu_function", "gpu_kernel"}:
            continue
        name, counters, args = row["name"], row["counters"], row["args"]
        if kind == "gpu_kernel":
            shapes = [args.get("grid"), args.get("group")]
            label = name + (" " + " / ".join("×".join(map(str, shape)) for shape in shapes if shape)
                            if any(shapes) else "")
            groups[label]["launches"] += counters.get("launches", 1)
            continue
        label = next((key for key, patterns in aliases.items()
                      if tool in patterns and re.search(patterns[tool], name)), name)
        if scope and label not in scope:
            continue
        if name in raw:
            record = raw[name]
            values = dict(calls=int(record["calls"]), flops=sum(int(record[field]) for field in
                          ("flops_dp", "flops_sp", "flops_hp")),
                          bytes_read=int(record["ld_bytes"]), bytes_written=int(record["st_bytes"]),
                          blocks=int(record["block_execs"]))
        else:
            values = dict(calls=counters.get("calls", args.get("calls")),
                          flops=counters.get("flops", counters.get("flops_dp")),
                          bytes_read=counters.get("bytes_read", counters.get("ld_bytes")),
                          bytes_written=counters.get("bytes_written", counters.get("st_bytes")),
                          blocks=counters.get("blocks", counters.get("tb_exec", counters.get("basic_blocks"))))
        for metric, count in values.items():
            if count is not None:
                groups[label][metric] += count
    return groups


def classify(function, metric, left, right, a, b, config, output):
    if "unsupported" in left or "unsupported" in right:
        limits = [item["unsupported"] for item in (left, right) if "unsupported" in item]
        return "Unsupported", " ".join(
            f'{escape(limit["reason"])} <a href="{relative_href(ROOT / limit["evidence"], output)}">Evidence</a>.'
            for limit in limits)
    if a is None or b is None:
        return "Unavailable", "One capture has no value for this function or counter."
    distinct_tools = left["tool"] != right["tool"]
    cross_format = (left["tool"] == "qemu") != (right["tool"] == "qemu")
    if cross_format:
        counter = f"{function}.{metric}"
        if reason := config.get("codegen", {}).get(counter):
            linux = relative_href(ROOT / "qemu/REPORT.md", output)
            links = f'<a href="{linux}">Linux evaluation</a>'
            if apple := config.get("codegen_evidence", {}).get(counter):
                links += f' · <a href="{relative_href(ROOT / apple, output)}">Apple Clang disassembly</a>'
            return "Codegen", f"{escape(reason)} {links}."
        notes = {
            "blocks": "Mach-O and ELF have different instruction streams, and the tools use different block boundaries.",
            "bytes_read": "The Mach-O and ELF builds can execute different loads, including stack and library accesses.",
            "bytes_written": "The Mach-O and ELF builds can execute different stores, including stack and library accesses.",
        }
        explanation = notes.get(metric, "The runs profiled different Mach-O and ELF builds.")
        if reason := config.get("binary_notes", {}).get(counter):
            evidence = relative_href(ROOT / "qemu/REPORT.md", output)
            explanation += f' {escape(reason)} <a href="{evidence}">Evaluation</a>.'
        links = [f'<a href="{relative_href(ROOT / target, output)}">{label} disassembly</a>'
                 for label, target in config.get("binary_evidence", {}).items()]
        if links:
            explanation += " " + " · ".join(links)
        return "Different binary", explanation
    if left.get("binary_sha256") and right.get("binary_sha256") and left["binary_sha256"] != right["binary_sha256"]:
        return "Different binary", "The recorded binary hashes differ."
    if metric == "blocks" and distinct_tools:
        return "TB semantics", "Block boundaries depend on the translator and counting method."
    return "Unexplained", "The captures differ. The available evidence does not establish the cause."


def axis_position(log_ratio, scale):
    lo, hi = scale
    return 14 + 152 * (log_ratio - lo) / (hi - lo)


def spread_axis(scale):
    ticks = "".join(
        f'<g transform="translate({axis_position(tick, scale):.3f} 0)">'
        f'<line y1="0" y2="6" stroke="currentColor"/><text y="19" text-anchor="middle">{label}</text></g>'
        for tick, label in ((-1, "×0.5"), (0, "×1"), (1, "×2"))
    )
    return f'<svg width="180" height="23" aria-label="Shared log₂ scale relative to Frida">{ticks}</svg>'


def spread(values, columns, baseline, metric, scale):
    if baseline is None:
        return ""
    changed = [(column, value) for column, value in zip(columns, values)
               if value is not None and value != baseline]
    if not changed:
        return ""
    if not baseline and metric not in {"bytes_read", "bytes_written"}:
        return '<span class="delta">Frida = 0</span>'

    deltas = []
    for column, value in changed:
        if metric in {"bytes_read", "bytes_written"}:
            delta = f"{value-baseline:+,} B"
        elif metric == "blocks" and value:
            delta = f"×{value/baseline:.2f}"
        else:
            proportion = 100 * (value - baseline) / baseline
            delta = f"{proportion:+.2f}%" if abs(proportion) >= 0.005 else f"{proportion:+.2g}%"
        deltas.append(f'{escape(column["label"])} {delta.replace("-", "−")}')
    text = '<span class="delta">' + "<br>".join(deltas) + '</span>'
    if not baseline:
        return text + '<small>Frida = 0</small>'
    points = defaultdict(list)
    for column, value in zip(columns, values):
        if value:
            points[value].append(column)
    x1, x2 = (axis_position(log2(v / baseline), scale) for v in (min(points), max(points)))
    reference = axis_position(0, scale)
    svg = [f'<svg width="180" height="22" role="img" aria-label="Counts relative to Frida">'
           f'<line x1="{reference:.3f}" x2="{reference:.3f}" y1="0" y2="22" class="reference"/>'
           f'<line x1="{x1:.3f}" x2="{x2:.3f}" y1="11" y2="11" stroke="currentColor"/>']
    for value, tools in points.items():
        x = axis_position(log2(value / baseline), scale)
        for depth, column in enumerate(reversed(tools)):
            radius = min(3 + 2 * (len(tools) - depth - 1), 9)
            svg.append(f'<circle cx="{x:.3f}" cy="11" r="{radius}" fill="var(--{column["tool"]})">'
                       f'<title>{escape(column["label"])} {value:,}</title></circle>')
    if any(value == 0 for _, value in changed):
        text += '<small>Zero counts appear in the table.</small>'
    return "".join(svg) + "</svg>" + text


def difference_rows(function, label, metric, columns, values, config, output):
    priority = {"dynamorio": 0, "frida": 1, "qemu": 2}
    attach = config.get("attach_point", {})
    has_attach_evidence = (function == attach.get("function") and metric in attach.get("metrics", []) and
                           any(column["tool"] == "frida" and "path" in column and
                               column["path"].name == attach["frida_run"] for column in columns))
    three_tools_two_counts = (len(columns) == 3 and len(set(values)) == 2 and None not in values and
                              len({column["tool"] for column in columns}) == 3)
    groups = {}
    for index, (column, value) in enumerate(zip(columns, values)):
        key = ("count", value) if value is not None else ("unavailable", index)
        groups.setdefault(key, []).append((column, value))
    for left_group, right_group in combinations(groups.values(), 2):
        classifications = defaultdict(lambda: ([], []))
        same_binary = None
        for left, a in left_group:
            for right, b in right_group:
                if a == b:
                    continue
                category = classify(function, metric, left, right, a, b, config, output)
                native_pair = {left["tool"], right["tool"]} == {"frida", "dynamorio"}
                if native_pair and category[0] in {"Unexplained", "TB semantics"}:
                    if has_attach_evidence and category[0] == "Unexplained":
                        category = "Attach point", escape(attach["reason"])
                    same_binary = category
                left_tools, right_tools = classifications[category]
                if left not in left_tools:
                    left_tools.append(left)
                if right not in right_tools:
                    right_tools.append(right)
        if three_tools_two_counts and classifications:
            # Prefer the controlled comparison when one tool disagrees with two matching tools.
            category = same_binary or next(iter(classifications))
            classifications = {category: ([column for column, _ in left_group],
                                          [column for column, _ in right_group])}
        for (category, explanation), (left_tools, right_tools) in classifications.items():
            baseline, comparison = left_group[0][1], right_group[0][1]
            # Show native → guest, and use DynamoRIO as the reference for native-only disagreements.
            if min(priority[item["tool"]] for item in left_tools) > min(priority[item["tool"]] for item in right_tools):
                left_tools, right_tools = right_tools, left_tools
                baseline, comparison = comparison, baseline
            pair = escape(" = ".join(item["label"] for item in left_tools) + " ↔ " +
                          " = ".join(item["label"] for item in right_tools))
            magnitude = "—"
            if baseline is not None and comparison is not None:
                delta = comparison - baseline
                units = " B" if metric in {"bytes_read", "bytes_written"} else ""
                magnitude = f"{delta:+,}{units}"
                if baseline:
                    percentage = 100 * delta / baseline
                    precision = "+.2f" if abs(percentage) >= 0.005 else "+.2g"
                    magnitude += f" ({percentage:{precision}}%)"
                magnitude = magnitude.replace("-", "−")
            if has_attach_evidence:
                link = relative_href(ROOT / attach["evidence"], output)
                explanation += f' <a href="{link}">Frida attach-point check</a>.'
            yield (f"<tr><td>{escape(short_name(function))} · {label}</td><td>{pair}</td>"
                   f'<td class="number">{magnitude}</td><td>{category}</td><td>{explanation}</td></tr>')


def compare(paths, spec, output):
    config = spec.get("qemu", {}).get("comparison", {})
    scope = config.get("functions") or spec.get("compare", {}).get("cpu_functions", [])
    columns, recipes = [], []
    workload = None
    for path in paths:
        trace = load(path / "trace.json")
        workload = workload or trace["run"]["workload"]
        if trace["run"]["workload"] != workload:
            raise ValueError("Compare runs must use the same workload")
        manifest = json.loads((path / "manifest.json").read_text())
        tool = trace["run"]["tool"]
        if tool not in TOOL_NAMES:
            raise ValueError(f"Unknown comparison tool: {tool}")
        label = TOOL_NAMES[tool]
        binary_sha256 = manifest.get("binary_sha256")
        if tool == "qemu":
            guest = manifest.get("spec", {}).get("qemu", {}).get("guest_binary")
            binary_sha256 = manifest.get("hashes", {}).get(guest)
        columns.append(dict(tool=tool, label=label, path=path,
                            binary_sha256=binary_sha256,
                            groups=collect_counts(path, trace, scope, config.get("aliases", {}))))
        commands = "\n".join(command_line(command) for command in manifest.get("commands", []))
        if "qemu" in manifest:
            recipes.append(f'<details><summary>{label} · {escape(path.name)}</summary>'
                           f'<pre>{escape(commands)}</pre>{qemu_report.reproduction(manifest, output)}</details>')
    for column in columns:
        if sum(other["tool"] == column["tool"] for other in columns) > 1:
            column["label"] += " · " + column["path"].name
    for tool, limit in config.get("unsupported", {}).items():
        if not any(column["tool"] == tool for column in columns):
            columns.append(dict(tool=tool, label=TOOL_NAMES[tool], groups={}, unsupported=limit))

    functions = scope or sorted({function for column in columns for function in column["groups"]})
    if not functions or not any(column["groups"] for column in columns):
        raise ValueError("Runs have no comparable per-slice counts")
    frida = next((i for i, column in enumerate(columns)
                  if column["tool"] == "frida" and "unsupported" not in column), None)
    metrics = []
    extent = [-1, 1]
    for function in functions:
        for metric, label in METRICS.items():
            values = [column["groups"].get(function, {}).get(metric) for column in columns]
            if all(value is None for value in values):
                continue
            base = values[frida] if frida is not None else None
            if base:
                extent.extend(log2(value / base) for value in values if value)
            metrics.append((function, metric, label, values, base))
    scale = floor(min(extent)), ceil(max(extent))
    expectations, expectation_log = program_expectations(paths)
    expected_notes = spec.get("expected_notes", {})
    checked = matched = 0
    identical = 0
    rows, differences = [], []
    for function, metric, label, values, base in metrics:
        if None not in values and len(set(values)) == 1:
            identical += 1
        expected = expectations.get(function, {}).get(metric)
        note = expected_notes.get(f"{function}.{metric}")
        if expected is not None:
            checked += 1
            matched += all(value == expected for value in values if value is not None)
        marker = (lambda value: "" if expected is None or value is None or value == expected else
                  f' <small class="off" title="The program prints {expected:,}">≠ program</small>')
        note_html = f'<sup title="{escape(note)}">note</sup>' if note else ""
        cells = (f'<td class="number expected">{"—" if expected is None else f"{expected:,}"}{note_html}</td>'
                 if expectations else "")
        cells += "".join(f'<td class="number">{value:,}{marker(value)}</td>' if value is not None else
                         f'<td class="number">{"Unsupported" if "unsupported" in column else "Unavailable"}</td>'
                         for column, value in zip(columns, values))
        name = escape(short_name(function))
        chart = spread(values, columns, base, metric, scale)
        spread_cell = f'<td class="spread">{chart}</td>' if frida is not None else ""
        rows.append(f'<tr><th scope="row" title="{escape(function)}">{name}</th>'
                    f'<td>{label}</td>{cells}{spread_cell}</tr>')
        differences.extend(difference_rows(function, label, metric, columns, values, config, output))
    total = len(metrics)
    headers = []
    for column in columns:
        label = escape(column["label"])
        if "path" in column:
            index = column["path"].resolve() / "report/index.html"
            if index.is_file():
                label = f'<a href="{relative_href(index, output)}">{label}</a>'
        source = "unsupported" if "unsupported" in column else "counted"
        headers.append(f'<th class="number" style="--tool:var(--{column["tool"]})">{label} · {source}</th>')
    if frida is not None:
        headers.append(f'<th class="spread" scope="col">Spread vs Frida {spread_axis(scale)}</th>')
    elif any(column["tool"] == "frida" for column in columns):
        scope_note_extra = " Frida has no counts for this workload, so the ratio scale is unavailable."
    else:
        scope_note_extra = " A Frida run is needed for the ratio scale."
    title = f"{escape(workload)} · cross-tool counts"
    expected_head = ('<th class="number" title="Printed by the workload itself">Program prints</th>'
                     if expectations else "")
    notes = "".join(f"<li><b>{escape(key)}</b>: {escape(text)}</li>" for key, text in expected_notes.items())
    expectation_tile = (f'<p class="tile"><strong>{matched} / {checked}</strong> counts match what the program '
                        f'prints about itself</p>' if checked else "")
    summary = (f'<p class="lead">Do the tools agree with each other, and with the program\'s own arithmetic? '
               f'{identical} of {total} counts are identical across all tools'
               + (f', and {matched} of the {checked} counts the program prints match every tool.' if checked else '.')
               + '</p>')
    scope_note = "Scope: " + ", ".join(map(escape, scope)) + "." if scope else ""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
:root{{color-scheme:light dark;--frida:#257de0;--dynamorio:#f47230;--qemu:#00b894;--line:#8888;--wash:#8881}}
@media(prefers-color-scheme:dark){{:root{{--frida:#338ced;--dynamorio:#e76624;--qemu:#00a888}}}}
body{{font:16px/1.5 system-ui;max-width:76rem;margin:2rem auto;padding:0 1rem}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--wash);padding:1rem}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:.45rem .6rem;text-align:left;border-bottom:1px solid var(--line)}}
thead th{{border-top:3px solid var(--tool,transparent)}}
.number{{text-align:right;white-space:nowrap}}
.spread{{min-width:180px}} .spread svg{{display:block;overflow:visible}}
.spread text{{font:11px system-ui;fill:currentColor}} .reference{{stroke:var(--line)}}
.delta,.spread small{{font-size:.8rem;display:block}}
 .table{{overflow-x:auto}} .tile{{display:inline-block;padding:.75rem;background:var(--wash)}}
.lead{{font-size:1.1rem;max-width:60rem}} .expected{{color:var(--ink2,#666)}} .off{{font-size:.75rem;display:block}}
.tiles{{display:flex;gap:1rem;flex-wrap:wrap}}
</style><body><h1>{title}</h1>{summary}<h2>Function counts</h2><p>{scope_note}{scope_note_extra if frida is None else ""}
{" The Program prints column is the workload's own expected count" + (f" (from {escape(expectation_log.name)})" if expectation_log else "") + "." if expectations else ""}</p>
<div class="tiles"><p class="tile"><strong>{identical} / {total}</strong> counts identical across all tools shown</p>{expectation_tile}</div>
{f"<ul class='notes'>{notes}</ul>" if notes else ""}
<div class="table"><table><thead><tr><th>Function or kernel</th><th>Counter</th>{expected_head}{"".join(headers)}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<h2>Differences</h2>
<p>Mach-O and ELF block counts are not directly comparable. Each translator can split the instruction stream at different boundaries.</p>
{"<div class='table'><table><thead><tr><th>Counter</th><th>Tools</th><th class='number'>Δ second vs first</th><th>Classification</th><th>Evidence</th></tr></thead><tbody>" + "".join(differences) + "</tbody></table></div>" if differences else "<p>All reported counts agree.</p>"}
<h2>Reproduce this by hand</h2>
<pre>{escape(command_line(["framework/bin/dbtp", "compare", *map(str, paths), "--output", str(output)]))}</pre>
{"".join(recipes)}
</body></html>""")
    print(f"{identical} / {total} counts identical · {len(differences)} difference rows")
    print(output)
