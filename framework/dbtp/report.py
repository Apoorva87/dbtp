# SPDX-License-Identifier: MIT
from collections import defaultdict
from html import escape
import json
from math import ceil, floor, log10
from os.path import relpath
from pathlib import Path
import re
import shlex
from urllib.parse import quote

from .gpu.model import load_model, short_name
from .symbols import vscode

def relative_href(target, page):
    return escape(quote(relpath(Path(target).resolve(), Path(page).resolve().parent)))

def json_text(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))

def aggregate(slices):
    groups = defaultdict(list)
    for row in slices:
        if row["kind"] in ("cpu_function", "gpu_kernel") and not (
            row["kind"] == "cpu_function" and row.get("dur_ns") == 0
            and row["time_source"] == "estimated_placement"
        ):
            groups[row["kind"], row["name"]].append(row)
    results = []
    for (kind, name), group in groups.items():
        launches = [r["counters"].get("launches", r.get("args", {}).get("launches", r.get("args", {}).get("calls", 1))) for r in group]
        total = sum(launches)
        times = [r.get("args", {}).get("replay_ns", r.get("dur_ns")) for r in group]
        origins = {(("replayed (zero data)" if r["args"].get("replay_method") == "zero data" else
                     (r["args"].get("replay_method", "") + " replayed").strip())
                    if "replay_ns" in r.get("args", {}) else r["time_source"]) for r in group}
        elapsed = sum(times) if all(times) and len(origins) == 1 else None
        available_ns = sum(t for t in times if t)
        sampled_origins = sorted({("replayed (zero data)" if r["args"].get("replay_method") == "zero data" else
                                  "replayed" if r["args"].get("replay_ns") else r["time_source"])
                                  for r, t in zip(group, times) if t})
        values, sources = {}, {}
        for key in ("flops", "bytes_read", "bytes_written", "instructions"):
            if all(r["counters"].get(key) is not None for r in group):
                sources[key] = " + ".join(sorted({r["counter_source"][key] for r in group}))
                values[key] = sum(r["counters"][key] * (n if r["counter_source"][key] == "modeled" else 1)
                                  for r, n in zip(group, launches))
        size = values.get("bytes_read", 0) + values.get("bytes_written", 0)
        size = size if {"bytes_read", "bytes_written"} <= values.keys() else None
        flop = values.get("flops")
        results.append(dict(kind=kind, name=name, label=group[0].get("short_name", name), count=total, elapsed=elapsed, values=values,
                            available_ns=available_ns, available_origins=sampled_origins,
                            sources=sources, origin=" / ".join(sorted(origins)),
                            intensity=flop / size if flop is not None and size else None,
                            rate=flop / elapsed if flop is not None and elapsed else None,
                            bandwidth=size / elapsed if size is not None and elapsed else None,
                            source=next((vscode(r.get("source") or r.get("call_site")) for r in group
                                         if r.get("source") or r.get("call_site")), "")))
    return sorted(results, key=lambda r: (r["kind"] != "gpu_kernel", -(r["elapsed"] or 0), r["name"]))

def roofline(rows, peaks, tool):
    bw, compute = peaks.get("GB/s"), peaks.get("GFLOP/s")
    points = [r for r in rows if r["kind"] == "gpu_kernel" and (r["intensity"] or 0) > 0 and (r["rate"] or 0) > 0]
    if not bw or not compute or not points:
        return "<p>Roofline unavailable for this capture.</p>"
    knee = compute / bw
    left = min(knee / 10, *(r["intensity"] for r in points))
    right = max(knee * 10, *(r["intensity"] for r in points))
    low = min(bw * left, *(r["rate"] for r in points)) / 2
    high = max(compute, *(r["rate"] for r in points)) * 2
    def x(n):
        return 56 + 750 * log10(n / left) / log10(right / left)
    def y(n):
        return 277 - 240 * log10(n / low) / log10(high / low)
    marks = []
    labels = []
    for i, r in enumerate(points):
        name = escape(r["name"])
        px, py = x(r["intensity"]), y(r["rate"])
        label = f'{name} · {r["intensity"]:.3g} FLOP/B · {r["rate"]:.3g} GFLOP/s · {r["origin"]} time'
        marks.append(f'<g tabindex="0" class="point" aria-label="{label}"><title>{label}</title>'
                     f'<circle cx="{px:.2f}" cy="{py:.2f}" r="5" fill="var(--tool-{tool},var(--d3))" stroke="Canvas" stroke-width="2"/>'
                     f'<circle cx="{px:.2f}" cy="{py:.2f}" r="12" fill="transparent"/></g>')
        if i < 3:
            labels.append((py, px, name, escape(short_name(r["name"]))))
    previous_y = 25
    for py, px, name, short in sorted(labels):
        label_x = min(620, px + 16)
        label_y = max(previous_y + 15, min(240, py - 9))
        previous_y = label_y
        marks.append(f'<path d="M{px:.2f},{py:.2f} L{label_x-3:.2f},{label_y-4:.2f}" stroke="var(--axis)"/>'
                     f'<text x="{label_x:.2f}" y="{label_y:.2f}"><title>{name}</title>{short}</text>')
    for tick in range(ceil(log10(left)), floor(log10(right))+1):
        n = 10.0 ** tick
        marks.append(f'<text x="{x(n):.2f}" y="294" text-anchor="middle">{n:g}</text>')
    for tick in range(ceil(log10(low)), floor(log10(high))+1):
        n = 10.0 ** tick
        label = f"{n/1000:g}K" if n >= 1000 else f"{n:g}"
        marks.append(f'<text x="48" y="{y(n):.2f}" text-anchor="end">{label}</text>')
    return (f'<p>Measured peaks on this Mac · {bw:g} GB/s combined copy · {compute/1000:g} TFLOP/s FP32 FMA. '
            'Kernel rates use the timing source shown in the table.</p>'
            '<svg viewBox="0 0 845 325" width="845" aria-label="Log–log roofline" class="roofline">'
            '<path d="M56 25 V277 H806" stroke="var(--axis)" fill="none"/>'
            f'<path d="M{x(left):.2f},{y(bw*left):.2f} L{x(knee):.2f},{y(compute):.2f} H806" stroke="var(--ink2)" fill="none"/>'
            f'<text x="{x(knee):.2f}" y="{y(compute)-8:.2f}">Measured FMA ceiling</text>'
            f'<text x="{x(left)+7:.2f}" y="{y(bw*left)-8:.2f}">Measured copy ceiling</text>'
            '<text x="415" y="316">FLOP/B</text><text x="56" y="17">GFLOP/s</text>'
            + "".join(marks) + '</svg><p><a href="#activity">Roofline data table</a></p>')

def number(value, fmt=",.3g", origin=""):
    return "—" if value is None else format(value, fmt) + (f" · {escape(origin)}" if origin else "")

def opportunities(rows, slices, peaks, tool):
    bw, compute = peaks.get("GB/s"), peaks.get("GFLOP/s")
    dispatches = [r for r in slices if r["kind"] == "gpu_kernel"]
    rounds = {r.get("args", {}).get("round") for r in dispatches}
    if not bw or not compute or not rounds or None in rounds:
        return ""
    ranked, tiny, above = [], [], []
    token_time = sum(r["elapsed"] or 0 for r in rows if r["kind"] == "gpu_kernel") / len(rounds)
    for r in rows:
        if r["kind"] != "gpu_kernel" or not r["elapsed"] or r["intensity"] is None:
            continue
        v = r["values"]
        compute_time = v["flops"] / compute
        memory_time = (v["bytes_read"] + v["bytes_written"]) / bw
        lower_bound = max(compute_time, memory_time)
        if lower_bound <= 0:
            continue
        elapsed = r["elapsed"]
        gap = max(0, elapsed - lower_bound) / len(rounds)
        bound = "memory-bound" if memory_time >= compute_time else "compute-bound"
        efficiency = lower_bound / elapsed
        if efficiency > 1:
            above.append(r["name"])
        else:
            ranked.append((gap, r["name"], bound, efficiency, r["origin"]))
        if lower_bound / r["count"] < 1000 and elapsed >= 10 * lower_bound:
            tiny.append((elapsed / len(rounds), r["name"]))
    if not ranked and not above:
        return ""
    high = max((gap for gap, *_ in ranked), default=0) or 1
    bars = []
    for gap, name, bound, efficiency, origin in sorted(ranked, key=lambda r: (-r[0], r[1])):
        percent = f"{efficiency:.0%}"
        if percent == "0%":
            percent = "&lt;1%"
        bars.append(f'<li><span title="{escape(name)}">{escape(short_name(name))}</span>'
                    f'<meter class="share" min="0" max="1" value="{gap/high}"></meter>'
                    f'<span>{gap/1e6:.3f} ms · {gap/token_time:.1%} of round · '
                    f'{bound} · at {percent} of roofline · {escape(origin)}</span></li>')
    suspects = "".join(f'<li title="{escape(name)}">{escape(short_name(name))} · {time/1e6:.3f} ms per round</li>'
                       for time, name in sorted(tiny, key=lambda item: (-item[0], item[1])))
    flagged = "".join(f'<li title="{escape(name)}">{escape(short_name(name))} · above measured peak: '
                      'traffic model or cache effect, check</li>' for name in sorted(above))
    return (f'<h2>Where to look first</h2><p>Estimated time above the roofline lower bound per captured round. '
            f'The bound is max(FLOPs / FMA peak, combined bytes / copy peak). These estimates use modeled work and '
            f'the kernel duration source shown on each row.</p><ol class="ranked" style="--series:var(--tool-{tool},var(--d3))">'
            + "".join(bars) + '</ol><h3>Tiny-work candidates</h3>'
            '<p>Attainable time below 1 µs per launch and observed duration at least 10× attainable.</p>'
            + (f'<ol>{suspects}</ol>' if suspects else '<p>No kernels met both thresholds.</p>')
            + (f'<h3>Above the roofline</h3><ul>{flagged}</ul>' if flagged else ''))


def activity_table(rows, peaks, tool):
    gpu_time = sum(r["elapsed"] or 0 for r in rows if r["kind"] == "gpu_kernel")
    rendered = []
    for r in rows:
        times = r["elapsed"]
        flop = r["values"].get("flops")
        sources = r["sources"]
        rate, bw = r["rate"], r["bandwidth"]
        share = times / gpu_time if gpu_time and times and r["kind"] == "gpu_kernel" else None
        meter = "" if share is None else (
            f'<meter class="share" min="0" max="1" value="{share}" aria-label="{share:.1%} of summed GPU time"></meter>')
        source = f'<a href="{escape(r["source"])}">Source ↗</a>' if r["source"] else "—"
        cells = [
            number(r["count"], ",d", "counted"),
            number(times / 1e6 if times else None, ",.3f", r["origin"]) + meter,
            number(flop / r["count"] if flop is not None and r["count"] else None, ",.0f", sources.get("flops")),
            number(flop, ",d", sources.get("flops")),
            number(r["values"].get("bytes_read"), ",d", sources.get("bytes_read")),
            number(r["values"].get("bytes_written"), ",d", sources.get("bytes_written")),
            number(r["intensity"], ".3g", "derived"),
            number(bw, ".3g", "derived"),
            number(rate, ".3g", "derived"),
            number(100*bw/peaks["GB/s"] if bw is not None and peaks.get("GB/s") else None, ".3g", "copy")
            + " / " + number(100*rate/peaks["GFLOP/s"] if rate is not None and peaks.get("GFLOP/s") else None, ".3g", "FMA"),
            source,
        ]
        name = "unresolved addresses" if r["name"] == "<unresolved>" else r["name"]
        short = short_name(r["name"])
        full = f'<small class="full-name">{escape(name)}</small>' if short != name else ""
        rendered.append(f'<tr><th scope="row" title="{escape(name)}">{escape(short)}{full}</th>'+ "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    headers = ("Name", "Launches / calls", "Total ms", "FLOPs / launch", "Total FLOPs", "Read B",
               "Written B", "FLOP/B", "GB/s", "GFLOP/s", "% measured peak", "Source")
    return (f'<div class="table-wrap" role="region" aria-label="Kernel and function activity" tabindex="0" style="--series:var(--tool-{tool},var(--d3))"><table><thead><tr>'
            + "".join(f"<th>{h}</th>" for h in headers) + "</tr></thead><tbody>"
            + "".join(rendered) + "</tbody></table></div>")

def calibrated_opportunities(rows, slices, peaks, calibration, model):
    dispatches = [row for row in slices if row["kind"] == "gpu_kernel"]
    round_count = len({row["args"]["round"] for row in dispatches})
    isolated = defaultdict(int)
    for row in dispatches:
        isolated[row["name"]] += row["args"].get("isolated_ns", 0)
    opportunities, unranked, tiny, model_checks = [], [], [], []
    coverage = 0
    for row in rows:
        name, count = row["name"], row["count"]
        per_round = count / round_count
        if row["intensity"] is None or not isolated[name] or not row["elapsed"]:
            unranked.append(f'<li>{escape(short_name(name, model))} · {per_round:g}/round, unranked (ambiguous shape)</li>')
            continue
        coverage += count
        values = row["values"]
        floor_ns = max(values["flops"] / peaks["GFLOP/s"],
                       (values["bytes_read"] + values["bytes_written"]) / peaks["GB/s"]) / round_count
        warm_cost = row["elapsed"] / round_count
        isolated_cost = isolated[name] / round_count
        ablated = next((calibration["ablations"].get(key)
                        for key, pattern in calibration.get("ablation_patterns", {}).items()
                        if re.search(pattern, name)), None)
        kernel = escape(short_name(name, model))
        if row["bandwidth"] > peaks["GB/s"] and warm_cost < floor_ns:
            flagged = sum(r["name"] == name and r["metrics"].get("GB/s", [0])[0] > peaks["GB/s"]
                          for r in dispatches)
            model_checks.append(
                f'<li>{kernel} · the modeled minimum time exceeds back-to-back replay time '
                f'(≈{row["bandwidth"]:.1f} GB/s modeled read + write over the {peaks["GB/s"]:g} GB/s copy peak). '
                f'Traffic model or cache residency. Excluded from ranking. '
                f'<a href="timeline.html?round=*#peak-flags">{flagged} flagged launches</a></li>')
            continue
        basis, cost = "replay", min(warm_cost, isolated_cost)
        if ablated and per_round == ablated["launches"]:
            basis, cost = "ablation", ablated["delta_ns"]
        gap = max(0, cost - floor_ns)
        warm_gap = max(0, warm_cost - floor_ns)
        isolated_gap = max(0, isolated_cost - floor_ns)
        endpoint = max(gap, warm_gap, isolated_gap)
        opportunities.append((gap, endpoint, name, basis, warm_gap, isolated_gap))
        if 0 < floor_ns / per_round < 1000 and warm_cost >= 10 * floor_ns:
            low, high = sorted((warm_cost / per_round / 1000, isolated_cost / per_round / 1000))
            tiny.append((per_round * high, name, per_round, low, high))
    limit = max((end for _, end, *_ in opportunities), default=1) or 1
    ordered = []
    for gap, end, name, basis, warm, isolated_gap in sorted(opportunities, key=lambda r: (-r[0], r[2])):
        reference = f"back-to-back {warm / 1e6:.3f} ms · isolated {isolated_gap / 1e6:.3f} ms"
        marker = '<sup><a href="#replay-order">†</a></sup>' if warm > isolated_gap else ""
        source = "ablation · replayed − modeled" if basis == "ablation" else "replayed − modeled"
        ordered.append(f'<li><span title="{escape(name)}">{escape(short_name(name, model))}</span>'
                       f'<span class="range-bar" title="{reference}">'
                       f'<span class="range-body" style="width:{100 * gap / limit:g}%"></span>'
                       f'<span class="whisker" style="left:{100 * gap / limit:g}%;width:{100 * (end-gap) / limit:g}%"></span>'
                       f'<span class="isolated-cap" style="left:{100 * end / limit:g}%"></span></span>'
                       f'<span>{gap / 1e6:.3f} ms · {gap / calibration["median_round_ns"]:.1%} of round · '
                       f'{source}<br><small>{reference}{marker}</small></span></li>')
    tiny_rows = "".join(f'<li>{escape(short_name(name, model))} · {count:g} launches/round × {low:.2f}–{high:.2f} µs/launch '
                        f'= {count * low:.0f}–{count * high:.0f} µs/round</li>'
                        for _, name, count, low, high in sorted(tiny, key=lambda row: (-row[0], row[1])))
    stats = (
        (f'{calibration["profiled_tps"]:.1f} tok/s with profiler',
         f'Baseline {calibration["baseline_tps"]:.1f} tok/s measured (archived native run)'),
        (f'{calibration["median_round_ns"] / 1e6:.3f} ms/round', "Measured GPU median"),
        (f'{len(dispatches)/round_count:g} launches/round', f"{round_count} sequenced rounds"),
        (f'{coverage:,} / {len(dispatches):,}', "Launches with rate estimates"),
    )
    tiles = "".join(f'<div><strong>{value}</strong><small>{label}</small></div>' for value, label in stats)
    fast, slow = (value / 1000 for value in calibration["floor_ns"])
    fraction = calibration["batched_sum_ns"] / calibration["sequence_ns"]
    return (f'<section id="where-to-look"><div class="calibration-tiles">{tiles}</div><h2>Where to look first</h2>'
            '<p>Estimated time above the modeled roofline bound per round. Bars use the smaller replay estimate or the '
            'tagged sequence ablation delta. Whiskers extend to the largest displayed estimate. '
            'Ablation measures marginal cost in the synthetic sequence.</p>'
            f'<p>Percent of round uses the {calibration["median_round_ns"] / 1e6:.3f} ms regular-capture GPU median. '
            f'Σ per-launch back-to-back = {calibration["batched_sum_ns"] / 1e6:.3f} ms vs sequence replay '
            f'{calibration["sequence_ns"] / 1e6:.3f} ms (shape-matched replay sequence).</p>'
            f'<p>Back-to-back sums to {fraction:.1%} of sequence replay. Per-kernel estimates are low on average.</p>'
            '<ol class="ranked calibrated">' + "".join(ordered) + '</ol>'
            + '<p id="replay-order">† Isolated replay was faster for this kernel.</p>'
            + ('<h3>Model check</h3><ul>' + "".join(model_checks) + '</ul>' if model_checks else '')
            + ('<ul class="unranked">' + "".join(unranked) + '</ul>' if unranked else '')
            + f'<h3>Tiny-work candidates</h3><p>Fast-kernel reference floor · {fast:.2f}–{slow:.2f} µs/launch '
            f'back-to-back for the model pack’s reference launches. Sorted by the upper end of the total time per round.</p><ul>{tiny_rows}</ul></section>')


def timeline_payload(trace, display_name, stamp, coverage_note="", dependency_report="", rate_mode="",
                     median_round_ns=None):
    variants, variant_ids, rows = [], {}, []
    for s in trace["slices"]:
        variant = {k: v for k, v in s.items() if k not in {"id", "start_ns", "args"}}
        variant["args"] = {k: v for k, v in s.get("args", {}).items() if k != "round"}
        variant["short_name"] = s.get("short_name", short_name(s["name"]))
        variant["source_url"] = vscode(s.get("source") or s.get("call_site"))
        variant["call_url"] = vscode(s.get("call_site"))
        key = json_text(variant)
        if key not in variant_ids:
            variant_ids[key] = len(variants)
            variants.append(variant)
        rows.append([variant_ids[key], s["id"], s.get("start_ns"), s.get("args", {}).get("round")])
    return json_text({"variants": variants, "rows": rows, "tracks": trace["tracks"], "flows": trace["flows"],
                      "tool": trace["run"]["tool"], "peaks": trace["peaks"],
                      "displayName": display_name, "stamp": stamp,
                      "coverageNote": coverage_note, "dependencyReport": dependency_report, "rateMode": rate_mode,
                      "medianRoundNs": median_round_ns})

def command_line(command):
    if isinstance(command, dict):
        return "cd " + shlex.quote(command["cwd"]) + " && " + shlex.join(command["argv"])
    return shlex.join(command) if isinstance(command, list) else str(command)

def run_guide():
    root = Path(__file__).resolve().parents[2]
    public_guide = root / "docs/run-guide.html"
    return public_guide if public_guide.is_file() else root / "explainer/framework/run-guide.html"


def metal_reproduction(page, command="report"):
    guide = run_guide()
    description = ("The run stores captured launches, measured command-buffer intervals and replay results. "
                   "The report command regenerates the views from these artifacts."
                   if command == "report" else
                   "The capture supplies ordered launches and bindings. The optional replay supplies timing.")
    return f'<p>{description} <a href="{relative_href(guide, page)}#{command}">Technical run guide ↗</a></p>'


def time_ranking(rows):
    kernels = [row for row in rows if row["kind"] == "gpu_kernel"]
    if not kernels:
        return ""
    timed = sorted((row for row in kernels if row["available_ns"]),
                   key=lambda row: (-row["available_ns"], row["name"]))
    total = sum(row["available_ns"] for row in timed)
    heading = '<h2 id="where-to-look">Where to look first</h2><p>FLOPs or a roofline reference are unavailable. Ranking uses available kernel time.</p>'
    if not timed:
        return heading + "<p>Per-kernel timing is unavailable. The activity table gives launch counts.</p>"
    items = "".join(f'<li>{escape(row["label"])} · {row["available_ns"]/1e6:.3f} ms · '
                    f'{row["available_ns"]/total:.1%} · {escape(" / ".join(row["available_origins"]))}</li>' for row in timed)
    return heading + f"<p>{len(timed)} of {len(kernels)} kernel types timed.</p><ol>{items}</ol>"


_HOME_PATH = re.compile(r"""(?:(?:/Users|/home)/|/root(?:/|\b)|~/)[^\s"'<>]*""")


def public_trace_text(value):
    return _HOME_PATH.sub("[local path]", value)


def public_trace(value):
    if isinstance(value, str):
        return public_trace_text(value)
    if isinstance(value, dict):
        return {public_trace_text(key): public_trace(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [public_trace(child) for child in value]
    return value


def report(path, trace, manifest):
    directory = path / "report"
    directory.mkdir(exist_ok=True)
    slices = trace["slices"]
    model = load_model(manifest.get("spec", {}).get("model"))
    config = model.data
    metal = any(row["kind"] == "gpu_kernel" for row in slices)
    title = escape(config.get("title", manifest.get("spec", {}).get("description", trace["run"]["workload"]))
                   if metal else trace["run"]["workload"])
    intro = f'<p>{escape(config["intro"])}</p>' if "intro" in config else ""
    commands = manifest.get("commands", [])
    if metal and not commands:
        commands = [["framework/bin/dbtp", "run", trace["run"]["workload"], "--tool",
                     trace["run"]["tool"], "--mode", "metal"]]
    recipe = json.dumps(commands, indent=2, sort_keys=True) if isinstance(commands, dict) else "\n".join(command_line(cmd) for cmd in commands)
    tool = trace["run"]["tool"]
    display_name = manifest.get("display_name") or {"frida": "Frida", "dynamorio": "DynamoRIO", "qemu": "QEMU"}.get(tool, tool)
    aggregates = aggregate(slices)
    table = activity_table(aggregates, trace["peaks"], tool)
    dependency_report = manifest.get("dependency_report", "")
    dependency_link = (f' · <a href="{escape(dependency_report)}">Compute graph</a>' if dependency_report else "")
    calibration = manifest.get("calibration")
    ranking = (calibrated_opportunities(aggregates, slices, trace["peaks"], calibration, model) if calibration and model.cost
               else opportunities(aggregates, slices, trace["peaks"], tool))
    if not ranking and metal:
        ranking = time_ranking(aggregates)
    reproduction_detail = metal_reproduction(directory / "index.html") if metal else ""
    findings = ""
    if "qemu" in manifest:
        from .backends.qemu_support import report as qemu_report
        reproduction_detail = qemu_report.reproduction(manifest, directory / "index.html")
        findings = qemu_report.findings(trace, manifest, directory / "index.html")
    perfetto = (Path(__file__).parent / "viewer" / "perfetto.html").read_text()
    index = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title} report</title><style>body{{max-width:{'1100px' if metal else '89rem'};margin:2rem auto;padding:0 1rem;font:16px/1.5 system-ui;color-scheme:light dark}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#8882;padding:1rem}}td,th{{text-align:left;padding:.4rem;border-bottom:1px solid #8885}}svg{{max-width:100%;font:12px system-ui;fill:currentColor}}
:root{{color-scheme:light dark;background:Canvas;color:CanvasText;--ink2:#555;--axis:#c2c2c2;--d3:#257de0;--tool-frida:#257de0;--tool-dynamorio:#f47230;--tool-qemu:#00b894}}
@media(prefers-color-scheme:dark){{:root{{--ink2:#bbb;--axis:#474747;--d3:#338ced;--tool-frida:#338ced;--tool-dynamorio:#e76624;--tool-qemu:#00a888}}}}
.table-wrap{{max-width:100%;overflow-x:auto}}.table-wrap:focus-visible{{outline:2px solid currentColor}}td{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}th[scope=row]{{min-width:15rem}}.full-name{{display:block;font: .75rem ui-monospace, monospace;color:var(--ink2);overflow-wrap:anywhere}}
.share{{display:block;width:100%;height:8px;accent-color:var(--series)}} .share::-webkit-meter-optimum-value{{background:var(--series)}}
.ranked{{padding:0;list-style:none}}.ranked li{{display:grid;grid-template-columns:minmax(8rem,1fr) minmax(3rem,1fr) minmax(12rem,2fr);gap:.6rem;align-items:center;margin:.4rem 0;overflow-wrap:anywhere}}
.calibration-tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(10rem,1fr));gap:1rem;margin:1rem 0}}
.calibration-tiles div{{background:#8881;padding:.75rem 1rem}}.calibration-tiles small{{display:block;color:var(--ink2)}}
.range-bar{{display:block;position:relative;height:14px;margin-right:.5rem}}
.range-body,.whisker,.isolated-cap{{position:absolute;top:50%;transform:translateY(-50%)}}
.range-body{{height:6px;background:var(--tool-frida)}}.whisker{{height:1px;background:var(--ink2)}}
.isolated-cap{{height:10px;border-left:1px solid var(--ink2)}}
@media(max-width:680px){{.ranked.calibrated li{{grid-template-columns:minmax(7rem,1fr) 1fr}}.calibrated li>span:last-child{{grid-column:1 / -1}}}}
#report-tabs{{display:flex;gap:.45rem;margin:.5rem 0;border-bottom:1px solid var(--axis)}}
#report-tabs button{{background:transparent;color:inherit;border:0;padding:.45rem .75rem;cursor:pointer;font:inherit;border-bottom:2px solid transparent}}
#report-tabs [aria-selected=true]{{border-bottom-color:currentColor;font-weight:bold}}
.point:focus-visible{{outline:2px solid currentColor}}</style>
<h1>{title}</h1><p>{escape(trace["run"]["workload"])} · {escape(display_name)} · {escape(path.name)}</p>{intro}<h2>Reproduce this by hand</h2><pre>{escape(recipe or "The manifest has no recorded command.")}</pre>{reproduction_detail}
<p>{escape(manifest.get("note", ""))}</p><details><summary>Manifest, versions and hashes</summary><pre>{escape(json.dumps({k:v for k,v in manifest.items() if k != "identity"}, indent=2, sort_keys=True))}</pre></details>
<p><a href="timeline.html">Open timeline</a>{dependency_link}</p>{perfetto}
<div id="report-body" role="tabpanel" aria-labelledby="report-tab">{findings}{ranking}
<h2>Roofline</h2>{roofline(aggregates, trace["peaks"], tool)}
<h2 id="activity">Kernel and function activity</h2>
<p>GPU kernel times are summed over the available captures. Replay durations estimate kernel cost. Byte counts carry their source in the table.</p>{table}</div>
'''
    (directory / "index.html").write_text(index)
    payload = timeline_payload(trace, display_name, path.name, manifest.get("coverage_note", ""),
                               dependency_report, manifest.get("rate_mode", ""),
                               median_round_ns=(calibration or {}).get("median_round_ns"))
    template = (Path(__file__).parent / "viewer" / "timeline.html").read_text()
    timeline = template.replace("@TITLE@", title).replace("@PAYLOAD@", payload.replace("<", "\\u003c"))
    (directory / "timeline.html").write_text(timeline)

    tracks = {t["id"]: i + 1 for i, t in enumerate(trace["tracks"])}
    events = [dict(ph="M", name="thread_name", pid=1, tid=i, args={"name": public_trace_text(name)}) for name, i in tracks.items()]
    timed = {}
    public_args = {"round", "command_buffer", "launch_index", "layer", "role", "grid", "group",
                   "phase", "launches", "replay_ns", "replay_bounds_ns", "isolated_ns", "replay_method", "dispatch_kind"}
    for row in slices:
        if row.get("start_ns") is None or row.get("dur_ns") is None or row["time_source"] == "none":
            continue
        event = dict(ph="X", name=public_trace_text(row["name"]), cat=row["kind"], pid=1, tid=tracks[row["track"]],
                     ts=row["start_ns"] / 1000, dur=row["dur_ns"] / 1000,
                     args={**{key: value for key, value in row.get("args", {}).items() if key in public_args},
                           "time_source": row["time_source"], **row["counters"]})
        timed[row["id"]] = event
        events.append(event)
    for i, flow in enumerate(trace["flows"]):
        if flow["from"] not in timed or flow["to"] not in timed:
            continue
        for phase, endpoint in (("s", "from"), ("f", "to")):
            row = timed[flow[endpoint]]
            events.append(dict(ph=phase, id=i, name=public_trace_text(flow["kind"]), cat="flow", pid=1, tid=row["tid"], ts=row["ts"], bp="e"))
    (path / "perfetto.json").write_text(json_text(public_trace({"traceEvents": events})) + "\n")
