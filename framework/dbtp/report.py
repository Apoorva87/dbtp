# SPDX-License-Identifier: MIT
from collections import Counter, defaultdict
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
    key = []
    excluded = 0
    for i, r in enumerate(points):
        name = escape(r["name"])
        px, py = x(r["intensity"]), y(r["rate"])
        above = r["bandwidth"] is not None and r["bandwidth"] > bw
        excluded += above
        label = (f'{name} · {r["intensity"]:.3g} FLOP/B · {r["rate"]:.3g} GFLOP/s · {r["origin"]} time'
                 + (" · above the measured copy peak" if above else ""))
        fill = "none" if above else f"var(--tool-{tool},var(--d3))"
        marks.append(f'<g tabindex="0" class="point" aria-label="{label}"><title>{label}</title>'
                     f'<circle cx="{px:.2f}" cy="{py:.2f}" r="5" fill="{fill}" stroke="{"var(--tool-" + tool + ",var(--d3))" if above else "Canvas"}" stroke-width="2"/>'
                     f'<circle cx="{px:.2f}" cy="{py:.2f}" r="12" fill="transparent"/></g>')
        if i < 3:
            # Numbered markers never collide; the key below names them.
            marks.append(f'<text x="{px + 8:.2f}" y="{py - 7:.2f}" class="rank">{i + 1}</text>')
            key.append(f'<li><strong>{i + 1}</strong> <span title="{name}">{escape(short_name(r["name"]))}</span> · '
                       f'{r["intensity"]:.3g} FLOP/B · {r["rate"]:.3g} GFLOP/s</li>')
    for tick in range(ceil(log10(left)), floor(log10(right))+1):
        n = 10.0 ** tick
        marks.append(f'<text x="{x(n):.2f}" y="294" text-anchor="middle">{n:g}</text>')
    for tick in range(ceil(log10(low)), floor(log10(high))+1):
        n = 10.0 ** tick
        label = f"{n/1000:g}K" if n >= 1000 else f"{n:g}"
        marks.append(f'<text x="48" y="{y(n):.2f}" text-anchor="end">{label}</text>')
    hollow = (f' Hollow dots ({excluded}) sit above the measured copy peak: the modeled traffic is too high '
              'or the data stayed in cache. They are left out of the ranking above.' if excluded else "")
    return (f'<p>Measured peaks on this Mac · {bw:g} GB/s combined copy · {compute/1000:g} TFLOP/s FP32 FMA. '
            f'The ridge, where the two ceilings meet, is at {knee:.3g} FLOP/B: kernels left of it are limited by '
            f'memory, right of it by arithmetic. Kernel rates use the timing source shown in the table.{hollow}</p>'
            '<svg viewBox="0 0 845 325" width="845" aria-label="Log–log roofline" class="roofline">'
            '<path d="M56 25 V277 H806" stroke="var(--axis)" fill="none"/>'
            f'<path d="M{x(left):.2f},{y(bw*left):.2f} L{x(knee):.2f},{y(compute):.2f} H806" stroke="var(--ink2)" fill="none"/>'
            f'<text x="{x(knee):.2f}" y="{y(compute)-8:.2f}">Measured FMA ceiling</text>'
            f'<text x="{x(left)+7:.2f}" y="{y(bw*left)-8:.2f}">Measured copy ceiling</text>'
            '<text x="415" y="316">FLOP/B</text><text x="56" y="17">GFLOP/s</text>'
            + "".join(marks) + '</svg>'
            + (f'<ol class="roofline-key">{"".join(key)}</ol>' if key else "")
            + '<p><a href="#activity">Roofline data table</a></p>')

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


def compact(value, unit=""):
    """A short SI rendering for reading; callers put the exact value in a title."""
    if value is None:
        return "—"
    for scale, prefix in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= scale:
            return f"{value / scale:.3g} {prefix}{unit}"
    text = f"{value:,.0f}" if float(value).is_integer() else f"{value:.3g}"
    return f"{text} {unit}".rstrip()


def activity_table(rows, peaks, tool):
    """One row per kernel or function. A column with a single source carries its tag in the header."""
    gpu_time = sum(r["elapsed"] or 0 for r in rows if r["kind"] == "gpu_kernel")
    headers = ("Launches / calls", "Time, ms", "GB/s", "% of measured peak", "FLOP/B", "GFLOP/s",
               "FLOPs / launch", "Total FLOPs", "Read", "Written")
    table = []
    for r in rows:
        times, flop, sources = r["elapsed"], r["values"].get("flops"), r["sources"]
        rate, bw = r["rate"], r["bandwidth"]
        read, written = r["values"].get("bytes_read"), r["values"].get("bytes_written")
        copy = 100 * bw / peaks["GB/s"] if bw is not None and peaks.get("GB/s") else None
        fma = 100 * rate / peaks["GFLOP/s"] if rate is not None and peaks.get("GFLOP/s") else None
        peak = None if copy is None and fma is None else (
            f'{number(copy, ".3g")}% copy · {number(fma, ".3g")}% FMA')
        per_launch = flop / r["count"] if flop is not None and r["count"] else None
        # (text, source, exact title) per column; None text means unavailable.
        table.append((r, [
            (f'{r["count"]:,}', "counted", None),
            (None if not times else f"{times / 1e6:,.3f}", r["origin"], None),
            (None if bw is None else f"{bw:.3g}", "derived", None),
            (peak, "derived", None),
            (None if r["intensity"] is None else f'{r["intensity"]:.3g}', "derived", None),
            (None if rate is None else f"{rate:.3g}", "derived", None),
            (None if per_launch is None else compact(per_launch), sources.get("flops"), per_launch),
            (None if flop is None else compact(flop), sources.get("flops"), flop),
            (None if read is None else compact(read, "B"), sources.get("bytes_read"), read),
            (None if written is None else compact(written, "B"), sources.get("bytes_written"), written),
        ]))
    shared = []
    for column in range(len(headers)):
        origins = {cells[column][1] for _, cells in table if cells[column][0] is not None}
        shared.append(next(iter(origins)) if len(origins) == 1 else None)
    rendered = []
    for r, cells in table:
        times = r["elapsed"]
        share = times / gpu_time if gpu_time and times and r["kind"] == "gpu_kernel" else None
        tds = []
        for column, (text, origin, exact) in enumerate(cells):
            title = f' title="{exact:,.0f}"' if isinstance(exact, (int, float)) else ""
            body = "—" if text is None else escape(text) + (
                f' <small class="tag">· {escape(origin)}</small>' if origin and not shared[column] else "")
            if column == 1 and share is not None:
                body += (f'<meter class="share" min="0" max="1" value="{share}" '
                         f'aria-label="{share:.1%} of summed GPU time"></meter>')
            tds.append(f"<td{title}>{body}</td>")
        source = f'<a href="{escape(r["source"])}">Source ↗</a>' if r["source"] else "—"
        name = "unresolved addresses" if r["name"] == "<unresolved>" else r["name"]
        short = short_name(r["name"])
        full = f'<small class="full-name">{escape(name)}</small>' if short != name else ""
        rendered.append(f'<tr><th scope="row" title="{escape(name)}">{escape(short)}{full}</th>'
                        + "".join(tds) + f"<td>{source}</td></tr>")
    head = "".join(f'<th>{h}{f"<small class=tag>{escape(origin)}</small>" if origin else ""}</th>'
                   for h, origin in zip(headers, shared))
    return ('<p class="note">A column whose numbers all come from one source shows its tag under the heading; '
            'mixed columns tag each cell. Hover a compact number for its exact value.</p>'
            f'<div class="table-wrap" role="region" aria-label="Kernel and function activity" tabindex="0" '
            f'style="--series:var(--tool-{tool},var(--d3))"><table><thead><tr><th>Name</th>{head}<th>Source</th>'
            '</tr></thead><tbody>' + "".join(rendered) + "</tbody></table></div>")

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
        (f'{len(dispatches)/round_count:g} launches/round', f"{round_count:,} fully timed steps"),
        (f'{coverage:,} / {len(dispatches):,}', "Launches with rate estimates"),
    )
    tiles = "".join(f'<div><strong>{value}</strong><small>{label}</small></div>' for value, label in stats)
    fast, slow = (value / 1000 for value in calibration["floor_ns"])
    fraction = calibration["batched_sum_ns"] / calibration["sequence_ns"]
    return f'<div class="calibration-tiles">{tiles}</div>', (f'<section id="where-to-look"><h2>Where to look first</h2>'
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


# Fields that differ for every launch travel in the row, so launches that are otherwise identical
# (the same kernel at the same position in another step) share one variant.
ROW_ARGS = ("launch_index", "command_buffer")


def timeline_payload(trace, display_name, stamp, coverage_note="", dependency_report="", rate_mode="",
                     median_round_ns=None, flame_report=""):
    variants, variant_ids, rows, step_labels = [], {}, [], {}
    for s in trace["slices"]:
        args = s.get("args", {})
        variant = {k: v for k, v in s.items() if k not in {"id", "start_ns", "dur_ns", "args"}}
        variant["args"] = {k: v for k, v in args.items() if k not in {"round", "step_label", *ROW_ARGS}}
        variant["short_name"] = s.get("short_name", short_name(s["name"]))
        variant["source_url"] = vscode(s.get("source") or s.get("call_site"))
        variant["call_url"] = vscode(s.get("call_site"))
        key = json_text(variant)
        if key not in variant_ids:
            variant_ids[key] = len(variants)
            variants.append(variant)
        if args.get("round") is not None and "step_label" in args:
            step_labels.setdefault(str(args["round"]), args["step_label"])
        row = [variant_ids[key], s["id"], s.get("start_ns"), args.get("round"), s.get("dur_ns"),
               *(args.get(k) for k in ROW_ARGS)]
        while len(row) > 5 and row[-1] is None:
            row.pop()
        rows.append(row)
    return json_text({"format": 2, "variants": variants, "rows": rows, "stepLabels": step_labels,
                      "tracks": trace["tracks"], "flows": trace["flows"],
                      "tool": trace["run"]["tool"], "peaks": trace["peaks"],
                      "displayName": display_name, "stamp": stamp,
                      "coverageNote": coverage_note, "dependencyReport": dependency_report, "rateMode": rate_mode,
                      "medianRoundNs": median_round_ns, "flameReport": flame_report})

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


def launch_time(row):
    """(ns, source tag) for one launch: replay time when present, else its own duration."""
    args = row.get("args", {})
    if args.get("replay_ns"):
        method = args.get("replay_method", "")
        return args["replay_ns"], "replayed (zero data)" if method == "zero data" else f"{method} replayed".strip()
    if row.get("dur_ns") and row.get("time_source") not in (None, "none"):
        return row["dur_ns"], row["time_source"]
    return None, None


def step_kinds(slices):
    """Group ordered steps whose launch sequences match; return [(label, steps, launches)], largest work first."""
    steps = defaultdict(list)
    for row in slices:
        args = row.get("args", {})
        if row["kind"] == "gpu_kernel" and "launch_index" in args and "layer" in args:
            steps[args.get("round"), args.get("step_label")].append(row)
    kinds = {}
    for (step, label), rows in steps.items():
        rows.sort(key=lambda r: r["args"]["launch_index"])
        signature = tuple((r["name"], tuple(r["args"].get("grid", ())), r["args"].get("phase", "unknown"))
                          for r in rows)
        kinds.setdefault(signature, []).append((label or f"step {step}", rows))
    def flops(rows):
        return sum(r["counters"].get("flops") or 0 for r in rows)
    def named(rows):
        return any(re.match(r"L\d+ ", r["args"]["layer"]) for r in rows)
    # Steps the model pack can name stage by stage come first, then by work.
    ordered = sorted(kinds.values(), key=lambda group: (not named(group[0][1]), -flops(group[0][1])))
    return [(group[0][0], [label for label, _ in group], group[0][1]) for group in ordered]


def stage_view(slices, model, tool):
    """Stage-by-stage costs of one step of each kind, in forward order, expandable to roles and kernels."""
    kinds = step_kinds(slices)
    if not kinds:
        return ""
    phases = [Counter(r["args"].get("phase", "unknown") for r in rows).most_common(1)[0][0] for _, _, rows in kinds]
    default = phases.index("prefill") if "prefill" in phases else 0
    options, panels = [], []
    for index, ((first, labels, rows), phase) in enumerate(zip(kinds, phases)):
        stages = {}
        for row in rows:
            args = row["args"]
            stage = stages.setdefault(args["layer"], dict(launches=0, ns=0, untimed=0, flops=0, unflopped=0,
                                                          read=0, written=0, time_tags=set(), work_tags=set(),
                                                          roles=[]))
            ns, tag = launch_time(row)
            stage["launches"] += 1
            stage["ns"] += ns or 0
            stage["untimed"] += ns is None
            if tag:
                stage["time_tags"].add(tag)
            counters, sources = row["counters"], row.get("counter_source", {})
            stage["flops"] += counters.get("flops") or 0
            stage["unflopped"] += counters.get("flops") is None
            stage["read"] += counters.get("bytes_read") or 0
            stage["written"] += counters.get("bytes_written") or 0
            stage["work_tags"].update(sources[k] for k in ("flops", "bytes_read") if k in sources)
            stage["roles"].append((args.get("role", ""), row.get("short_name") or short_name(row["name"], model),
                                   args.get("grid"), ns, counters.get("flops"), counters.get("bytes_read"),
                                   counters.get("bytes_written")))
        total_ns = sum(s["ns"] for s in stages.values()) or 1
        untimed = sum(s["untimed"] for s in stages.values())
        # Shares of a partly timed step would credit only the timed launches, so they are not drawn.
        complete_time = untimed == 0
        total_flops = sum(s["flops"] for s in stages.values()) or 1
        kinds_of_stage = defaultdict(lambda: [0, 0, 0])
        for name, stage in stages.items():
            family = ("Prologue" if name == "Prologue" else "Epilogue" if name == "Epilogue"
                      else name.split(" ", 1)[1] + " layers" if re.match(r"L\d+ ", name)
                      else re.sub(r"^Block \d+ \(\d+ launches\)(?: · )?", "", name) or "Blocks")
            kinds_of_stage[family][0] += stage["ns"]
            kinds_of_stage[family][1] += stage["flops"]
            kinds_of_stage[family][2] += 1
        def segmented(index_, what, total):
            parts = sorted(kinds_of_stage.items(), key=lambda item: -item[1][index_])
            if len(parts) > 6:
                rest = [sum(v[i] for _, v in parts[5:]) for i in range(3)]
                parts = parts[:5] + [("Other", rest)]
            spans = "".join(
                f'<span style="flex:{max(value[index_], 0)};--shade:{n}" title="{escape(family)}: '
                f'{value[index_] / total:.1%}">{escape(family)}{" ×" + str(value[2]) if value[2] > 1 else ""} '
                f'{value[index_] / total:.0%}</span>'
                for n, (family, value) in enumerate(parts) if value[index_] > 0)
            return f'<div class="segmented" aria-label="{what} by stage type"><b>{what}</b><div>{spans}</div></div>'
        items = []
        for name, stage in stages.items():
            time_tag = " / ".join(sorted(stage["time_tags"])) or "untimed"
            work_tag = " / ".join(sorted(stage["work_tags"])) or "unavailable"
            missing = []
            if stage["untimed"]:
                missing.append(f'{stage["untimed"]} untimed')
            if stage["unflopped"]:
                missing.append(f'{stage["unflopped"]} without FLOPs')
            roles = "".join(
                f'<li><span>{escape(role)}</span><span>{escape(kernel)}{" · " + "×".join(map(str, grid)) if grid else ""}</span>'
                f'<span>{"—" if ns is None else f"{ns / 1000:,.1f} µs"}</span>'
                f'<span>{"—" if flop is None else compact(flop) + "FLOP"}</span>'
                f'<span>{"—" if rb is None else compact((rb or 0) + (wb or 0), "B")}</span></li>'
                for role, kernel, grid, ns, flop, rb, wb in stage["roles"])
            stage_time = "—" if stage["untimed"] == stage["launches"] else f'{stage["ns"] / 1e6:,.3f} ms'
            items.append(
                f'<li><details><summary><span class="stage-name">{escape(name)}</span>'
                f'<span class="bar time" style="--w:{100 * stage["ns"] / total_ns if complete_time else 0:.2f}%"></span>'
                f'<span class="bar work" style="--w:{100 * stage["flops"] / total_flops:.2f}%"></span>'
                f'<span class="stage-values">{stage_time} <small>· {escape(time_tag)}</small> · '
                f'{compact(stage["flops"])}FLOP · {compact(stage["read"] + stage["written"], "B")} '
                f'<small>· {escape(work_tag)}</small> · {stage["launches"]} launches'
                f'{" · " + ", ".join(missing) if missing else ""}</span></summary>'
                f'<ol class="roles"><li class="head"><span>Role</span><span>Kernel · grid</span><span>Time</span>'
                f'<span>FLOPs</span><span>Bytes</span></li>{roles}</ol></details></li>')
        phase_text = "phase unknown" if phase == "unknown" else phase
        option = (f"{phase_text} · {compact(sum(s['flops'] for s in stages.values()))}FLOP/step · "
                  f"{len(rows)} launches · {len(labels)} step{'s' if len(labels) > 1 else ''} like {first}")
        options.append(f'<option value="{index}"{" selected" if index == default else ""}>{escape(option)}</option>')
        panels.append(
            f'<div class="stage-kind" data-kind="{index}"{"" if index == default else " hidden"}>'
            f'<p class="note">Showing {escape(first)}. {len(labels)} step{"s" if len(labels) > 1 else ""} ran this '
            f'exact launch sequence{": " + escape(", ".join(labels[:8])) + ("…" if len(labels) > 8 else "") if len(labels) > 1 else ""}.</p>'
            + (segmented(0, "Time", total_ns) if complete_time else
               f'<p class="note"><b>Time:</b> {untimed:,} of {len(rows):,} launches in this step have no replay '
               'timing (the replay measured other shapes), so time shares are not drawn. Per-stage times below '
               'cover only the timed launches.</p>')
            + segmented(1, "FLOPs", total_flops)
            + f'<ol class="stages" style="--series:var(--tool-{tool},var(--d3))">'
              '<li class="head"><span>Stage, in launch order</span><span>Share of time</span>'
              '<span>Share of FLOPs</span><span>Totals</span></li>' + "".join(items) + '</ol></div>')
    unknown = ("<p class=\"note\">This capture has no per-launch call site, so a step's phase (prefill, decode, "
               "startup) is unknown. Kinds are told apart by their launch sequence and FLOPs.</p>"
               if "unknown" in phases else "")
    return (f'<section id="stages"><h2>Stage by stage</h2><p>One step of the chosen kind, from the first launch to '
            f'the last: how much time and arithmetic each stage of the model takes. Open a stage to see its roles '
            f'and kernels. Steps that ran the same launch sequence are grouped.</p>{unknown}'
            f'<label>Step kind <select id="stage-kind">{"".join(options)}</select></label>'
            + "".join(panels) +
            '<script>document.getElementById("stage-kind").addEventListener("change",e=>{'
            'for(const p of document.querySelectorAll(".stage-kind"))p.hidden=p.dataset.kind!==e.target.value})'
            '</script></section>')


GLOSSARY = (
    ("Step", "One unit of repeated GPU work. In TensorFold each command buffer is a step: one prompt pass "
             "(prefill), one generated token (decode) or a startup warm-up."),
    ("Launch", "One GPU kernel dispatch issued by the CPU, with its grid (how many threads) and threadgroup size."),
    ("counted · measured · modeled · bound · replayed",
     "Where a number came from. Counted: the instrumentation saw every event. Measured: a hardware clock. "
     "Modeled: the model pack's formula for this exact launch. Bound: an upper limit from the bound buffer sizes. "
     "Replayed: the launch was re-run on the GPU on its own and timed."),
    ("Isolated vs back-to-back replay", "Isolated replay times one launch at a time, so it includes start-up "
     "cost and cold caches. Back-to-back replay repeats the launch in a batch and divides, which is closer to "
     "steady state."),
    ("Placement estimated", "Metal reports one start and end time per command buffer. Kernel positions inside it "
     "split that measured interval in proportion to the replay times, so they are estimates."),
    ("FLOP/B", "Arithmetic intensity: floating-point operations per byte read or written."),
    ("Roofline and ridge", "The fastest a kernel can run is limited either by memory (bytes ÷ peak GB/s) or by "
     "arithmetic (FLOPs ÷ peak FLOP/s). The ridge is the FLOP/B where the two limits meet; kernels below it are "
     "memory-bound."),
    ("Ablation", "Remove one kernel from a replayed sequence and measure how much faster the sequence gets: "
     "that kernel's marginal cost."),
    ("Density D1–D5", "Five FLOP/B bins relative to the ridge (below 1/64, 1/64–1/8, 1/8–1/2, 1/2–2, above 2× the "
     "ridge), light to dark."),
    ("Clocks", "Measured command-buffer times come from the GPU clock during the profiled run (graph-mode times "
     "include the recording overhead). The regular-capture median is the same measurement without the profiler. "
     "Replay times come from re-running launches on their own."),
)


def glossary(model):
    entries = [*GLOSSARY, *model.data.get("glossary", {}).items()]
    terms = "".join(f'<dt id="g-{re.sub(r"[^a-z0-9]+", "-", term.lower()).strip("-")}">{escape(term)}</dt>'
                    f'<dd>{escape(text)}</dd>' for term, text in entries)
    return f'<details class="glossary"><summary>How to read this page</summary><dl>{terms}</dl></details>'


def lead(aggregates, slices, metal):
    """Two or three sentences that answer the page's question before any detail."""
    if metal:
        kernels = [r for r in aggregates if r["kind"] == "gpu_kernel"]
        launches = sum(r["count"] for r in kernels)
        steps = len({r.get("args", {}).get("round") for r in slices if r["kind"] == "gpu_kernel"} - {None})
        timed = sorted((r for r in kernels if r["available_ns"]), key=lambda r: -r["available_ns"])
        text = f"{launches:,} GPU launches of {len(kernels)} kernel types were captured"
        text += f" in {steps:,} steps." if steps else "."
        if timed:
            total = sum(r["available_ns"] for r in timed)
            top = timed[0]
            text += (f" The largest share of kernel time goes to {escape(top['label'])}: "
                     f"{top['available_ns'] / total:.0%} of summed kernel time "
                     f"({escape(' / '.join(top['available_origins']))}).")
        return f'<p class="lead">{text}</p>'
    functions = [r for r in aggregates if r["kind"] == "cpu_function"]
    if not functions:
        return ""
    flops = sorted((r for r in functions if r["values"].get("flops")), key=lambda r: -r["values"]["flops"])
    text = f"{len(functions)} functions were profiled."
    if flops:
        total = sum(r["values"]["flops"] for r in flops)
        text += (f" {escape(flops[0]['label'])} does the most floating-point work: "
                 f"{flops[0]['values']['flops']:,} FLOPs ({flops[0]['values']['flops'] / total:.0%} of the total, "
                 f"{escape(flops[0]['sources'].get('flops', ''))}).")
    return f'<p class="lead">{text}</p>'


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


def fully_timed(slices):
    """Kernel launches of the steps whose every launch has replay timing."""
    steps = defaultdict(list)
    for row in slices:
        if row["kind"] == "gpu_kernel" and "launch_index" in row.get("args", {}):
            steps[row["args"].get("round")].append(row)
    return [row for rows in steps.values() if all(r["args"].get("replay_ns") for r in rows) for row in rows]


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
    tiles = ""
    ranked_rows, ranked_slices = aggregates, slices
    if calibration and model.cost:
        timed = fully_timed(slices)
        steps = {row["args"].get("round") for row in slices if row["kind"] == "gpu_kernel"}
        if timed and len({row["args"].get("round") for row in timed}) < len(steps):
            ranked_slices, ranked_rows = timed, aggregate(timed)
        tiles, ranking = calibrated_opportunities(ranked_rows, ranked_slices, trace["peaks"], calibration, model)
        if ranked_slices is not slices:
            count = len({row["args"].get("round") for row in timed})
            ranking = ranking.replace("<h2>Where to look first</h2>", "<h2>Where to look first</h2><p class=\"note\">"
                                      f"Ranked over the {count:,} of {len(steps):,} steps whose every launch has "
                                      "replay timing (the replay measured the calibrated phase's shapes). "
                                      "Stage by stage covers every step.</p>", 1)
    else:
        ranking = opportunities(aggregates, slices, trace["peaks"], tool)
    if not ranking and metal:
        ranking = time_ranking(aggregates)
    reproduction_detail = metal_reproduction(directory / "index.html") if metal else ""
    findings = ""
    if "qemu" in manifest:
        from .backends.qemu_support import report as qemu_report
        reproduction_detail = qemu_report.reproduction(manifest, directory / "index.html")
        findings = qemu_report.findings(trace, manifest, directory / "index.html")
    flame_link = ""
    if metal:
        from .flame import flame_payload, write_flame_pages
        flame = flame_payload(slices, trace.get("call_sites", {}), trace["peaks"],
                              frame_limit=trace.get("call_site_frame_limit"))
        if flame:
            write_flame_pages(directory, flame, title)
            flame_link = ' · <a href="flame.html">Code flame chart</a>'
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
.point:focus-visible{{outline:2px solid currentColor}}
.lead{{font-size:1.15rem;max-width:62rem}}.note{{color:var(--ink2);font-size:.9rem}}.tag{{color:var(--ink2);font-weight:normal;font-size:.75rem}}th small.tag{{display:block}}
.glossary{{margin:1rem 0;padding:.5rem 1rem;background:#8881}}.glossary summary{{cursor:pointer;font-weight:600}}.glossary dt{{font-weight:600;margin-top:.6rem}}.glossary dd{{margin:0 0 0 1rem;max-width:62rem}}
.coverage{{font-size:.9rem;color:var(--ink2);border-left:3px solid var(--axis);padding-left:.75rem}}
.roofline .rank{{font-weight:bold;font-size:12px}}.roofline-key{{font-size:.9rem;columns:3 16rem}}
.segmented{{display:grid;grid-template-columns:4rem 1fr;gap:.5rem;align-items:center;margin:.35rem 0}}.segmented div{{display:flex;height:1.6rem;gap:2px}}
.segmented span{{min-width:0;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;font-size:.75rem;line-height:1.6rem;padding:0 .3rem;color:#fff;background:color-mix(in srgb,var(--tool-{tool},var(--d3)) calc(100% - var(--shade) * 18%),#777)}}
.stages,.roles{{list-style:none;padding:0;margin:.5rem 0}}.stages>li>details>summary,.stages>li.head{{display:grid;grid-template-columns:8rem 1fr 1fr minmax(18rem,2.2fr);gap:.6rem;align-items:center;padding:.2rem 0;cursor:pointer}}
.stages>li.head,.roles li.head{{font-size:.8rem;color:var(--ink2);cursor:default}}.stage-values{{font-size:.85rem;font-variant-numeric:tabular-nums}}
.bar{{display:block;height:10px;background:linear-gradient(to right,var(--c) var(--w),#8882 var(--w))}}.bar.time{{--c:var(--series)}}.bar.work{{--c:var(--ink2)}}
.roles{{margin:0 0 .6rem 8.6rem;font-size:.85rem}}.roles li{{display:grid;grid-template-columns:minmax(9rem,1.3fr) minmax(12rem,2fr) 6rem 6rem 6rem;gap:.5rem;border-bottom:1px solid #8883;font-variant-numeric:tabular-nums}}
@media(max-width:680px){{.stages>li>details>summary,.stages>li.head{{grid-template-columns:6rem 1fr 1fr}}.stage-values{{grid-column:1 / -1}}.roles{{margin-left:0}}.roles li{{grid-template-columns:1fr 1fr}}}}
</style>
<h1>{title}</h1><p>{escape(trace["run"]["workload"])} · {escape(display_name)} · {escape(path.name)}</p>{intro}
{lead(aggregates, slices, metal)}{tiles}
<p class="coverage">{escape(manifest.get("note", ""))}</p>
<p><a href="timeline.html">Open timeline</a>{flame_link}{dependency_link} · <a href="#reproduce">Reproduce this run</a></p>{glossary(model)}{perfetto}
<div id="report-body" role="tabpanel" aria-labelledby="report-tab">{findings}{stage_view(slices, model, tool) if metal else ""}{ranking}
<h2>Roofline</h2>{roofline(ranked_rows, trace["peaks"], tool)}
<h2 id="activity">Kernel and function activity</h2>
<p>GPU kernel times are summed over the available captures. Replay durations estimate kernel cost.</p>{table}</div>
<h2 id="reproduce">Reproduce this by hand</h2><pre>{escape(recipe or "The manifest has no recorded command.")}</pre>{reproduction_detail}
<details><summary>Manifest, versions and hashes</summary><pre>{escape(json.dumps({k:v for k,v in manifest.items() if k != "identity"}, indent=2, sort_keys=True))}</pre></details>
'''
    (directory / "index.html").write_text(index)
    payload = timeline_payload(trace, display_name, path.name, manifest.get("coverage_note", ""),
                               dependency_report, manifest.get("rate_mode", ""),
                               median_round_ns=(calibration or {}).get("median_round_ns"),
                               flame_report="flame.html" if flame_link else "")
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
