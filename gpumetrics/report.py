# SPDX-License-Identifier: MIT
"""Render the w7 replay and logical cost model as an HTML report."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from html import escape
import json
from math import log10
from os.path import relpath
from pathlib import Path
from shlex import quote as shell_quote
from statistics import median
from subprocess import check_output
from urllib.parse import quote

parser = ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True, help="Write the report to this HTML file.")
output = parser.parse_args().output

root = Path('gpumetrics')
inputs = json.loads((root / 'w7-cases.json').read_text())
data = json.loads((root / 'w7-replay.json').read_text())
rows = defaultdict(list)
batched = json.loads((root / 'w7-batched.json').read_text())
ablation = json.loads((root / 'w7-ablation.json').read_text())['sequences']
assert batched['cases'] == inputs['cases']
assert len(batched['results']) == len(inputs['cases'])
batch_seconds = {
    (c['name'], tuple(c['grid']), tuple(c['group'])): r['stage_median_s'] / batched['repeat']
    for c, r in zip(batched['cases'], batched['results']) if c['phase'] == 'decode'
}
full_ms = 1000 * ablation['full']['stage_median_s']
tiny_delta_us = 1e6 * (ablation['full']['stage_median_s'] - ablation['qmm_16_2048']['stage_median_s'])
norm_delta_us = 1e6 * (ablation['full']['stage_median_s'] - ablation['norm']['stage_median_s'])
peaks = {}
assert len(data['cases']) == len(data['results'])
for case, result in zip(data['cases'], data['results']):
    if 'error' in result:
        raise RuntimeError((case['name'], result))
    seconds = result['stage_median_s']
    if case['phase'] == 'decode':
        rows[case['name']].append((case, seconds))
    elif case['phase'] == 'peak':
        peaks[case['name']] = seconds

assert len(rows) == 20 and sum(c['count'] for rr in rows.values() for c, _ in rr) == 83895
assert inputs['w6_flops'] == 218103808
bandwidth = (2 * 128 * 2**20) / peaks['copy_peak'] / 1e9
throughput = (2**20 * 8 * 256 * 2) / peaks['fma_peak'] / 1e9
total = 0
records = []
for name, runs in rows.items():
    count = sum(c['count'] for c, _ in runs)
    flop, read, write = (sum(c[key] * c['count'] for c, _ in runs) / count
                         for key in ('flops', 'read_bytes', 'write_bytes'))
    time = sum(c['count'] * t for c, t in runs) / count
    total += count * time
    records.append((name, runs[0][0], count, flop, read, write, time,
                    (read + write) / time / 1e9, flop / time / 1e9))
records.sort(key=lambda r: r[2] * r[6], reverse=True)

capture_path = Path("frida/results/metal-v2/w7.json")
comparison = "The live GPU comparison awaits a command-buffer capture."
if capture_path.exists():
    verdict = json.loads(check_output(["python3", "gpumetrics/compare.py", str(root / "w7-replay.json"), str(capture_path)]))
    buffers = json.loads(capture_path.read_text())["command_buffers"]
    decode = [1000 * (cb["gpu_end_s"] - cb["gpu_start_s"]) for cb in buffers if cb["launches"] == 357]
    live_median = median(decode)
    comparison = (
        f"All {verdict['launches']:,} launches in {verdict['command_buffers']} launch-bearing live buffers "
        f"matched a replay shape. Their summed GPU time was {verdict['live_summed_gpu_seconds']:.3f} s measured, "
        f"versus {verdict['replay_stage_seconds']:.3f} s estimated from isolated stage medians "
        f"({verdict['replay_to_live_ratio']:.1%} of live time). The {len(decode)} buffers with exactly 357 launches "
        f"had a median of {live_median:.3f} ms, compared with {full_ms:.3f} ms for the full synthetic sequence "
        f"({full_ms-live_median:+.3f} ms vs live). The live buffer timestamps cannot isolate the tiny matmuls. "
        f"The comparison uses live counts and timestamps. Capture SHA-256 {sha256(capture_path.read_bytes()).hexdigest()}."
    )


def x(value):
    return 75 + (log10(value) + 3) * 110

def y(value):
    return 295 - (log10(value) + 1) * 40

roof_x = [0.001, throughput / bandwidth, 1000]
roof = ' '.join(f'{x(v):.1f},{y(min(v*bandwidth, throughput)):.1f}' for v in roof_x)
dots = []
for name, _, count, flop, read, write, time, bw, rate in records:
    label = escape(name)
    dots.append(f'<circle cx="{x(flop/(read+write)):.1f}" cy="{y(rate):.1f}" r="5" fill="#ce622d">'
                f'<title>{label} — {rate:.1f} GFLOP/s, {bw:.1f} GB/s</title></circle>')
ticks = ''.join(f'<text x="{x(10**i):.0f}" y="317" text-anchor="middle">{10**i:g}</text>' for i in range(-3,4))
ticks += ''.join(f'<text x="65" y="{y(10**i)+4:.0f}" text-anchor="end">{10**i:g}</text>' for i in range(-1,6))
table = []
for name, case, count, flop, read, write, time, bw, rate in records:
    batch_us = sum(c['count'] * batch_seconds[c['name'], tuple(c['grid']), tuple(c['group'])]
                   for c, _ in rows[name]) / count * 1e6
    source = escape(case['source'])
    table.append(f'<tr><th scope="row"><a href="../../{source}"><code>{escape(name)}</code></a></th>'
                 f'<td>{escape(case["kind"])}. {escape(case["description"])} {escape(case["reason"])}</td>'
                 f'<td>{count / 235:g}</td><td>{flop:,.0f}</td><td>{read:,.0f}</td><td>{write:,.0f}</td>'
                 f'<td>{time*1e6:.2f}</td><td>{batch_us:.2f}</td><td>{bw:.2f}</td><td>{rate:.2f}</td></tr>')

links = []
for f in ('model.py', 'replay.m', 'peak.metal', 'report.py', 'compare.py', 'sequence.py', 'w7-cases.json', 'w7-replay.json', 'w7-sequence.json', 'w7-batched.json', 'w7-ablation.json'):
    path = root / f
    href = quote(relpath(path, output.parent))
    links.append(f'<li><a href="{href}">{f}</a> <code>{sha256(path.read_bytes()).hexdigest()}</code></li>')

page = f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>w7 Metal kernel costs and replay</title>
<style>
:root {{ color-scheme:light dark }} body {{max-width:1200px;margin:2rem auto;padding:0 1rem;font:15px/1.5 system-ui}}
pre {{padding:1rem;background:#8882;overflow:auto}} .scroll {{overflow:auto}}
table {{border-collapse:collapse;width:100%}} td,th {{border-bottom:1px solid #8886;text-align:left;vertical-align:top;padding:.55rem}}
td:nth-child(n+3) {{text-align:right;white-space:nowrap}} th code {{overflow-wrap:anywhere}}
svg {{display:block;width:100%;max-width:810px;height:auto}} li code {{overflow-wrap:anywhere}}
</style>
<main>
<h1>w7 Metal kernel costs and replay</h1>
<h2>Reproduce this by hand</h2>
<pre><code># From the repository root
python3 gpumetrics/model.py --w7 tensorfold/logs/w7/metal-fprof.log \
  --w6 frida/logs/w6_mlx_metal.log --output gpumetrics/w7-cases.json
xcrun clang -O2 -fobjc-arc -framework Foundation -framework Metal \
  gpumetrics/replay.m -o gpumetrics/replay
gpumetrics/replay gpumetrics/w7-cases.json 7 gpumetrics/w7-replay.json
python3 gpumetrics/sequence.py gpumetrics/w7-cases.json tensorfold/logs/w7/metal-fprof.log gpumetrics/w7-sequence.json
gpumetrics/replay gpumetrics/w7-cases.json 21 gpumetrics/w7-batched.json 36
gpumetrics/replay gpumetrics/w7-sequence.json 41 gpumetrics/w7-ablation.json sequence
python3 gpumetrics/report.py --output {escape(shell_quote(str(output)))}</code></pre>
<p><code>--w7</code> selects the accepted Frida dispatch and stack log. <code>--w6</code> selects the MLX GEMM log used for the arithmetic check. <code>--output</code> selects the generated cases and binding recipes. Clang uses optimization level 2, enables Objective-C automatic reference counting, and links the macOS Foundation and Metal frameworks. The replay takes the cases file, an odd count of timed samples, and an output file in that order. It discards one warmup per case. The sequence script checks that all 235 decode rounds share the same launch order and writes one round with the binding recipes. The optional argument <code>36</code> repeats each decode shape 36 times in one encoder and the table divides its median by 36. <code>sequence</code> runs one full ordered round and two omission variants. The final command regenerates this page.</p>
<pre><code>{escape(Path('gpumetrics/replay.log').read_text().splitlines()[-1])}</code></pre>
<p>The last value is a median stage duration in seconds. Each JSON record also contains individual stage and isolated command-buffer samples. The example is the FMA reference kernel.</p>
<ul>{''.join(links)}</ul>
<h2>Decode kernels</h2>
<p>Apple M4 Max. All 96 launch cases ran, covering 20 distinct kernels across startup, prefill and decode. The table uses the decode shapes and weights each shape by its observed count over 235 rounds. All cost figures are approximate. They count algorithmic work and unique logical tensor bytes, with the per-kernel omissions described below. They exclude GPU cache effects, transaction granularity, and repeated reads. The w6 arithmetic check reproduced 218,103,808 logical GEMM FLOPs. For w7, the model counts two basic operations per fused multiply-add.</p>
<div class="scroll"><table><thead><tr><th>Kernel</th><th>Type, behavior and estimate basis</th><th>Launches/round</th><th>FLOPs/launch</th><th>Read bytes</th><th>Written bytes</th><th>Isolated µs</th><th>Repeated µs/launch</th><th>Logical GB/s</th><th>Logical GFLOP/s</th></tr></thead>
<tbody>{''.join(table)}</tbody></table></div>
<h2>Isolated replay versus the model</h2>
<p>The count-weighted sum of isolated stage medians is {1000*total/235:.3f} ms per decode round. The accepted native run's median 142.78 tok/s corresponds to about 7.00 ms of end-to-end decode time per token. {escape(comparison)} Replay uses synthesized bindings and representative constants, including an attention context of 52 prior tokens in decode. Some startup variants share launch dimensions, so the harness chooses an explicit representative recipe. Original model buffer contents, cache residency and inter-dispatch dependencies are unverified in replay. The encoder stage timing covers one isolated dispatch in its own encoder.</p>
<p>With the shared w7 capture, pass its JSON path as the second argument to the comparison below. It checks that per-shape launch counts cover the same launches as the timestamped command buffers. If one shape spans phases, it uses the v1 phase mix when averaging its replay durations.</p>
<pre><code>python3 gpumetrics/compare.py gpumetrics/w7-replay.json frida/results/metal-v2/w7.json</code></pre>
<h2>One-encoder sequence replay</h2>
<p>The median full sequence took {full_ms:.3f} ms across 41 samples. Omitting the 36 <code>qmm_16_2048</code> launches reduced the median by {tiny_delta_us:.1f} µs ({tiny_delta_us/36:.2f} µs per omitted launch). Omitting the 48 residual norms reduced it by {norm_delta_us:.1f} µs ({norm_delta_us/48:.2f} µs per omitted launch). The review’s 95% bootstrap intervals for the median reductions are 110–684 µs for the tiny matmuls and −72 to 425 µs for the norms. The matmul interval excludes zero in this replay. The norms interval spans zero. The variants ran sequentially, so drift could affect both estimates. Replay reuses synthetic buffers by shape, which changes weight residency and dependencies. The ablation estimates marginal cost in this synthetic sequence. Live per-kernel timing remains unavailable.</p>
<h2>Roofline reference</h2>
<p>The same replay measured {bandwidth:.1f} GB/s for a 128 MiB device-buffer copy, counting both reads and writes, and {throughput/1000:.2f} TFLOP/s for eight FP32 FMA lanes per thread. These achieved rates are local microbenchmark references. Kernel points use logical bytes and FLOPs divided by the isolated encoder duration, so a point above the reference line can reflect cache locality or a mismatch in the traffic model. Hover over a point for its kernel name and rates.</p>
<svg viewBox="0 0 810 350" role="img" aria-label="Log-log roofline chart of kernel arithmetic intensity and logical performance">
<g fill="currentColor" font-size="11">{ticks}<text x="405" y="340" text-anchor="middle">Arithmetic intensity (logical FLOPs per byte)</text><text x="12" y="22">GFLOP/s</text></g>
<path d="M75 50 V295 H735" fill="none" stroke="currentColor"/>
<polyline points="{roof}" fill="none" stroke="#4382d8" stroke-width="2"/>{''.join(dots)}
</svg>
</main></html>
'''
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(page)
