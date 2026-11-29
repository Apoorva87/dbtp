// SPDX-License-Identifier: MIT
// Flame core: paths, flame-chart bars, merged tree and density bins (run: node --test tests/flame_core.test.js)
const test = require('node:test');
const assert = require('node:assert/strict');
const F = require('../dbtp/viewer/flame-core.js');

// rows: {stack, layer, flops, dur}; stack 1 = main › run › proj, stack 2 = main › run › attn
function payload(rows, {timed = true, steps} = {}) {
  const n = rows.length;
  return {
    ridge: 29.6, hasStacks: true, leaf: ['dispatch'],
    frames: ['main', 'run', 'proj', 'attn'], stacks: [[], [0, 1, 2], [0, 1, 3]], stackInferred: [0, 0, 0],
    kernels: ['qmm', 'attn_k'], kernelNames: ['qmm_full', 'attn_full'], sourceUrls: ['', ''],
    layers: ['L0 GDN', 'L1 GDN', 'L2 Attn'], layerKinds: ['GDN layers', 'GDN layers', 'Attn layers'],
    roles: ['In-proj'], phases: ['decode'], shapes: [], sources: ['modeled'],
    steps: steps || [{round: 0, label: 'CB 0', phase: 'decode', kind: 0, timed, start: 0, dur: 100 * n, first: 0, count: n}],
    kinds: [{label: 'CB 0', phase: 'decode', steps: [0]}],
    launches: {
      step: rows.map(r => r.step ?? 0), index: rows.map((_, i) => i),
      kernel: rows.map(r => (r.stack ?? 1) === 2 ? 1 : 0), stack: rows.map(r => r.stack ?? 1),
      layer: rows.map(r => r.layer ?? 0), role: rows.map(r => (r.layer ?? 0) < 0 ? -1 : 0),
      phase: rows.map(() => 0), shape: rows.map(() => -1), source: rows.map(() => 0),
      start: rows.map((_, i) => timed ? i * 100 : null), dur: rows.map(r => timed ? (r.dur ?? 100) : null),
      flops: rows.map(r => r.flops ?? 10), bytes: rows.map(() => 10),
    },
  };
}
const all = p => p.launches.step.map((_, i) => i);
const spans = (bars, label) => bars.filter(b => b.label === label).map(b => [b.x0, b.x1]);
const child = (node, label) => node.children.find(c => c.label === label);

test('adjacent launches under one frame share a bar', () => {
  const p = payload([{stack: 1}, {stack: 1}, {stack: 2}]);
  const bars = F.chartBars(p, all(p), 'code', 'order');
  assert.deepEqual(spans(bars, 'proj'), [[0, 2]]);
  assert.deepEqual(spans(bars, 'attn'), [[2, 3]]);
  assert.deepEqual(spans(bars, 'run'), [[0, 3]]);
  assert.equal(bars.find(b => b.label === 'proj').depth, 4);
  assert.equal(bars.find(b => b.label === 'qmm').depth, 5);
});

test('the same frame apart in time draws two bars', () => {
  const p = payload([{stack: 1}, {stack: 2}, {stack: 1}]);
  assert.deepEqual(spans(F.chartBars(p, all(p), 'code', 'order'), 'proj'), [[0, 1], [2, 3]]);
});

test('time axis uses placed start and end', () => {
  const p = payload([{stack: 1}, {stack: 1}, {stack: 2}]);
  assert.deepEqual(spans(F.chartBars(p, all(p), 'code', 'time'), 'run'), [[0, 300]]);
});

test('merged tree sums and sorts', () => {
  const p = payload([{stack: 1, flops: 10}, {stack: 1, flops: 20}, {stack: 2, flops: 5}]);
  const run = child(child(child(F.mergeTree(p, all(p), 'code', 'flops'), 'decode'), 'main'), 'run');
  assert.deepEqual(run.children.map(c => [c.label, c.value]), [['proj', 30], ['attn', 5]]);
  assert.deepEqual(run.children.map(c => c.first), [0, 2]);
});

test('time ignores untimed steps', () => {
  const p = payload([{stack: 1}, {stack: 1}, {stack: 2}], {timed: false});
  const root = F.mergeTree(p, all(p), 'code', 'time');
  assert.equal(root.value, 0);
  assert.equal(root.untimed, 3);
  assert.equal(F.defaultStep(p), 0);
  const two = payload([{stack: 1}, {stack: 1, step: 1}], {steps: [
    {round: 0, label: 'CB 0', phase: 'decode', kind: -1, timed: false, start: null, dur: null, first: 0, count: 1},
    {round: 1, label: 'CB 1', phase: 'decode', kind: -1, timed: true, start: 100, dur: 100, first: 1, count: 1}]});
  assert.equal(F.defaultStep(two), 1);
});

test('model mode merges layers by kind', () => {
  const p = payload([{layer: 0}, {layer: 1}, {layer: 2}]);
  const gdn = child(child(F.mergeTree(p, all(p), 'model', 'launches'), 'decode'), 'GDN layers');
  assert.equal(gdn.layers, 2);
  assert.equal(gdn.value, 2);
});

test('unlabelled launches stay visible', () => {
  const p = payload([{layer: -1}]);
  const labels = F.launchPath(p, 0, 'model', true).map(level => level.label);
  assert.ok(labels.includes('(no layer)'));
  assert.ok(labels.includes('(no role)'));
});

test('density bins match the timeline', () => {
  assert.equal(F.densityBin(3.38, 1, 29.6), 2);
  assert.equal(F.densityBin(64.5, 1, 29.6), 5);
  assert.equal(F.densityBin(0.4, 1, 29.6), 1);
  assert.equal(F.densityBin(null, 1, 29.6), 0);
  assert.equal(F.densityBin(1, 0, 29.6), 0);
});

test('bad deep links fall back', () => {
  const p = payload([{stack: 1}, {stack: 2}]);
  assert.equal(F.resolveTarget(p, '99', '0'), null);
  assert.deepEqual(F.resolveTarget(p, '0', '1'), {step: 0, launch: 1});
  assert.deepEqual(F.resolveTarget(p, '0', '999'), {step: 0, launch: null});
  assert.equal(F.resolveTarget(p, null, null), null);
});

test('whole-run layout of 100k launches stays fast', () => {
  const p = payload(Array.from({length: 100000}, (_, i) => ({stack: i % 3 === 2 ? 2 : 1})));
  const began = performance.now();
  const bars = F.chartBars(p, all(p), 'code', 'order');
  assert.ok(bars.length > 0);
  assert.ok(performance.now() - began < 2000, 'layout took too long');
});

test('numbers and times read in SI units', () => {
  assert.equal(F.formatTime(850), '850 ns');
  assert.equal(F.formatTime(4_940_000), '4.94 ms');
  assert.equal(F.formatTime(null), '—');
  assert.equal(F.formatCount(3_800_000_000, 'FLOP'), '3.80 GFLOP');
  assert.equal(F.formatCount(1_123_000_000, 'B'), '1.12 GB');
  assert.equal(F.formatCount(12, 'B'), '12 B');
});

test('inferred callers are marked on paths, bars and merged nodes', () => {
  const p = payload([{stack: 1}, {stack: 1}, {stack: 2}]);
  p.stackInferred = [0, 1, 0];
  const path = F.launchPath(p, 0, 'code', false);
  assert.deepEqual(path.filter(l => l.level === 'function').map(l => [l.label, l.inferred]), [['main', true], ['run', false], ['proj', false]]);
  const mains = F.chartBars(p, all(p), 'code', 'order').filter(b => b.label === 'main');
  assert.deepEqual(mains.map(b => [b.count, b.inferred]), [[3, 2]]);
  const main = child(child(F.mergeTree(p, all(p), 'code', 'launches'), 'decode'), 'main');
  assert.equal(main.inferred, 2);
  assert.equal(child(main, 'run').inferred, 0);
});

test('a scope with no timed step falls back from time to FLOPs', () => {
  const untimed = payload([{stack: 1}, {stack: 2}], {timed: false}), timed = payload([{stack: 1}]);
  assert.equal(F.scopeMetric(untimed, all(untimed), 'time'), 'flops');
  assert.equal(F.scopeMetric(untimed, all(untimed), 'bytes'), 'bytes');
  assert.equal(F.scopeMetric(timed, all(timed), 'time'), 'time');
  assert.equal(F.scopeTimed(untimed, all(untimed)), false);
});

test('zoom never collapses to an empty range and stays near the data', () => {
  assert.deepEqual(F.clampView([5, 5], [0, 100], 1), [4.5, 5.5]);
  assert.deepEqual(F.clampView([-50, 0], [0, 100], 1), [-2, 48]);
  assert.deepEqual(F.clampView([0, 1000], [0, 100], 1), [-2, 102]);
});

test('a segment of a phase names the steps it covers', () => {
  const p = payload([{stack: 1}, {stack: 1, step: 1}], {steps: [
    {round: 46, label: 'CB 46', phase: 'decode', kind: -1, timed: true, start: 0, dur: 100, first: 0, count: 1},
    {round: 92, label: 'CB 92', phase: 'decode', kind: -1, timed: true, start: 100, dur: 100, first: 1, count: 1}]});
  assert.equal(F.segmentLabel(p, [0, 1], 'decode'), 'decode · CB 46–CB 92');
  assert.equal(F.segmentLabel(p, [1], 'decode'), 'decode · CB 92');
});

// ---- CPU call paths (dbtp.callpaths/1 payload); the same sample as tests/test_callpaths.py ----
function cpuPayload({threads = 1, cap = null} = {}) {
  const events = [[0, 1, 5], [0, 2, 9], [0, 3, 14], [1, 3, 18], [1, 2, 23], [0, 2, 25], [0, 3, 35], [1, 3, 39],
                  [1, 2, 39], [0, 4, 41], [0, 5, 44], [1, 5, 46], [0, 5, 47], [1, 5, 49], [1, 4, 51], [1, 1, 53]];
  const shown = cap ? events.slice(0, cap) : events;
  const nodes = {parent: [-1, 0, 1, 2, 1, 4], frame: [-1, 0, 1, 2, 3, 3], calls: [0, 1, 2, 2, 1, 2],
                 instructions: [5, 10, 20, 8, 6, 4], flops: [0, 0, 40, 0, 0, 0], bytes: [0, 8, 120, 16, 0, 0]};
  const p = {kind: 'cpu', ridge: 29.6, frames: ['main', 'work', 'leaf', 'fib'], nodes, threads: []};
  for (let t = 0; t < threads; t++) {
    const offset = t * 6;
    if (t) for (const key of Object.keys(nodes)) nodes[key].push(...nodes[key].slice(0, 6).map((v, i) =>
      key === 'parent' ? (v < 0 ? -1 : v + offset) : v));
    p.threads.push({id: t + 1, label: t ? 'worker' : 'main thread', root: offset, instructions: 53, capped: !!cap,
                    eventsTotal: events.length, events: {kind: shown.map(e => e[0]), node: shown.map(e => e[1] + offset),
                    icount: shown.map(e => e[2])}});
  }
  return p;
}
const spansOf = (bars, label) => bars.filter(b => b.label === label).map(b => [b.depth, b.x0, b.x1]);

test('call bars nest and close at the exit instruction count', () => {
  const bars = F.callBars(cpuPayload(), 0);
  assert.deepEqual(spansOf(bars, 'main thread'), [[0, 0, 53]]);
  assert.deepEqual(spansOf(bars, 'main'), [[1, 5, 53]]);
  assert.deepEqual(spansOf(bars, 'work'), [[2, 9, 23], [2, 25, 39]]);
  assert.deepEqual(spansOf(bars, 'leaf'), [[3, 14, 18], [3, 35, 39]]);
});

test('recursion stacks one row per level', () => {
  assert.deepEqual(spansOf(F.callBars(cpuPayload(), 0), 'fib'), [[2, 41, 51], [3, 44, 46], [3, 47, 49]]);
  assert.deepEqual(F.nodePath(cpuPayload(), 5), ['main', 'fib', 'fib']);
});

test('a capped list leaves open bars marked open', () => {
  const bars = F.callBars(cpuPayload({cap: 3}), 0);
  assert.deepEqual(bars.filter(b => b.open).map(b => [b.label, b.x1]), [['main', 14], ['work', 14], ['leaf', 14]]);
  assert.deepEqual(spansOf(bars, 'main thread'), [[0, 0, 14]]);
});

test('merged call tree is inclusive and merges threads by path', () => {
  const p = cpuPayload({threads: 2});
  const one = F.cctTree(p, [0], 'instructions'), both = F.cctTree(p, [0, 1], 'instructions');
  const main = child(one, 'main');
  assert.equal(one.value, 53);
  assert.equal(main.value, 48);
  assert.equal(child(main, 'work').value, 28);
  assert.equal(child(main, 'work').self, 20);
  assert.deepEqual(main.children.map(c => c.label), ['work', 'fib']);
  assert.equal(child(both, 'main').value, 96);
});

test('calls metric counts entries over the subtree', () => {
  const work = child(child(F.cctTree(cpuPayload(), [0], 'calls'), 'main'), 'work');
  assert.equal(work.calls, 2);
  assert.equal(work.value, 4);
});

test('decodeEvents restores kinds, exit nodes and absolute instruction counts', () => {
  const p = cpuPayload(), E = p.threads[0].events;
  const encoded = {e: E.kind.map((k, i) => k ? -1 : E.node[i]), d: E.icount.map((x, i) => x - (i ? E.icount[i - 1] : 0))};
  assert.deepEqual(F.decodeEvents(encoded), E);
});
