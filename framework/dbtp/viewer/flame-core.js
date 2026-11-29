// SPDX-License-Identifier: MIT
// Flame core shared by flame.html and flame-graph.html. No DOM: tested with node --test.
const FlameCore = (() => {
  const NO_LAYER = '(no layer)', NO_ROLE = '(no role)';
  const DENSITY_LIMITS = [1 / 64, 1 / 8, 1 / 2, 2];  // × ridge, as graph.DENSITY_LIMITS and the timeline

  // Root-first levels of launch i. merged=false is the flame chart (A), merged=true the flame graph (B).
  function launchPath(p, i, mode, merged) {
    const L = p.launches, path = [];
    const phase = L.phase[i] >= 0 ? p.phases[L.phase[i]] : 'unknown';
    path.push({key: 'p:' + phase, label: phase, level: 'phase'});
    if (!merged) path.push({key: 's:' + L.step[i], label: p.steps[L.step[i]].label, level: 'step'});
    if (mode === 'code') {
      // The first stackInferred[s] frames of stack s were not recorded for this launch (flame.grafted).
      const inferred = (p.stackInferred || [])[L.stack[i]] || 0;
      (p.stacks[L.stack[i]] || []).forEach((f, k) =>
        path.push({key: 'f:' + f, label: p.frames[f], level: 'function', inferred: k < inferred}));
    } else {
      const layer = L.layer[i], role = L.role[i];
      if (merged) {
        const kind = layer >= 0 ? p.layerKinds[layer] : NO_LAYER;
        path.push({key: 'lk:' + kind, label: kind, level: 'layer'});
      } else {
        path.push({key: 'l:' + layer, label: layer >= 0 ? p.layers[layer] : NO_LAYER, level: 'layer'});
      }
      path.push({key: 'r:' + role, label: role >= 0 ? p.roles[role] : NO_ROLE, level: 'role'});
    }
    path.push({key: 'k:' + L.kernel[i], label: p.kernels[L.kernel[i]], level: 'kernel'});
    return path;
  }

  function addCost(target, p, i) {
    const L = p.launches;
    target.count++;
    for (const key of ['flops', 'bytes', 'dur']) {
      if (L[key][i] == null) target.missing[key]++;
      else target[key] += L[key][i];
    }
  }

  // Flame chart bars: a launch extends the open bar at depth d only when its keys at depths 0..d
  // all equal the previous launch's. axis 'order' gives the k-th launch the span [k, k+1].
  function chartBars(p, launches, mode, axis) {
    const L = p.launches, bars = [], open = [];
    launches.forEach((i, k) => {
      if (axis === 'time' && (L.start[i] == null || L.dur[i] == null)) return;
      const x0 = axis === 'time' ? L.start[i] : k, x1 = axis === 'time' ? L.start[i] + L.dur[i] : k + 1;
      const path = launchPath(p, i, mode, false);
      let same = 0;
      while (same < path.length && same < open.length && open[same].key === path[same].key) same++;
      open.length = same;
      path.forEach((level, depth) => {
        if (depth >= same) {
          open[depth] = {depth, x0, x1, key: level.key, label: level.label, level: level.level, first: k, last: k,
                         count: 0, flops: 0, bytes: 0, dur: 0, inferred: 0, missing: {flops: 0, bytes: 0, dur: 0}};
          bars.push(open[depth]);
        }
        const bar = open[depth];
        bar.x1 = Math.max(bar.x1, x1);
        bar.last = k;
        if (level.inferred) bar.inferred++;
        addCost(bar, p, i);
      });
    });
    return bars;
  }

  // Merged tree: identical paths add up. metric 'time' counts only launches of fully timed steps.
  function mergeTree(p, launches, mode, metric) {
    const L = p.launches;
    const make = (key, label, level) => ({key, label, level, value: 0, count: 0, flops: 0, bytes: 0, dur: 0, first: null, inferred: 0,
                                          missing: {flops: 0, bytes: 0, dur: 0}, layers: 0, children: [],
                                          kids: new Map(), layerIds: new Set()});
    const root = make('', 'All', 'root');
    root.untimed = 0;
    for (const i of launches) {
      if (metric === 'time' && !(p.steps[L.step[i]].timed && L.dur[i] != null)) { root.untimed++; continue; }
      const value = metric === 'time' ? L.dur[i] : metric === 'flops' ? L.flops[i] ?? 0
        : metric === 'bytes' ? L.bytes[i] ?? 0 : 1;
      let node = root;
      const visit = n => { n.value += value; addCost(n, p, i); if (n.first == null) n.first = i; if (L.layer[i] >= 0) n.layerIds.add(L.layer[i]); };
      visit(node);
      for (const level of launchPath(p, i, mode, true)) {
        let next = node.kids.get(level.key);
        if (!next) { next = make(level.key, level.label, level.level); node.kids.set(level.key, next); }
        node = next;
        visit(node);
        if (level.inferred) node.inferred++;
      }
    }
    (function finish(n) {
      n.children = [...n.kids.values()].sort((a, b) => b.value - a.value);
      n.layers = n.layerIds.size;
      delete n.kids; delete n.layerIds;
      n.children.forEach(finish);
    })(root);
    return root;
  }

  // 0 = unknown (draw --axis), 1..5 = --d1..--d5.
  function densityBin(flops, bytes, ridge) {
    if (flops == null || bytes == null || !bytes) return 0;
    const bin = DENSITY_LIMITS.findIndex(limit => flops / bytes / ridge < limit);
    return bin < 0 ? 5 : bin + 1;
  }

  function stepLaunches(p, step) {
    const s = p.steps[step];
    return Array.from({length: s.count}, (_, k) => s.first + k);
  }

  function resolveTarget(p, round, launch) {
    if (round == null) return null;
    const step = p.steps.findIndex(s => String(s.round) === String(round));
    if (step < 0) return null;
    const hit = launch == null ? -1 : stepLaunches(p, step).find(i => String(p.launches.index[i]) === String(launch));
    return {step, launch: hit == null || hit < 0 ? null : hit};
  }

  // Time is only meaningful when the scope has a step whose every launch is timed.
  function scopeTimed(p, launches) {
    return launches.some(i => p.steps[p.launches.step[i]].timed);
  }
  function scopeMetric(p, launches, wanted) {
    return wanted === 'time' && !scopeTimed(p, launches) ? 'flops' : wanted;
  }

  // A view [x0, x1] at least minSpan wide (centred where it was), no wider than the data plus 4%,
  // and inside the data's extent plus a 2% margin on each side.
  function clampView(view, extent, minSpan) {
    const [e0, e1] = extent, width = Math.max(e1 - e0, minSpan);
    const span = Math.min(Math.max(view[1] - view[0], width / 1e6, minSpan), width * 1.04);
    const center = (view[0] + view[1]) / 2, lo = e0 - width * 0.02, hi = e0 + width * 1.02;
    let a = center - span / 2, z = center + span / 2;
    if (a < lo) { z += lo - a; a = lo; }
    if (z > hi) { a -= z - hi; z = hi; }
    return [a, z];
  }

  // "decode · CB 46–CB 92": a phase bar that covers only some of that phase's steps names them.
  function segmentLabel(p, launches, label) {
    const first = p.steps[p.launches.step[launches[0]]].label, last = p.steps[p.launches.step[launches[launches.length - 1]]].label;
    return label + ' · ' + (first === last ? first : first + '–' + last);
  }

  function defaultStep(p) {
    const step = p.steps.findIndex(s => s.timed);
    return step < 0 ? 0 : step;
  }

  const SI = [[1e12, 'T'], [1e9, 'G'], [1e6, 'M'], [1e3, 'k']];
  function formatCount(value, unit) {
    if (value == null) return '—';
    const [scale, prefix] = SI.find(([s]) => Math.abs(value) >= s) || [1, ''];
    return (scale === 1 ? String(Math.round(value)) : (value / scale).toFixed(2)) + ' ' + prefix + unit;
  }
  function formatTime(ns) {
    if (ns == null) return '—';
    if (ns >= 1e9) return (ns / 1e9).toFixed(2) + ' s';
    if (ns >= 1e6) return (ns / 1e6).toFixed(2) + ' ms';
    if (ns >= 1e3) return (ns / 1e3).toFixed(2) + ' µs';
    return Math.round(ns) + ' ns';
  }

  return {NO_LAYER, NO_ROLE, DENSITY_LIMITS, launchPath, chartBars, mergeTree, densityBin, stepLaunches,
          resolveTarget, defaultStep, scopeTimed, scopeMetric, clampView, segmentLabel, formatCount, formatTime};
})();
if (typeof module === 'object') module.exports = FlameCore;
