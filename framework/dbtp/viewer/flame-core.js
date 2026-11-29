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

  // ---- CPU call paths (payload from dbtp/callpaths.py: kind "cpu") ----

  // One bar per call of one thread, from its ordered enter/exit events. x is the thread's instructions
  // executed before the event; depth 0 is the thread itself. Calls still open when the list ends (a
  // capped list, or exit() inside a call) close at the list's end and are marked open.
  function callBars(p, thread) {
    const t = p.threads[thread], N = p.nodes, E = t.events, last = E.icount.length - 1;
    const end = t.capped && last >= 0 ? E.icount[last] : t.instructions;
    const bars = [{depth: 0, x0: 0, x1: end, node: t.root, label: t.label, open: false}], stack = [];
    for (let k = 0; k <= last; k++) {
      if (E.kind[k] === 0) {
        const bar = {depth: stack.length + 1, x0: E.icount[k], x1: end, node: E.node[k],
                     label: p.frames[N.frame[E.node[k]]], open: true};
        bars.push(bar);
        stack.push(bar);
      } else {
        const bar = stack.pop();
        if (bar) { bar.x1 = E.icount[k]; bar.open = false; }
      }
    }
    return bars;
  }

  // Ordered events as written by dbtp/callpaths.py: e = entered node or -1 for an exit (which closes the
  // innermost open call), d = instructions since the previous event. Returns {kind, node, icount}.
  function decodeEvents(x) {
    const kind = [], node = [], icount = [], stack = [];
    let at = 0;
    for (let k = 0; k < x.e.length; k++) {
      at += x.d[k];
      if (x.e[k] >= 0) { kind.push(0); node.push(x.e[k]); stack.push(x.e[k]); }
      else { kind.push(1); node.push(stack.length ? stack.pop() : -1); }
      icount.push(at);
    }
    return {kind, node, icount};
  }

  // Function names from the thread root (excluded) down to a call-tree node.
  function nodePath(p, node) {
    const path = [];
    for (let n = node; n >= 0 && p.nodes.frame[n] >= 0; n = p.nodes.parent[n]) path.push(p.frames[p.nodes.frame[n]]);
    return path.reverse();
  }

  // Call paths of the chosen threads merged by function name. value is inclusive (own + callees) in the
  // chosen metric, self is exclusive; instructions/flops/bytes are inclusive and self* exclusive; calls
  // are the calls made on this path. Children are sorted largest first.
  function cctTree(p, threads, metric) {
    const N = p.nodes, column = N[metric];
    const make = (key, label, level) => ({key, label, level, value: 0, self: 0, calls: 0, instructions: 0, flops: 0,
                                          bytes: 0, selfInstructions: 0, selfFlops: 0, selfBytes: 0, first: null,
                                          children: [], kids: new Map()});
    const root = make('', threads.length === 1 ? p.threads[threads[0]].label : 'All threads', 'root');
    const merged = new Map(threads.map(t => [p.threads[t].root, root]));
    for (let i = 0; i < N.parent.length; i++) {
      let m = merged.get(i);
      if (!m) {
        const parent = merged.get(N.parent[i]);
        if (!parent) continue;
        const label = p.frames[N.frame[i]];
        m = parent.kids.get(label);
        if (!m) { m = make(parent.key + '\u0001' + label, label, 'function'); parent.kids.set(label, m); }
        merged.set(i, m);
      }
      m.self += column[i] ?? 0;
      m.calls += N.calls[i];
      m.selfInstructions += N.instructions[i];
      m.selfFlops += N.flops[i];
      m.selfBytes += N.bytes[i];
      if (m.first == null && N.frame[i] >= 0) m.first = i;
    }
    (function finish(n) {
      n.children = [...n.kids.values()];
      delete n.kids;
      n.value = n.self; n.instructions = n.selfInstructions; n.flops = n.selfFlops; n.bytes = n.selfBytes;
      for (const c of n.children) {
        finish(c);
        n.value += c.value; n.instructions += c.instructions; n.flops += c.flops; n.bytes += c.bytes;
      }
      n.children.sort((a, b) => b.value - a.value);
    })(root);
    return root;
  }

  return {NO_LAYER, NO_ROLE, DENSITY_LIMITS, launchPath, chartBars, mergeTree, densityBin, stepLaunches,
          resolveTarget, defaultStep, scopeTimed, scopeMetric, clampView, segmentLabel, formatCount, formatTime,
          callBars, nodePath, cctTree, decodeEvents};
})();
if (typeof module === 'object') module.exports = FlameCore;
