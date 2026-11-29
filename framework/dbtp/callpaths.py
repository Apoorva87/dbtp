# SPDX-License-Identifier: MIT
"""dbtp.callpaths/1: per-thread call trees and ordered call events (schema: callpaths-schema.md)."""
from collections import Counter
import json
from pathlib import Path

from .flame import ridge_of

SCHEMA = "dbtp.callpaths/1"
NODE_COLUMNS = ("parent", "frame", "calls", "instructions", "flops", "bytes_read", "bytes_written")
EVENT_COLUMNS = ("kind", "node", "icount")
ENTER, EXIT = 0, 1
PYTHON_TRACK = "cpu:python"
PAGE_EVENTS = 1_000_000  # ordered events kept for the flame chart page, all threads together


def load_callpaths(path):
    """Read and validate raw/callpaths.json."""
    data = json.loads(Path(path).read_text())
    if data.get("schema") != SCHEMA:
        raise ValueError(f"Expected {SCHEMA}, found {data.get('schema')!r}")
    nodes = data.get("nodes", {})
    lengths = {len(nodes.get(column, ())) for column in NODE_COLUMNS}
    if len(lengths) != 1:
        raise ValueError("Call-tree node columns have different lengths")
    count = lengths.pop()
    frames = len(data.get("frames", ()))
    if any(not -1 <= p < count for p in nodes["parent"]) or any(not -1 <= f < frames for f in nodes["frame"]):
        raise ValueError("A call-tree node names a parent or frame that does not exist")
    for thread in data.get("threads", ()):
        events = thread.get("events", {})
        if len({len(events.get(column, ())) for column in EVENT_COLUMNS}) != 1:
            raise ValueError(f"Thread {thread.get('label', thread.get('id'))}: event columns have different lengths")
        if not 0 <= thread.get("root", -1) < count:
            raise ValueError(f"Thread {thread.get('label', thread.get('id'))}: root node out of range")
    return data


def subtree_instructions(nodes):
    """Instructions over each node's subtree (nodes are listed after their parents)."""
    total = list(nodes["instructions"])
    for node in range(len(total) - 1, -1, -1):
        parent = nodes["parent"][node]
        if parent >= 0:
            total[parent] += total[node]
    return total


def thread_nodes(nodes, root):
    """The nodes of one thread's call tree, root first."""
    inside = {root}
    for node in range(root + 1, len(nodes["parent"])):
        if nodes["parent"][node] in inside:
            inside.add(node)
    return sorted(inside)


def check_callpaths(cp, function_instructions, scope, total_instructions=None):
    """Problems with a call-path record; empty when it passes.

    The call tree must add up to each thread's counted instructions; for every function in scope the
    exclusive instructions summed over its frames must equal the run's per-function count; events must
    be well nested and their instruction counts must not decrease. On a thread whose list is complete,
    every node's calls must equal its enter events (a thread's entry frame may have 0 calls: it was entered,
    not called). Every parentless node must be a thread root, capped must say whether events were dropped,
    and, given the run's counted native instructions, the threads must add up to them. Unmatched returns
    are reported by the tools and are not a failure.
    """
    nodes, problems = cp["nodes"], []
    if any(p >= i for i, p in enumerate(nodes["parent"])):
        return ["call-tree nodes must come after their parents"]
    roots = {thread["root"] for thread in cp["threads"]}
    for node, parent in enumerate(nodes["parent"]):
        if parent < 0 and node not in roots:
            problems.append(f"node {node} has no parent but is no thread's root")
        elif node in roots and (parent != -1 or nodes["frame"][node] != -1):
            problems.append(f"thread root {node} must have parent -1 and frame -1")
    names = [frame["name"] for frame in cp["frames"]]
    totals = subtree_instructions(nodes)
    for thread in cp["threads"]:
        label = thread.get("label") or f"thread {thread['id']}"
        shown = len(thread["events"]["kind"])
        if thread["capped"] != (thread["events_total"] > shown):
            problems.append(f"{label}: capped is {thread['capped']} but {shown:,} of {thread['events_total']:,} events are listed")
        if shown > cp["event_limit"]:
            problems.append(f"{label}: {shown:,} events listed, over the event limit of {cp['event_limit']:,}")
        if not thread["capped"]:
            enters = Counter(n for k, n in zip(thread["events"]["kind"], thread["events"]["node"]) if k == ENTER)
            for node in thread_nodes(nodes, thread["root"]):
                calls = nodes["calls"][node]
                entry = nodes["parent"][node] == thread["root"] and calls == 0
                if node != thread["root"] and calls != enters[node] and not entry:
                    problems.append(f"{label}: {names[nodes['frame'][node]]} (node {node}) has {calls:,} calls "
                                    f"but {enters[node]:,} enter events")
        if totals[thread["root"]] != thread["instructions"]:
            problems.append(f"{label}: call tree holds {totals[thread['root']]:,} instructions, "
                            f"the thread counted {thread['instructions']:,}")
        stack, last = [], 0
        events = thread["events"]
        for kind, node, icount in zip(events["kind"], events["node"], events["icount"]):
            if icount < last:
                problems.append(f"{label}: instruction count decreases at node {node} ({last:,} → {icount:,})")
                break
            last = icount
            top = stack[-1] if stack else thread["root"]
            if kind == ENTER and nodes["parent"][node] == top:
                stack.append(node)
            elif kind == EXIT and stack and stack[-1] == node:
                stack.pop()
            else:
                problems.append(f"{label}: events do not nest at node {node} (open call path {top})")
                break
        # Calls still open at the end are allowed: a capped list, or exit() called inside a call.
    if total_instructions is not None:
        threads = sum(thread["instructions"] for thread in cp["threads"])
        if threads != total_instructions:
            problems.append(f"threads hold {threads:,} instructions, the run counted {total_instructions:,}")
    exclusive = Counter()
    for frame, instructions in zip(nodes["frame"], nodes["instructions"]):
        if frame >= 0:
            exclusive[names[frame]] += instructions
    for name in scope:
        if name in function_instructions and exclusive[name] != function_instructions[name]:
            problems.append(f"{name}: call paths hold {exclusive[name]:,} instructions, "
                            f"the function counted {function_instructions[name]:,}")
    return problems


def cpu_flame_payload(cp, peaks, tool, page_events=PAGE_EVENTS):
    """Page payload for cpu-flame.html and cpu-flame-graph.html.

    The ordered events go under "events", one {e, d} per thread, written to their own file that only the
    flame chart loads: e is the entered node, or -1 for an exit (it always closes the innermost open call),
    and d the instructions since the previous event. The page keeps at most page_events in all; a thread
    cut here is marked capped like one the tool capped. The call tree, and so the flame graph, is exact."""
    modules = sorted({frame["module"] for frame in cp["frames"]})
    module_id = {name: i for i, name in enumerate(modules)}
    nodes = cp["nodes"]
    ridge, ridge_source = ridge_of(peaks)
    keep = max(1, page_events // max(1, len(cp["threads"])))
    threads, events = [], []
    for t in cp["threads"]:
        kinds, ids, counts = t["events"]["kind"], t["events"]["node"], t["events"]["icount"]
        n = min(len(kinds), keep)
        events.append(dict(e=[-1 if kind == EXIT else node for kind, node in zip(kinds[:n], ids[:n])],
                           d=[now - before for before, now in zip([0] + counts[:n - 1], counts[:n])]))
        label = t.get("label") or f"thread {t['id']}"
        threads.append(dict(id=t["id"], label="main thread" if label == "main" else label, root=t["root"],
                            instructions=t["instructions"], eventsTotal=t["events_total"],
                            capped=t["capped"] or n < len(kinds), unmatched=t.get("unmatched_returns", 0)))
    return dict(
        kind="cpu", format=1, tool=tool, ridge=ridge, ridgeSource=ridge_source,
        frames=[frame["name"] for frame in cp["frames"]], modules=modules,
        frameModule=[module_id[frame["module"]] for frame in cp["frames"]],
        nodes=dict(parent=nodes["parent"], frame=nodes["frame"], calls=nodes["calls"],
                   instructions=nodes["instructions"], flops=nodes["flops"],
                   bytes=[r + w for r, w in zip(nodes["bytes_read"], nodes["bytes_written"])]),
        threads=threads, events=events,
        sources=dict(instructions="counted", flops="counted", bytes="counted", calls="counted"))


def check_run(path, trace, manifest):
    """dbtp check: validate raw/callpaths.json when the run has one; print the result or raise."""
    record = Path(path) / "raw" / "callpaths.json"
    if not record.is_file():
        return
    cp = load_callpaths(record)
    functions = Counter()
    for row in trace["slices"]:
        # Native functions only: the Python track (Frida FPROF_PY=1) re-attributes the same instructions.
        if (row["kind"] == "cpu_function" and row.get("track") != PYTHON_TRACK
                and row.get("counters", {}).get("instructions") is not None):
            functions[row["name"]] += row["counters"]["instructions"]
    scope = manifest.get("spec", {}).get("compare", {}).get("cpu_functions", [])
    problems = check_callpaths(cp, functions, scope, total_instructions=sum(functions.values()))
    if problems:
        raise ValueError("Call paths failed: " + "; ".join(problems[:20])
                         + (f"; and {len(problems) - 20} more" if len(problems) > 20 else ""))
    unmatched = sum(t.get("unmatched_returns", 0) for t in cp["threads"])
    exclusive = Counter()
    for frame, instructions in zip(cp["nodes"]["frame"], cp["nodes"]["instructions"]):
        if frame >= 0:
            exclusive[cp["frames"][frame]["name"]] += instructions
    same = sum(exclusive[name] == count for name, count in functions.items())
    print(f"Call paths passed for {len(cp['threads'])} threads and {len(cp['nodes']['parent']):,} call paths "
          f"({unmatched:,} unmatched returns; {same:,} of {len(functions):,} functions match their per-function "
          f"instructions exactly{', scope: ' + ', '.join(scope) if scope else ', no compare scope in the spec'})")
