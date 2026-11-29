# SPDX-License-Identifier: MIT
"""raw/callpaths.json from the QEMU plugin's call-path file.

One QEMU run executes more than one guest binary (w1 and w2 also run the default build for the hoisting
comparison), and the plugin writes the guest threads of every region. Each thread object also carries plugin
details outside dbtp.callpaths/1: "module" (the guest binary), "tpidr_el0", "outside_calls" (BL/BLR targets in
no region: PLT stubs, _init, the vDSO), "tail_calls", "entries_from_outside" (functions entered from such code),
"identified" (thread look-ups after an exception or interrupt), "vcpu_moves", "open_frames" and "first_frame"
(the function a thread was first seen inside, given a frame with no call; null when it began at a function's
start). select_module
keeps one binary's threads, renumbers their nodes and frames, and returns the schema fields and the details apart.
"""
import json
from pathlib import Path

NODE_COLUMNS = ("parent", "frame", "calls", "instructions", "flops", "bytes_read", "bytes_written")
DETAILS = ("tpidr_el0", "outside_calls", "tail_calls", "entries_from_outside", "identified", "vcpu_moves",
           "open_frames", "first_frame")


def select_module(raw, module):
    """(dbtp.callpaths/1 dict for the threads of `module`, per-thread details, threads left out)."""
    nodes = raw["nodes"]
    owner = []
    for i, parent in enumerate(nodes["parent"]):
        owner.append(i if parent < 0 else owner[parent])
    chosen = [t for t in raw["threads"] if t["module"] == module]
    roots = {t["root"] for t in chosen}
    keep = [i for i in range(len(owner)) if owner[i] in roots]
    index = {old: new for new, old in enumerate(keep)}
    frames, frame_index = [], {}
    columns = {column: [] for column in NODE_COLUMNS}
    for i in keep:
        frame = nodes["frame"][i]
        if frame >= 0 and frame not in frame_index:
            frame_index[frame] = len(frames)
            frames.append(dict(name=raw["frames"][frame]["name"], module=raw["frames"][frame]["module"]))
        columns["parent"].append(-1 if nodes["parent"][i] < 0 else index[nodes["parent"][i]])
        columns["frame"].append(frame_index[frame] if frame >= 0 else -1)
        for column in NODE_COLUMNS[2:]:
            columns[column].append(nodes[column][i])
    threads, details = [], []
    for t in chosen:
        events = t["events"]
        threads.append(dict(id=t["id"], label=t["label"], root=index[t["root"]], instructions=t["instructions"],
                            events=dict(kind=events["kind"], node=[index[n] for n in events["node"]],
                                        icount=events["icount"]),
                            events_total=t["events_total"], capped=t["capped"],
                            unmatched_returns=t["unmatched_returns"]))
        details.append(dict(id=t["id"], **{key: t[key] for key in DETAILS}))
    record = dict(schema=raw["schema"], tool="qemu", event_limit=raw["event_limit"], frames=frames,
                  nodes=columns, threads=threads)
    return record, details, len(raw["threads"]) - len(chosen)


def write_callpaths(plugin_file, out_file, module, region_instructions):
    """Write out_file for one guest binary; check that its threads hold every instruction the region counted."""
    raw = json.loads(Path(plugin_file).read_text())
    record, details, others = select_module(raw, module)
    held = sum(t["instructions"] for t in record["threads"])
    if held != region_instructions:
        raise ValueError(f"QEMU call paths hold {held:,} instructions of {module}, "
                         f"its functions counted {region_instructions:,}. See {plugin_file}")
    Path(out_file).write_text(json.dumps(record, separators=(",", ":")) + "\n")
    return dict(module=module, threads=details, other_threads=others, event_limit=record["event_limit"],
                instructions=held, unmatched_returns=sum(t["unmatched_returns"] for t in record["threads"]),
                capped=any(t["capped"] for t in record["threads"]))
