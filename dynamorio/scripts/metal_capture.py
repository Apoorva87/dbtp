# SPDX-License-Identifier: MIT
"""Convert a finished dbtprof Metal capture into the project JSON format.

Raw rows (metal_capture.c): pipeline, launch (one per pipeline/kind/grid/group/stack, with the
stack id last; captures from before 2026-11-29 have no stack id), stack (one per frame,
innermost first), buffer, constant, command, finished.
Each kernel's call_sites are [{"id", "count", "frames"}], frames "module!symbol" innermost
first (as the Frida backend writes them); "id" is absent for captures without stacks.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

KINDS = ("threadgroups", "threads", "indirect")


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def demangle(names):
    """C++ names from dladdr (no Mach-O underscore) to readable ones, in one c++filt call."""
    names = sorted(set(names))
    if not names:
        return {}
    output = subprocess.run(["/usr/bin/c++filt", "-n"], input="\n".join(names) + "\n",
                            check=True, text=True, capture_output=True).stdout.splitlines()
    return dict(zip(names, output)) if len(output) == len(names) else {name: name for name in names}


def frame_names(frames):
    """[(pc, symbol, image, base)] -> ["module!symbol" or "module+0xoffset" or "0xpc"]."""
    pretty = demangle(symbol for _, symbol, _, _ in frames if symbol != "?")
    names = []
    for pc, symbol, image, base in frames:
        module = Path(image).name if image else ""
        if symbol != "?":
            names.append(f"{module}!{pretty[symbol]}" if module else pretty[symbol])
        elif module and int(base, 16):
            names.append(f"{module}+0x{int(pc, 16) - int(base, 16):x}")
        else:
            names.append(pc)
    return names


def read_stacks(lines):
    """stack id -> [(pc, symbol, image, base)] innermost first."""
    frames = {}
    for line in lines:
        if line.startswith("stack\t"):
            _, stack, index, pc, symbol, _, image, base = line.split("\t")
            frames.setdefault(stack, {})[int(index)] = (pc, symbol, image, base)
    return {stack: [rows[i] for i in sorted(rows)] for stack, rows in frames.items()}


def launch_fields(fields):
    """A launch row's fields -> (pipeline, kind, shape, count, innermost frame, stack id)."""
    pipeline, value, *rest = fields
    caller, name, _, image, slide = rest[7:12]
    stack = rest[12] if len(rest) > 12 else None
    return (pipeline, int(value), tuple(map(int, rest[:6])), int(rest[6]),
            (caller, name, image, slide), stack)


def call_sites(lines):
    """(pipeline, kind, shape) -> {site: count} and site -> {"id"?, "frames"}.
    A site is the stack id, or the innermost frame for captures without stacks."""
    stacks = read_stacks(lines)
    names = {stack: frame_names(frames) for stack, frames in stacks.items()}
    by_launch, sites = {}, {}
    for line in lines:
        if not line.startswith("launch\t"):
            continue
        pipeline, kind, shape, count, inner, stack = launch_fields(line.split("\t")[1:])
        if stack is not None:
            site = stack
            sites[site] = {"id": stack, "frames": names[stack]}
        else:
            site = inner
            sites[site] = {"frames": frame_names([inner])}
        counts = by_launch.setdefault((pipeline, kind, shape), Counter())
        counts[site] += count
    return by_launch, sites


def site_rows(counts, sites):
    rows = []
    for site, count in counts.items():
        row = dict(sites[site])
        row["count"] = count
        rows.append(row)
    return rows


def convert(prefix, workload, binary):
    kernels = {}
    shapes = {}
    sites = {}
    commands = []
    footer = None
    lines = prefix.with_suffix(".raw.tsv").read_text().splitlines()
    launch_sites, site_names = call_sites(lines)
    for line in lines:
        kind, *fields = line.split("\t")
        if kind == "pipeline":
            pipeline, source, name = fields
            digest = relative = None
            if int(source):
                data = prefix.with_suffix(f".source-{source}.metal").read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                relative = f"kernels/{digest}.metal"
                target = prefix.parent / relative
                target.parent.mkdir(exist_ok=True)
                if not target.exists():
                    target.write_bytes(data)
                elif sha256(target) != digest:
                    raise ValueError(f"Source hash mismatch: {target}")
            kernels[pipeline] = dict(pipeline=pipeline, function=name, source_sha256=digest,
                                     source_file=relative, launches=0, shapes=[], buffers=[],
                                     constants=[], call_sites=[])
            shapes[pipeline] = Counter()
            sites[pipeline] = Counter()
        elif kind == "launch":
            pipeline, value, shape, count, _, _ = launch_fields(fields)
            kernels[pipeline]["launches"] += count
            shapes[pipeline][(KINDS[value], shape)] += count
        elif kind == "stack":
            pass
        elif kind == "buffer":
            pipeline, *values = fields
            index, minimum, maximum, offset = map(int, values)
            kernels[pipeline]["buffers"].append(dict(index=index, bytes_min=minimum,
                                                       bytes_max=maximum, offset_max=offset))
        elif kind == "constant":
            pipeline, index, length, sample = fields
            kernels[pipeline]["constants"].append(dict(index=int(index), length=int(length),
                                                        sample_hex=sample))
        elif kind == "command":
            seq, start, end, launches = fields
            commands.append(dict(seq=int(seq), gpu_start_s=float(start), gpu_end_s=float(end),
                                 launches=int(launches)))
        elif kind == "finished":
            footer = tuple(map(int, fields))
        else:
            raise ValueError(f"Unknown capture row: {kind}")
    if footer is None or not kernels:
        raise ValueError("Capture did not finish or recorded no kernels")
    if footer != (len(commands), len(commands)):
        raise ValueError(f"Capture missing command-buffer completions: {footer}")
    commands.sort(key=lambda row: row["seq"])
    for (pipeline, _, _), counts in launch_sites.items():
        sites[pipeline].update(counts)
    for pipeline, kernel in kernels.items():
        kernel["shapes"] = [dict(kind=kind, grid=shape[:3], group=shape[3:], count=count)
                            for (kind, shape), count in shapes[pipeline].items()]
        kernel["call_sites"] = site_rows(sites[pipeline], site_names)
    return dict(tool="dynamorio", workload=workload, binary_sha256=sha256(binary),
                kernels=list(kernels.values()), command_buffers=commands)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="Prefix passed to dbtprof -metal")
    parser.add_argument("workload", choices=("w6", "w7", "source-smoke"))
    parser.add_argument("binary", type=Path, help="Profiled executable to hash")
    args = parser.parse_args()
    capture = convert(args.prefix, args.workload, args.binary)
    destination = args.prefix.with_suffix(".json")
    destination.write_text(json.dumps(capture, indent=2) + "\n")
    total = sum(row["launches"] for row in capture["kernels"])
    print(f"{destination}: {total} dispatches, {len(capture['kernels'])} pipelines, "
          f"{len(capture['command_buffers'])} completed command buffers")
