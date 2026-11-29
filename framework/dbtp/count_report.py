# SPDX-License-Identifier: MIT
"""Render a count run as an offline, interactive instruction profile."""
from bisect import bisect_right
from collections import defaultdict
from hashlib import sha256
from html import escape
from pathlib import Path
import re
import subprocess
from urllib.parse import quote

from . import count_aarch64 as arm
from .counts import BLOCKS, normalize, summarize
from .report import json_text

GROUPS = ("integer", "fp", "load", "store", "branch", "other")


def dwarf_locations(module, allowed):
    """Return module-relative line locations from matching local debug data."""
    binary = Path(module["path"])
    bundle = binary.with_suffix(binary.suffix + ".dSYM")
    debug = bundle if bundle.is_dir() else binary
    if not allowed or not binary.is_file():
        return {}
    try:
        def xcode(*args):
            return subprocess.check_output(["xcrun", *args], text=True, stderr=subprocess.DEVNULL)

        if module["uuid"].lower() not in xcode("dwarfdump", "--uuid", debug).lower():
            return {}
        segment = re.search(r"^ +segname __TEXT\n +vmaddr (0x[0-9a-f]+)",
                            xcode("otool", "-arch", "arm64", "-l", binary), re.MULTILINE)
        if not segment:
            return {}
        base = int(segment[1], 16)
        sections = xcode("dwarfdump", "--debug-line", debug).split("debug_line[")[1:]
    except (OSError, subprocess.CalledProcessError):
        return {}

    locations = {}
    for section in sections:
        directories = dict(re.findall(r'include_directories\[\s*(\d+)\] = "([^"]+)"', section))
        files = {}
        for file_id, name, directory in re.findall(
                r'file_names\[\s*(\d+)\]:\s+name: "([^"]+)"\s+dir_index: (\d+)', section):
            path = (Path(directories.get(directory, "")) / name).resolve()
            if path.is_file() and any(path.is_relative_to(root) for root in allowed):
                files[file_id] = path
        for address, line, file_id, flags in re.findall(
                r'^(0x[0-9a-f]+) +([0-9]+) +[0-9]+ +([0-9]+) +\d+ +\d+ +\d+ *(.*)$',
                section, re.MULTILINE):
            offset = int(address, 16) - base
            if offset >= 0:
                locations[offset] = (files[file_id], int(line)) if (
                    int(line) and file_id in files and "end_sequence" not in flags) else None
    return locations


def source_link(path, line, folder, copied):
    if path not in copied:
        target = "source-" + sha256(str(path).encode()).hexdigest()[:16] + ".html"
        text = path.read_text(errors="replace")
        lines = [
            f'<span id="L{i}"><a href="#L{i}">{i}</a>  {escape(content)}</span>'
            for i, content in enumerate(text.splitlines(), 1)
        ]
        (folder / target).write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8"><title>'
            + escape(path.name) + '</title><style>body{font:16px system-ui;margin:2em;'
            'color-scheme:light dark}pre span{display:block}pre span:target{background:Highlight;'
            'color:HighlightText}a{color:inherit}</style><a href="index.html">Instruction profile</a>'
            '<h1>' + escape(path.name) + '</h1><pre>' + '\n'.join(lines) + '</pre></html>')
        copied[path] = target, len(lines)
    target, length = copied[path]
    if 1 <= line <= length:
        return {"text": f"{path.name}:{line}", "html": f"{target}#L{line}",
                "editor": f"vscode://file{quote(str(path))}:{line}"}
    return None


def metrics(rows):
    summary = summarize(rows)
    mix = dict.fromkeys(GROUPS, 0)
    for name, count in summary["mix"].items():
        group = name.partition("_")[0]
        mix[group if group in mix else "other"] += count
    return {**summary, "groups": mix}


def report_counts(path, profile, spec, root):
    folder = path / "report"
    folder.mkdir(exist_ok=True)
    allowed = [(root / src).resolve() for src in spec.get("source_roots", [])]
    blocks = list(profile["hot_blocks"])
    tools = [m for m in profile["modules"] if m.get("role") == "tool"]
    tool_ids = {m["id"] for m in tools}
    tool_blocks = [b for b in profile["blocks"] if b["module"] in tool_ids and b["executions"]]
    if tool_blocks:
        source = dict(schema=BLOCKS, modules=[{**m, "role": "application"} for m in tools],
                      coverage=profile["coverage"], blocks=tool_blocks)
        blocks += normalize(source, profile["run"])["hot_blocks"]

    modules = {}
    ranges, starts, locs, loc_starts = {}, {}, {}, {}
    for module in profile["modules"]:
        ident = module["id"]
        kind = "tool" if ident in tool_ids else "cache" if "cache_uuid" in module else "app"
        modules[ident] = {"name": Path(module["path"]).name, "type": kind}
        ranges[ident] = module.get("functions", [])
        starts[ident] = [f["start"] for f in ranges[ident]]
        locs[ident] = dwarf_locations(module, allowed) if kind == "app" and ranges[ident] else {}
        loc_starts[ident] = sorted(locs[ident])

    def function_at(module, offset):
        i = bisect_right(starts[module], offset) - 1
        if i >= 0 and offset < ranges[module][i]["end"]:
            return ranges[module][i]["name"].removeprefix("_"), ranges[module][i]["start"]
        return "Unresolved function", None

    items = []
    grouped = defaultdict(list)
    copied = {}
    for block in blocks:
        module, offset = block["module"], block["offset"]
        name, function_start = function_at(module, offset)
        i = bisect_right(loc_starts[module], offset) - 1
        location = None
        if function_start is not None and i >= 0 and loc_starts[module][i] >= function_start:
            location = locs[module][loc_starts[module][i]]
        source = source_link(*location, folder, copied) if location else None
        rows = block["instructions"]
        for row in rows:
            grouped[(module, *function_at(module, row["offset"]))].append(row)
        key = f"{module}+{offset:x}+{rows[0]['encoding']}"
        instructions = []
        for row in rows:
            target = arm.direct_target(row["encoding"], row["offset"])
            asm = row["assembly"]
            if target is not None:
                destination = f"-0x{-target:x}" if target < 0 else f"+0x{target:x}"
                asm = re.sub(r"(?<= )0x[0-9a-f]+(?: <[^>]*>)?$", destination, asm)
            instructions.append([row[k] for k in ("offset", "encoding", "primary", "executions",
                                                   "bytes_read", "bytes_written", "flops", "bound")] + [asm])
        items.append({"id": key, "module": module, "offset": offset, "name": name, "source": source,
                      "executions": block["executions"], "rows": instructions, **metrics(rows)})
    functions = [{"name": name, "module": module, "offset": start, **metrics(rows)}
                 for (module, name, start), rows in grouped.items()]
    coverage = profile["coverage"]
    run = {k: profile["run"][k] for k in ("id", "tool", "workload", "binary_sha256")}
    payload = dict(run=run, modules=modules, blocks=items, functions=functions, coverage=coverage,
                   classifier=profile["classifier"], cross_check=profile["cross_check"])
    template = (Path(__file__).parent / "viewer" / "counts.html").read_text()
    result = folder / "index.html"
    result.write_text(template.replace("@DATA@", json_text(payload).replace("<", "\\u003c")))
    return result
