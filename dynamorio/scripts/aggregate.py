#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Aggregate dbtprof output (one CSV per run) into per-function tables.

Usage: python3 -I aggregate.py <run.csv> [--funcs f1,f2,...] [--top N] [--json out.json]

Blocks in modules DynamoRIO knows were symbolized in-process with drsyms.
Blocks in modules DynamoRIO does not report (the dyld shared cache: libSystem,
Accelerate, Metal, ...) are symbolized here with scripts/tests/dladdr_probe,
which uses dladdr() in a fresh process: the shared cache has the same slide in
every process for one boot. dladdr only knows exported symbols, so those names
are the nearest exported symbol ("~" marks them).

Functions are keyed by module and entry (module offset of the symbol, or its address
for shared-cache code), never by name alone: drsyms' default demangling drops template
arguments and parameters, so distinct functions can share a name.
"""
import collections
import json
import os
import subprocess
import sys
from urllib.parse import unquote

HERE = os.path.dirname(os.path.abspath(__file__))
PROBE = os.path.join(HERE, "tests", "dladdr_probe")

FIELDS = ["start", "mod", "offs", "sym", "symoff", "count", "ninstr", "flops64",
          "flops32", "flops16", "fp_instrs", "ld_bytes", "st_bytes", "loads", "stores",
          "sme", "xx", "streaming", "other_ops", "ops"]


def parse(path):
    bbs, other = [], collections.defaultdict(list)
    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            kind, _, rest = line.partition(",")
            if kind == "bb":
                parts = rest.split(",", len(FIELDS) - 1)
                if len(parts) != len(FIELDS):
                    continue
                d = dict(zip(FIELDS, parts))
                for k in ("count", "ninstr", "flops64", "flops32", "flops16", "fp_instrs",
                          "ld_bytes", "st_bytes", "loads", "stores", "sme", "xx",
                          "streaming", "other_ops"):
                    d[k] = int(d[k])
                d["offs"] = int(d["offs"], 16)
                d["symoff"] = int(d["symoff"], 16)
                d["start"] = int(d["start"], 16)
                # The client percent-encodes '%', ',' and line breaks in names.
                d["sym"] = unquote(d["sym"]) if "%" in d["sym"] else d["sym"]
                bbs.append(d)
            else:
                other[kind].append(rest)
    return bbs, other


def dladdr_batch(addrs, probe=PROBE):
    out = {}
    addrs = sorted(set(addrs))
    for i in range(0, len(addrs), 1500):
        chunk = ["0x%x" % a for a in addrs[i:i + 1500]]
        res = subprocess.run([probe] + chunk, capture_output=True, text=True)
        for line in res.stdout.splitlines():
            a, _, r = line.partition(" -> ")
            out[int(a, 16)] = r
    return out


_nm_cache = {}


def nm_lookup(path, offs):
    """Nearest preceding text symbol for a module offset, via nm and otool."""
    import bisect
    if path not in _nm_cache:
        syms = []
        try:
            ol = subprocess.run(["otool", "-l", path], capture_output=True, text=True).stdout
            lines = ol.splitlines()
            base = 0
            for i, l in enumerate(lines):
                if l.strip() == "segname __TEXT":
                    base = int(lines[i + 1].split()[1], 16)
                    break
            out = subprocess.run(["nm", "-n", "--defined-only", path], capture_output=True,
                                 text=True).stdout
            for l in out.splitlines():
                p = l.split()
                if len(p) >= 3 and p[1] in ("T", "t"):
                    syms.append((int(p[0], 16) - base, p[2].lstrip("_")))
        except Exception:
            pass
        _nm_cache[path] = (syms, [a for a, _ in syms])
    syms, keys = _nm_cache[path]
    i = bisect.bisect_right(keys, offs) - 1
    if i < 0:
        return "?", 0
    return syms[i][1], offs - syms[i][0]


def resolve(bbs, probe=PROBE):
    """Name each block. Returns one dict per block with
    module (path, or "?"), function (name, "~name" for dladdr, or "?"),
    entry (a key for the function within its module: the symbol's module offset, or its
    address for shared-cache code; None when unresolved), entry_block (the block starts
    the function) and basis ("drsyms", "nm", "dladdr" or None).
    """
    unknown = [b["start"] for b in bbs if b["mod"] == "?" and b["count"] > 0]
    dl = dladdr_batch(unknown, probe) if unknown and os.path.exists(probe) else {}
    names = []
    for b in bbs:
        if b["mod"] != "?":
            fn, symoff, basis = b["sym"], b["symoff"], "drsyms"
            if fn == "?" and os.path.exists(b["mod"]):
                fn, symoff = nm_lookup(b["mod"], b["offs"])
                basis = "nm"
            if fn == "?":
                names.append(dict(module=b["mod"], function="?", entry=None, entry_block=False,
                                  basis=None))
            else:
                names.append(dict(module=b["mod"], function=fn, entry=b["offs"] - symoff,
                                  entry_block=symoff == 0, basis=basis))
            continue
        r = dl.get(b["start"], "?")
        if "`" in r:
            lib, _, s = r.partition("`")
            s, _, off = s.rpartition("+0x")
            offset = int(off, 16) if off else 0
            if s == "?":  # an image but no symbol
                names.append(dict(module=lib, function="?", entry=None, entry_block=False,
                                  basis=None))
            else:
                names.append(dict(module=lib, function="~" + s, entry=b["start"] - offset,
                                  entry_block=offset == 0, basis="dladdr"))
        else:
            names.append(dict(module="?", function="?", entry=None, entry_block=False,
                              basis=None))
    return names


def main():
    args = sys.argv[1:]
    path = args[0]
    funcs = []
    top = 25
    jpath = None
    if "--funcs" in args:
        funcs = args[args.index("--funcs") + 1].split(",")
    if "--top" in args:
        top = int(args[args.index("--top") + 1])
    if "--json" in args:
        jpath = args[args.index("--json") + 1]
    bbs, other = parse(path)
    agg = collections.defaultdict(lambda: collections.Counter())
    ops = collections.defaultdict(collections.Counter)
    for b, name in zip(bbs, resolve(bbs)):
        c = b["count"]
        mod, fn, entry = os.path.basename(name["module"]), name["function"], name["entry_block"]
        # Same name, different entry: keep them apart and say where each starts.
        key = (mod, fn, name["entry"])
        a = agg[key]
        a["bb_records"] += 1
        a["bbs_executed"] += 1 if c > 0 else 0
        a["bb_execs"] += c
        a["instrs"] += c * b["ninstr"]
        a["flops64"] += c * b["flops64"]
        a["flops32"] += c * b["flops32"]
        a["flops16"] += c * b["flops16"]
        a["fp_instrs"] += c * b["fp_instrs"]
        a["ld_bytes"] += c * b["ld_bytes"]
        a["st_bytes"] += c * b["st_bytes"]
        a["sme_instrs"] += c * b["sme"]
        a["xx_instrs"] += c * b["xx"]
        a["streaming_blocks"] += b["streaming"]
        if entry:
            a["entries"] += c
        if b["ops"]:
            for kv in b["ops"].split(";"):
                name, _, n = kv.partition(":")
                if n.isdigit():
                    ops[key][name] += c * int(n)
    total = collections.Counter()
    for a in agg.values():
        total.update(a)
    wraps = {}
    for w in other.get("wrap", []):
        p = w.split(",")
        wraps[p[0]] = int(p[3])
    print("file:", path)
    for s in other.get("summary", []):
        print("summary:", s)
    print("totals: bb_execs=%d instrs=%d flops64=%d flops32=%d ld_bytes=%d st_bytes=%d "
          "sme_instrs=%d xx_instrs=%d" % (total["bb_execs"], total["instrs"], total["flops64"],
                                           total["flops32"], total["ld_bytes"], total["st_bytes"],
                                           total["sme_instrs"], total["xx_instrs"]))
    mods = collections.Counter()
    for (m, f, _), a in agg.items():
        mods[m] += a["instrs"]
    print("instructions by module:")
    for m, n in mods.most_common(12):
        print("  %-40s %14d" % (m, n))
    if wraps:
        print("drwrap entry counts:", ", ".join("%s=%d" % kv for kv in wraps.items()))
    hdr = "%-34s %-26s %9s %9s %11s %13s %12s %12s %12s %12s" % (
        "module", "function", "entries", "bbs_exec", "bb_execs", "instrs", "flops64",
        "flops32", "ld_bytes", "st_bytes")
    print(hdr)
    rows = sorted(agg.items(), key=lambda kv: -kv[1]["instrs"])
    shown = set()
    sel = [kv for kv in rows if kv[0][1].lstrip("~") in funcs] if funcs else []
    for key, a in sel + rows[:top]:
        if key in shown:
            continue
        shown.add(key)
        print("%-34s %-26s %9d %9d %11d %13d %12d %12d %12d %12d" % (
            key[0][:34], key[1][:26], a["entries"], a["bbs_executed"], a["bb_execs"],
            a["instrs"], a["flops64"], a["flops32"], a["ld_bytes"], a["st_bytes"]))
    for key, a in sel:
        top_ops = ", ".join("%s=%d" % kv for kv in ops[key].most_common(8))
        print("  mix %s: %s" % (key[1], top_ops))
    allops = collections.Counter()
    for c in ops.values():
        allops.update(c)
    print("whole-program opcode mix (top 20):",
          ", ".join("%s=%d" % kv for kv in allops.most_common(20)))
    if jpath:
        js = {"file": path, "totals": dict(total), "wraps": wraps,
              "functions": [{"module": k[0], "function": k[1], "entry": k[2], **dict(v),
                             "opcodes": dict(ops[k].most_common(30))}
                            for k, v in rows[:500]]}
        with open(jpath, "w") as f:
            json.dump(js, f, indent=1)


if __name__ == "__main__":
    main()
