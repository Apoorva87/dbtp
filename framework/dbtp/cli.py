# SPDX-License-Identifier: MIT
import argparse
import json
from pathlib import Path

from .analyze import analyze
from .report import report
from .run import TOOLS, collect, specs
from .trace import load

def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")

def inputs(path):
    return load(path / "trace.json"), json.loads((path / "manifest.json").read_text())

def check(trace, manifest):
    identity = manifest.get("identity", {})
    baseline = identity.get("baseline")
    profiled = identity.get("profiled")
    if not baseline or not profiled or any(x != baseline[0] for x in baseline + profiled):
        raise ValueError("Baseline/profiled output identity is absent or differs")
    kernel_totals = [row["launches"] for row in trace.get("aggregates", ())
                     if row["kind"] == "gpu_kernel" and "launches" in row]
    buffer_totals = [row["args"]["launches"] for row in trace["slices"]
                     if row["kind"] == "command_buffer" and "launches" in row.get("args", {})]
    if manifest.get("tool") == "frida" or trace["run"]["tool"] == "frida":
        if kernel_totals and buffer_totals:
            kernels, buffers = sum(kernel_totals), sum(buffer_totals)
            if kernels != buffers:
                raise ValueError(f"GPU launch counts differ: {kernels:,} kernels vs {buffers:,} command buffer launches")
            print(f"GPU launch count closure passed: {kernels:,} = {buffers:,}")
    for event in trace["slices"]:
        args = event.get("args", {})
        if event["kind"] == "command_buffer" and args.get("membership_complete"):
            count = sum(s.get("args", {}).get("command_buffer") == event["id"]
                        for s in trace["slices"] if s["kind"] == "gpu_kernel")
            if count != args.get("launches"):
                raise ValueError(f"Launch count differs for buffer {event['id']}")
    print(f"Schema and output identity passed for {len(trace['slices'])} slices")

def render(path, trace, manifest, *, analysis, html):
    from .metal import ordered_trace, write_graph

    trace, metadata = ordered_trace(path, trace, manifest)
    results = analyze(trace, metadata)
    if analysis:
        write(path / "analysis.json", results)
    if html:
        report(path, results, metadata)
        write_graph(path, metadata)
        print(path / "report" / "index.html")


def main():
    parser = argparse.ArgumentParser(prog="dbtp")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    serve_parser = sub.add_parser("serve")
    serve_parser.add_argument("directory", type=Path)
    serve_parser.add_argument("--port", type=int, default=0,
                              help="Loopback port, 0 selects an available port")
    imported = sub.add_parser("import-metal")
    imported.add_argument("workload")
    imported.add_argument("capture", type=Path)
    imported.add_argument("output", type=Path)
    imported.add_argument("--replay", type=Path)
    imported.add_argument("--metrics", type=Path)
    imported.add_argument("--no-model", action="store_true")
    graph = sub.add_parser("graph")
    graph.add_argument("--model")

    graph.add_argument("--top", choices=("10", "25", "50", "all"), default="25",
                       help="Initially show the N longest replayed launches, or all")
    for path in ("capture", "replay", "output"):
        graph.add_argument(path, type=Path)
    run = sub.add_parser("run")
    run.add_argument("workload")
    run.add_argument("--tool", choices=TOOLS, required=True)
    run.add_argument("--mode")
    for name in ("analyze", "report", "check", "compare"):
        p = sub.add_parser(name)
        p.add_argument("run", type=Path)
        if name == "compare":
            p.add_argument("other", type=Path, nargs="+")
            p.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "serve":
            from .serve import serve
            if not 0 <= args.port <= 65535:
                raise ValueError("--port must be in 0–65535")
            serve(args.directory, args.port)
            return
        if args.action == "graph":
            from .graph import write_capture_report
            write_capture_report(args.capture, args.replay if str(args.replay) != "-" else None,
                                 args.output, top=args.top, pack=args.model)
            return
        if args.action == "import-metal":
            from .metal import import_capture
            import_capture(args.workload, args.capture, args.output, args.replay, args.metrics, args.no_model)
            return
        if args.action == "list":
            for name, spec in specs().items():
                support = "QEMU supported" if "qemu" in spec else (
                    "QEMU unsupported: " + spec.get("qemu_unsupported", "no guest workload configured")
                )
                print(f"{name:18} {spec['description']} · {support}")
            for tool in TOOLS:
                path = Path(__file__).parent / "backends" / f"{tool}.py"
                print(f"{tool:18} {'backend present' if path.exists() else 'backend pending'}")
            return
        if args.action == "run":
            path, trace, manifest = collect(args.workload, args.tool, args.mode)
            write(path / "trace.json", trace)
            check(trace, manifest)
            from .metal import prepare_replay
            prepare_replay(path, manifest)
            write(path / "manifest.json", manifest)
        else:
            path = args.run
            trace, manifest = inputs(path)
        if args.action == "check":
            check(trace, manifest)
        elif args.action == "compare":
            from .compare import compare
            workload = trace["run"]["workload"]
            compare([path, *args.other], specs().get(workload, {}),
                    args.output or path / "report" / "compare.html")
        else:
            render(path, trace, manifest, analysis=args.action in ("run", "analyze"),
                   html=args.action in ("run", "report"))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"dbtp: {error}\n")
