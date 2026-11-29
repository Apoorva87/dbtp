# SPDX-License-Identifier: MIT
"""
Frida backend for dbtp.  Owns frida/; collectors stay in frida/scripts/.

Supported modes:
  gpu   Run the binary under fprof_v2.dylib (FPROF_MODE=metal2).
        Works for server workloads with ready/driver HTTP spec
        and finite workloads with stdout identity.
  cpu   Run the binary under fprof_v2.dylib (FPROF_MODE=stalker; fprof.c was
        merged into fprof_v2.c on 2026-11-29). The report is read from
        raw/stalker.json (FPROF_JSON, every function); raw/stalker.log keeps
        the human-readable top-40 table. Works for finite workloads with stdout identity. Each
        cpu_function slice carries calls, entries, flops (= flops_dp +
        flops_sp + flops_hp), bytes_read, bytes_written, instructions and
        blocks, all counted. Python workloads (FPROF_PY=1) add one slice per
        CPython function on the cpu:python track. The profiled run also
        writes raw/callpaths.json (dbtp.callpaths/1: FPROF_CALLPATHS, with
        FPROF_CALL_EVENTS = the spec's call_events or 2,000,000 per thread).
        (No source-line resolution for native functions yet.)
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from urllib.parse import urlparse
from uuid import uuid4

from ..callpaths import load_callpaths
from ..trace import SCHEMA, validate

CAPABILITIES = (
    "Metal GPU kernel launches with aggregation",
    "Metal kernel source capture (SHA-256, .metal file)",
    "Buffer sizes per launch slot",
    "GPU start/end time per command buffer",
    "CPU call-site backtrace (symbolized to function+offset)",
    "CPU function call counts (Stalker, cpu mode)",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


LOOPBACK_V4 = ".".join(str(part) for part in (127, 0, 0, 1))

def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _env_base(spec: dict | None = None) -> dict:
    extra = tuple(spec.get("env_strip", [])) if spec else ()
    always = ("HF_", "HUGGING_FACE_", "DYLD_", "TF_", "FPROF_")
    return {k: v for k, v in os.environ.items()
            if not k.startswith(always + extra)}


def _url_path(url_template: str, port: int) -> str:
    url = url_template.replace("{port}", str(port))
    return urlparse(url).path or "/"


def _health(port: int, path: str, timeout: float = 2.0) -> bool:
    try:
        conn = http.client.HTTPConnection(LOOPBACK_V4, port, timeout=timeout)
        conn.request("GET", path)
        status = conn.getresponse().status
        conn.close()
        return status == 200
    except OSError:
        return False


def _post(port: int, body: str, path: str, timeout: float = 90.0):
    conn = http.client.HTTPConnection(LOOPBACK_V4, port, timeout=timeout)
    conn.request("POST", path, body, {"Content-Type": "application/json"})
    r = conn.getresponse()
    data = r.read()
    conn.close()
    return r.status, json.loads(data)


# ---------------------------------------------------------------------------
# Build helpers
# ---------------------------------------------------------------------------

def _build_v2(frida_dir: Path, raw: Path) -> Path:
    """fprof_v2.dylib, the one Frida client (cpu and gpu modes).

    Rebuilt with frida/scripts/build-fprof-v2.sh when the dylib is missing or
    older than fprof_v2.c or the build script, so a run never uses a stale
    client. The build log goes to raw/build-fprof-v2.log."""
    dylib = frida_dir / "build/fprof_v2/fprof_v2.dylib"
    script = frida_dir / "scripts/build-fprof-v2.sh"
    sources = [frida_dir / "scripts/fprof_v2.c", script]
    newest = max((p.stat().st_mtime for p in sources if p.exists()), default=0)
    if dylib.exists() and dylib.stat().st_mtime >= newest:
        return dylib
    if not script.exists():
        raise ValueError(f"{dylib} is missing or older than its source, and the build script "
                         f"{script} does not exist")
    log = raw / "build-fprof-v2.log"
    result = subprocess.run(["sh", str(script)], capture_output=True, cwd=frida_dir)
    log.write_bytes(result.stdout + result.stderr)
    if result.returncode != 0:
        raise ValueError(f"fprof_v2 is older than its source and the rebuild failed; see {log}")
    if not dylib.exists() or dylib.stat().st_mtime < newest:
        raise ValueError(f"Rebuild finished but {dylib} is still missing or stale; see {log}")
    return dylib


# ---------------------------------------------------------------------------
# Server-workload runner (HTTP: HTTP server + multiple requests)
# ---------------------------------------------------------------------------

def _run_server(*, spec: dict, root: Path, raw: Path, env: dict,
                port: int, reps: int, label: str) -> list[dict]:
    """Start the server, run `reps` HTTP requests, terminate, return response list."""
    cwd = (root / spec["cwd"]).resolve()
    cmd_template = spec["command"]
    cmd = [str(cwd / cmd_template[0])] + [
        a.replace("{port}", str(port)) for a in cmd_template[1:]
    ]
    driver = spec["driver"]
    request_path = root / driver["body"]
    request_body = request_path.read_text()

    # Derive URL paths from workload spec (not hardcoded)
    ready_path = _url_path(spec["ready"]["http"], port)
    post_path = _url_path(driver["http_post"], port)

    log_file = raw / f"{label}-server.log"
    with log_file.open("w") as out:
        child = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=out, stderr=out)
        try:
            deadline = time.monotonic() + spec.get("ready", {}).get("timeout_s", 120)
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    raise ValueError(f"Server exited early ({child.returncode}); see {log_file}")
                if _health(port, ready_path):
                    break
                time.sleep(0.2)
            else:
                raise ValueError(f"Server health-check timed out; see {log_file}")

            responses = []
            for i in range(reps):
                code, reply = _post(port, request_body, post_path)
                (raw / f"{label}-{i + 1}.json").write_text(json.dumps(reply) + "\n")
                if code != 200:
                    raise ValueError(f"HTTP {code} on request {i + 1}")
                responses.append(reply)
            return responses
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)
            print(f"frida: {label} server pid={child.pid} reaped, rc={child.returncode}",
                  file=out)


def _extract_identity(responses: list[dict], id_path: str) -> list:
    """Extract the identity value (e.g. token_ids) from each response."""
    parts = id_path.split(".")
    results = []
    for r in responses:
        node = r
        for p in parts:
            node = node[p]
        results.append(node)
    return results


# ---------------------------------------------------------------------------
# Finite workload runner (w1/w6-style: run once, capture stdout)
# ---------------------------------------------------------------------------

def _run_finite(*, spec: dict, root: Path, raw: Path, env: dict, label: str) -> str:
    """Run a finite command, capture stdout, return stdout text."""
    cwd = (root / spec["cwd"]).resolve()
    cmd = spec["command"]
    full_cmd = [str(cwd / cmd[0])] + cmd[1:]
    log_file = raw / f"{label}-process.log"
    with log_file.open("w") as err:
        result = subprocess.run(
            full_cmd, cwd=str(cwd), env=env,
            stdout=subprocess.PIPE, stderr=err, timeout=300
        )
    if result.returncode != 0:
        raise ValueError(f"Process exited {result.returncode}; see {log_file}")
    return result.stdout.decode("utf-8", errors="replace")


def _parse_table(log_path: Path, header_prefix: str) -> list[dict]:
    """Rows of the tab-separated table whose header starts with header_prefix."""
    rows = []
    headers: list[str] | None = None
    for line in log_path.read_text().splitlines():
        if line.startswith(header_prefix):
            headers = line.split("\t")
            continue
        if headers is None:
            continue
        if not line:
            continue
        if line.startswith("#"):
            headers = None
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            rows.append({h: parts[i] if i < len(parts) else "" for i, h in enumerate(headers)})
    return rows


def _parse_stalker_report(log_path: Path) -> list[dict]:
    """Rows of the fprof Stalker function table (one dict per function)."""
    return _parse_table(log_path, "function\tcalls\t")


def _parse_python_report(log_path: Path) -> list[dict]:
    """Rows of the fprof CPython attribution table (FPROF_PY=1); empty if absent."""
    return _parse_table(log_path, "qualname\tfile:line\t")


STALKER_SCHEMA = "fprof.stalker/1"
CALL_EVENTS = 2_000_000   # per thread, unless the workload spec sets call_events


def _callpaths_summary(path: Path) -> dict:
    """Run-metadata summary of the agent's raw/callpaths.json (validated on the way)."""
    cp = load_callpaths(path)
    threads = cp.get("threads", [])
    return {
        "file": f"raw/{path.name}",
        "event_limit": cp.get("event_limit"),
        "threads": len(threads),
        "call_paths": len(cp["nodes"]["parent"]),
        "frames": len(cp.get("frames", [])),
        "events_total": sum(t.get("events_total", 0) for t in threads),
        "capped_threads": sum(1 for t in threads if t.get("capped")),
        "unmatched_returns": sum(t.get("unmatched_returns", 0) for t in threads),
    }


def _read_stalker_json(path: Path) -> tuple[list[dict], list[dict]]:
    """Function and CPython rows of fprof's FPROF_JSON report, in the shape of
    the TSV rows (so _convert_stalker reads either). The TSV parsers above
    stay for runs made before the JSON report existed."""
    report = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if report.get("schema") != STALKER_SCHEMA:
        raise ValueError(f"{path} is not a {STALKER_SCHEMA} report")
    functions = []
    for f in report.get("functions", []):
        row = {k: v for k, v in f.items() if k not in ("module", "name", "mix", "start")}
        row["function"] = f"{f.get('module', '?')}!{f.get('name', '?')}"
        row["mix"] = ",".join(f"{k}={v}" for k, v in (f.get("mix") or {}).items())
        functions.append(row)
    python = []
    for r in (report.get("python") or {}).get("rows", []):
        row = {k: v for k, v in r.items() if k not in ("file", "line")}
        row["file:line"] = f"{r.get('file', '')}:{r.get('line', 0)}"
        python.append(row)
    return functions, python


# Counter name in the trace -> column in the fprof tables. "flops" is the sum of
# the three precisions and is only set when all three columns are present.
_FUNCTION_COLUMNS = {
    "calls": "calls", "entries": "entries",
    "flops_dp": "flops_dp", "flops_sp": "flops_sp", "flops_hp": "flops_hp",
    "bytes_read": "ld_bytes", "bytes_written": "st_bytes",
    "instructions": "insns", "blocks": "block_execs",
}
_PYTHON_COLUMNS = {
    "calls": "calls",
    "flops_dp": "flops_dp", "flops_sp": "flops_sp", "flops_hp": "flops_hp",
    "bytes_read": "ld_bytes", "bytes_written": "st_bytes",
    "instructions": "insns", "blocks": "block_execs",
}
_ARG_COLUMNS = {"tail_calls": "tail_calls", "distinct_blocks": "distinct_blocks",
                "fp_arith_instructions": "fp_arith_insns",
                "sve_sme_instructions": "sve_sme_insns", "fmopa": "fmopa"}


def _counted(row: dict, columns: dict) -> dict:
    counters = {}
    for name, column in columns.items():
        value = row.get(column, "")
        if value != "" and value is not None:
            counters[name] = int(value)
    if all(k in counters for k in ("flops_dp", "flops_sp", "flops_hp")):
        counters["flops"] = counters["flops_dp"] + counters["flops_sp"] + counters["flops_hp"]
    return counters


def _cpu_slice(track: str, name: str, counters: dict, args: dict, source=None) -> dict:
    return {
        "track": track, "kind": "cpu_function", "name": name,
        "start_ns": None, "dur_ns": None, "time_source": "none",
        "counters": counters, "counter_source": dict.fromkeys(counters, "counted"),
        "args": args, "source": source,
    }


def _convert_stalker(functions: list[dict], python: list[dict] | None = None) -> tuple:
    """Convert the Stalker tables to (tracks, slices, flows, aggregates)."""
    tracks = [{"id": "cpu:main", "kind": "cpu_thread", "name": "Stalker (native functions)"}]
    slices, aggregates = [], []
    for fn in functions:
        # "module!function": split once from the left, so names such as
        # "Foo::operator!=(int)" stay whole. Unresolved code is "module!0x<offset>".
        module, _, name = fn.get("function", "?").partition("!")
        if not name:
            module, name = "?", module
        counters = _counted(fn, _FUNCTION_COLUMNS)
        args = {
            "module": module,
            "calls_basis": ("BL/BLR executions whose target is the function start (calls through "
                            "a stub are credited to the stub's target) plus tail calls: taken B, "
                            "B.cond, CBZ/CBNZ, TBZ/TBNZ and BR (any PAC form) to the function start "
                            "from another function (the dbtp.callpaths/1 rule)"),
            "entries_basis": "executions of the block at the function start (any way in)",
            **{key: int(fn[col]) for key, col in _ARG_COLUMNS.items() if fn.get(col, "") not in ("", None)},
        }
        if "calls" in counters:
            args["calls"] = counters["calls"]
        if fn.get("mix"):
            args["mix"] = fn["mix"].rstrip(",")
        slices.append(_cpu_slice("cpu:main", name, counters, args))
        aggregates.append({"kind": "cpu_function", "name": name, "module": module,
                           "calls": counters.get("calls"), "count": counters.get("calls"),
                           "counters": counters})
    if python:
        tracks.append({"id": "cpu:python", "kind": "cpu_thread",
                       "name": "CPython frames (work attributed to the running Python function)"})
        names = [r.get("qualname", "?") for r in python]
        for r in python:
            qualname = r.get("qualname", "?")
            file, _, line = r.get("file:line", "").rpartition(":")
            line_no = int(line) if line.isdigit() else 0
            name = f"py:{qualname}"
            if names.count(qualname) > 1:
                name += f" ({Path(file).name or file}:{line_no})"
            source = None
            if file and Path(file).is_absolute() and Path(file).is_file() and line_no > 0:
                source = {"file": file, "line": line_no}
            counters = _counted(r, _PYTHON_COLUMNS)
            args = {"language": "python", "qualname": qualname, "file": file, "line": line_no,
                    "calls_basis": "observed CPython frame pushes",
                    "attribution": "every instruction runs under the innermost Python frame of its "
                                   "thread; the same instructions are also in the native table"}
            if "calls" in counters:
                args["calls"] = counters["calls"]
            slices.append(_cpu_slice("cpu:python", name, counters, args, source))
            aggregates.append({"kind": "cpu_function", "name": name, "language": "python",
                               "calls": counters.get("calls"), "count": counters.get("calls"),
                               "counters": counters})
    return tracks, slices, [], aggregates


def _is_python(spec: dict) -> bool:
    frida_spec = spec.get("frida", {})
    if "python" in frida_spec:
        return bool(frida_spec["python"])
    command = spec.get("command") or [""]
    return re.fullmatch(r"python[0-9.]*", Path(command[0]).name) is not None


# ---------------------------------------------------------------------------
# Trace conversion: fprof_v2 JSON capture → dbtp.trace/1
# ---------------------------------------------------------------------------

def _ns_from_s(seconds: float | None) -> int | None:
    return None if seconds is None else int(seconds * 1e9)


def _read_capture(path, workload, run_id):
    try:
        capture = json.loads(path.read_text())
    except (FileNotFoundError, IsADirectoryError) as error:
        raise ValueError(
            f"fprof_v2 did not write capture JSON to {path}. See {path.with_name('fprof.log')}."
        ) from error
    if capture.get("schema") == "dbtp.capture/2":
        if capture.get("run_id") != run_id:
            raise ValueError(f"Metal capture run ID differs from the requested launch: {path}")
        if capture.get("workload") != workload:
            raise ValueError(f"Metal capture workload differs from the requested launch: {path}")
    return capture


def _convert_capture(capture: dict, source_dir: Path | None, root: Path) -> tuple:
    """Convert the metal-v2 JSON capture to (tracks, slices, flows, aggregates)."""
    tracks = [
        {"id": "cpu:launch", "kind": "cpu_thread"},
        {"id": "gpu:q0",     "kind": "gpu_queue"},
    ]
    slices = []
    flows = []
    aggregates = []

    # Build a command-buffer sequence map for placement
    cbs = capture.get("command_buffers", [])
    cb_by_seq: dict[int, dict] = {c["seq"]: c for c in cbs}

    # Emit command-buffer slices
    cb_slice_id: dict[int, int] = {}
    slice_counter = 0
    for cb in sorted(cbs, key=lambda c: c["seq"]):
        t0 = _ns_from_s(cb.get("gpu_start_s"))
        t1 = _ns_from_s(cb.get("gpu_end_s"))
        dur = (t1 - t0) if (t0 is not None and t1 is not None) else None
        sid = slice_counter; slice_counter += 1
        cb_slice_id[cb["seq"]] = sid
        slices.append({
            "track": "gpu:q0",
            "kind": "command_buffer",
            "name": f"CB {cb['seq']}",
            "start_ns": t0,
            "dur_ns": dur,
            "time_source": "measured" if t0 is not None else "none",
            "args": {"launches": cb["launches"]},
        })

    # Emit kernel slices (aggregate, estimated placement within command buffers)
    kernels = capture.get("kernels", [])
    for ki, k in enumerate(kernels):
        if not k["launches"]:
            continue

        # Find source file
        src_field = None
        src_file = k.get("source_file")
        if src_file and source_dir:
            full = source_dir / src_file
            if full.exists():
                src_field = {"file": str(full.resolve()), "line": 1}

        # Aggregate slice (no per-command-buffer breakdown yet)
        sid = slice_counter; slice_counter += 1
        # capture/2 buffer aggregates carry raw contents of small buffers
        # (small_hex); keep the extents, not the data.
        buffers = [{key: value for key, value in b.items() if key != "small_hex"}
                   for b in k.get("buffers", [])]
        # Each call site is one distinct CPU backtrace. "id" matches the
        # "call_site" field of this kernel's sequence[] dispatch records;
        # captures written before the id existed give None.
        call_sites = [{"id": c.get("id"), "count": c.get("count", 0), "frames": c.get("frames", [])}
                      for c in k.get("call_sites", [])]
        slices.append({
            "track": "gpu:q0",
            "kind": "gpu_kernel",
            "name": k["function"],
            "start_ns": None,
            "dur_ns": None,
            "time_source": "none",
            "source": src_field,
            "args": {
                "launches": k["launches"],
                "shapes": k.get("shapes", []),
                "buffers": buffers,
                "call_sites": call_sites,
                **({"pipeline_id": k["pipeline_id"]} if k.get("pipeline_id") else {}),
            },
        })

        # Aggregate counters
        total = k["launches"]
        agg = {"kind": "gpu_kernel", "name": k["function"], "launches": total}
        if k.get("source_sha256"):
            agg["source_sha256"] = k["source_sha256"]
        aggregates.append(agg)

    return tracks, slices, flows, aggregates


def _capture_metadata(capture: dict) -> dict:
    """Run-metadata fields for a Metal capture (kept, not dropped, by collect)."""
    kernels = capture.get("kernels", [])
    dispatches = [r for r in capture.get("sequence", ()) if r.get("kind", "dispatch") == "dispatch"]
    summary = {
        "distinct_kernels": len([k for k in kernels if k["launches"] > 0]),
        "total_launches": sum(k["launches"] for k in kernels),
        "source_captured": sum(1 for k in kernels if k.get("source_sha256")),
        "command_buffers": len(capture.get("command_buffers", [])),
        "dispatch_records": len(dispatches),
        "dispatch_records_with_call_site": sum(1 for r in dispatches if r.get("call_site")),
        "indirect_dispatch_records": sum(1 for r in dispatches if r.get("dispatch_kind") == "indirect"),
    }
    for key in ("cb_membership", "dispatches_without_encoder_owner", "sequence_uncommitted_dropped"):
        if key in capture:
            summary[key] = capture[key]
    return {
        "capture_incomplete": bool(capture.get("incomplete")),
        "unhooked_calls": capture.get("unhooked_calls", {}),
        "capture_summary": summary,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def collect(*, spec: dict, root: Path, run_dir: Path, mode: str):
    # Accept "metal" as an alias for "gpu" (run.py defaults to spec.gpu value)
    if mode in {"metal", "gpu"}:
        mode = "gpu"
    if mode not in {"gpu", "cpu"}:
        raise ValueError(f"Frida mode must be gpu/metal or cpu, got {mode!r}")

    frida_dir = root / "frida"
    raw = run_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    is_server = "ready" in spec and "driver" in spec
    workload_name = spec.get("name", "unknown")

    # ---- Finite workload path (w1/w6 style) ----
    if not is_server:
        if mode == "cpu":
            dylib = _build_v2(frida_dir, raw)
            fprof_log = raw / "stalker.log"     # human-readable summary (top 40)
            fprof_json = raw / "stalker.json"   # every function and counter
            callpaths = raw / "callpaths.json"  # call tree and calls/returns

            # Baseline run (no hook)
            baseline_stdout = _run_finite(
                spec=spec, root=root, raw=raw, env=_env_base(spec), label="baseline"
            )

            # Profiled run (stalker)
            python = _is_python(spec)
            env_prof = _env_base(spec)
            env_prof["DYLD_INSERT_LIBRARIES"] = str(dylib)
            env_prof["FPROF_MODE"] = "stalker"
            env_prof["FPROF_OUT"]  = str(fprof_log)
            env_prof["FPROF_JSON"] = str(fprof_json)
            env_prof["FPROF_CALLPATHS"] = str(callpaths)
            env_prof["FPROF_CALL_EVENTS"] = str(int(spec.get("call_events", CALL_EVENTS)))
            if python:
                env_prof["FPROF_PY"] = "1"      # CPython frame attribution table
            profiled_stdout = _run_finite(
                spec=spec, root=root, raw=raw, env=env_prof, label="profiled"
            )

            if baseline_stdout != profiled_stdout:
                raise ValueError("stdout identity mismatch: stalker run produced different output")

            if not fprof_json.is_file():
                raise ValueError(f"fprof wrote no {fprof_json.name}; see {fprof_log}")
            functions, python_rows = _read_stalker_json(fprof_json)
            if not functions:
                raise ValueError(f"fprof reported no functions; see {fprof_json} and {fprof_log}")
            if python and not python_rows:
                raise ValueError(f"FPROF_PY=1 but fprof reported no Python rows; see {fprof_json}")
            if not callpaths.is_file():
                raise ValueError(f"fprof wrote no {callpaths.name}; see {fprof_log}")
            callpaths_summary = _callpaths_summary(callpaths)
            tracks, slices, flows, aggregates = _convert_stalker(functions, python_rows)

            trace = validate({
                "schema": SCHEMA,
                "run": {"workload": workload_name, "tool": "frida", "manifest": "manifest.json"},
                "tracks": tracks,
                "slices": [{"id": i, **s} for i, s in enumerate(slices)],
                "flows": flows,
                "aggregates": aggregates,
            })
            metadata = {
                "mode": mode,
                "dylib_sha256": _sha256(dylib),
                "fprof_env": {k: v for k, v in env_prof.items() if k.startswith("FPROF_")},
                "python_attribution": bool(python_rows),
                "functions_listed": len(functions),
                "stalker_report": "raw/stalker.json",
                "callpaths": callpaths_summary,
                "identity": {
                    "baseline": [baseline_stdout],
                    "profiled": [profiled_stdout],
                },
            }
            return trace, metadata

        # GPU finite (finite example)
        dylib = _build_v2(frida_dir, raw)
        capture_json = raw / "capture.json"

        baseline_stdout = _run_finite(
            spec=spec, root=root, raw=raw, env=_env_base(spec), label="baseline"
        )

        env_prof = _env_base(spec)
        env_prof["DYLD_INSERT_LIBRARIES"] = str(dylib)
        env_prof["FPROF_MODE"]       = "metal2"
        env_prof["FPROF_OUT"]        = str(raw / "fprof.log")
        env_prof["FPROF_CAPTURE_JSON"] = str(capture_json)
        env_prof["FPROF_RUN_ID"]     = uuid4().hex
        env_prof["FPROF_SEQUENCE_ROUNDS"] = str(spec.get("metal_sequence_rounds", 4))
        env_prof["FPROF_WORKLOAD"]   = workload_name
        profiled_stdout = _run_finite(
            spec=spec, root=root, raw=raw, env=env_prof, label="profiled"
        )

        if baseline_stdout != profiled_stdout:
            raise ValueError("stdout identity mismatch: metal2 run produced different output")

        capture = _read_capture(capture_json, workload_name, env_prof["FPROF_RUN_ID"])
        tracks, slices, flows, aggregates = _convert_capture(capture, raw, root)

        trace = validate({
            "schema": SCHEMA,
            "run": {"workload": workload_name, "tool": "frida", "manifest": "manifest.json"},
            "tracks": tracks,
            "slices": [{"id": i, **s} for i, s in enumerate(slices)],
            "flows": flows,
            "aggregates": aggregates,
        })
        metadata = {
            "mode": mode,
            "capture_run_id": capture.get("run_id"),
            "dylib_sha256": _sha256(dylib),
            "binary_sha256": capture.get("binary_sha256", ""),
            "identity": {
                "baseline": [baseline_stdout],
                "profiled": [profiled_stdout],
            },
            **_capture_metadata(capture),
        }
        return trace, metadata

    # ---- Server workload path (HTTP server) ----
    dylib = _build_v2(frida_dir, raw)
    port = 18789
    reps = spec.get("driver", {}).get("reps", 5)
    id_path = spec["identity"]["json_path"]

    # Baseline run (no hook)
    env_base = _env_base(spec)
    env_base["TF_LANE_TRACE"] = str(raw / "baseline-lanes.jsonl")
    baseline_responses = _run_server(
        spec=spec, root=root, raw=raw, env=env_base,
        port=port, reps=reps, label="baseline"
    )
    baseline_ids = _extract_identity(baseline_responses, id_path)

    # Profiled run (metal2 hook)
    capture_json = run_dir / "raw" / "capture.json"
    env_prof = _env_base(spec)
    env_prof["TF_LANE_TRACE"]    = str(raw / "profiled-lanes.jsonl")
    env_prof["DYLD_INSERT_LIBRARIES"] = str(dylib)
    env_prof["FPROF_MODE"]       = "metal2"
    env_prof["FPROF_OUT"]        = str(raw / "fprof.log")
    env_prof["FPROF_CAPTURE_JSON"] = str(capture_json)
    env_prof["FPROF_RUN_ID"]     = uuid4().hex
    env_prof["FPROF_WORKLOAD"]   = workload_name
    env_prof["FPROF_SEQUENCE_ROUNDS"] = str(spec.get("metal_sequence_rounds", 4))
    profiled_responses = _run_server(
        spec=spec, root=root, raw=raw, env=env_prof,
        port=port, reps=reps, label="profiled"
    )
    profiled_ids = _extract_identity(profiled_responses, id_path)

    # Verify identity
    for i, (b, p) in enumerate(zip(baseline_ids, profiled_ids)):
        if b != p:
            raise ValueError(f"Token mismatch on request {i + 1}")

    # Load capture
    capture = _read_capture(capture_json, workload_name, env_prof["FPROF_RUN_ID"])

    # Kernel source dir is adjacent to capture.json
    source_dir = capture_json.parent

    # Convert to trace
    tracks, slices, flows, aggregates = _convert_capture(capture, source_dir, root)

    trace = validate({
        "schema": SCHEMA,
        "run": {"workload": workload_name, "tool": "frida", "manifest": "manifest.json"},
        "tracks": tracks,
        "slices": [{"id": i, **s} for i, s in enumerate(slices)],
        "flows": flows,
        "aggregates": aggregates,
    })

    metadata = {
        "commands": {
            "dylib": str(dylib),
            "fprof_mode": "metal2",
            "capture_json": str(capture_json),
        },
        "version": _sha256(dylib),
        "mode": mode,
        "capture_run_id": capture.get("run_id"),
        "binary_sha256": capture.get("binary_sha256", ""),
        "dylib_sha256": _sha256(dylib),
        "identity": {
            "baseline": baseline_ids,
            "profiled": profiled_ids,
        },
        **_capture_metadata(capture),
        "note": (
            "GPU kernel timing uses per-command-buffer GPUStartTime/GPUEndTime "
            "(M4 Max measures per-CB, not per-kernel). Individual kernel slices have "
            "time_source=none; command-buffer slices have time_source=measured. "
            "Kernel source is captured from newLibraryWithSource: at model load time."
        ),
    }
    return trace, metadata
