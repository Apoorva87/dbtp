# SPDX-License-Identifier: MIT
"""
Frida backend for dbtp.  Owns frida/; collectors stay in frida/scripts/.

Supported modes:
  gpu   Run the binary under fprof_v2.dylib (FPROF_MODE=metal2).
        Works for server workloads with ready/driver HTTP spec
        and finite workloads with stdout identity.
  cpu   Run the binary under fprof.dylib (FPROF_MODE=stalker).
        Works for finite workloads with stdout identity.
        (Stalker produces call counts; no source-line resolution yet.)
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib.parse import urlparse
from uuid import uuid4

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
    dylib = frida_dir / "build/fprof_v2/fprof_v2.dylib"
    if dylib.exists():
        return dylib
    script = frida_dir / "scripts/build-fprof-v2.sh"
    if not script.exists():
        raise ValueError(f"Build script not found: {script}")
    log = raw / "build-fprof-v2.log"
    result = subprocess.run(["bash", str(script)], capture_output=True, cwd=frida_dir)
    log.write_bytes(result.stdout + result.stderr)
    if result.returncode != 0:
        raise ValueError(f"fprof_v2 build failed; see {log}")
    if not dylib.exists():
        raise ValueError(f"Build succeeded but dylib not found: {dylib}")
    return dylib


def _build_v1(frida_dir: Path, raw: Path) -> Path:
    dylib = frida_dir / "build/fprof/fprof.dylib"
    if dylib.exists():
        return dylib
    raise ValueError(f"fprof.dylib not found at {dylib}; build it with frida/scripts/build-fprof.sh")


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


def _parse_stalker_report(log_path: Path) -> list[dict]:
    """Parse fprof stalker report into a list of function dicts."""
    text = log_path.read_text()
    functions = []
    in_table = False
    headers: list[str] = []
    for line in text.splitlines():
        if line.startswith("function\tcalls\t"):
            headers = line.split("\t")
            in_table = True
            continue
        if in_table and line and not line.startswith("#"):
            parts = line.split("\t")
            if len(parts) >= 2:
                row: dict = {}
                for i, h in enumerate(headers):
                    row[h] = parts[i] if i < len(parts) else ""
                functions.append(row)
        elif in_table and line.startswith("#"):
            in_table = False
    return functions


def _convert_stalker(functions: list[dict]) -> tuple:
    """Convert stalker function list to (tracks, slices, flows, aggregates)."""
    tracks = [{"id": "cpu:main", "kind": "cpu_thread"}]
    slices = []
    aggregates = []
    for i, fn in enumerate(functions):
        name_raw = fn.get("function", "?")
        # Strip "binary!function" prefix to just function name
        name = name_raw.split("!")[-1] if "!" in name_raw else name_raw
        calls = int(fn.get("calls", 0) or 0)
        insns = int(fn.get("insns", 0) or 0)
        flops_dp = int(fn.get("flops_dp", 0) or 0)
        ld_bytes = int(fn.get("ld_bytes", 0) or 0)
        st_bytes = int(fn.get("st_bytes", 0) or 0)
        counters: dict = {}
        counter_source: dict = {}
        if calls > 0:
            counters["calls"] = calls
            counter_source["calls"] = "counted"
        if insns > 0:
            counters["insns"] = insns
            counter_source["insns"] = "counted"
        if flops_dp > 0:
            counters["flops_dp"] = flops_dp
            counter_source["flops_dp"] = "counted"
        if ld_bytes > 0:
            counters["ld_bytes"] = ld_bytes
            counter_source["ld_bytes"] = "counted"
        if st_bytes > 0:
            counters["st_bytes"] = st_bytes
            counter_source["st_bytes"] = "counted"
        slices.append({
            "track": "cpu:main",
            "kind": "cpu_function",
            "name": name,
            "start_ns": None,
            "dur_ns": None,
            "time_source": "none",
            "counters": counters,
            "counter_source": counter_source,
            "args": {"calls": calls},
        })
        aggregates.append({"kind": "cpu_function", "name": name, "calls": calls})
    return tracks, slices, [], aggregates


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
                **({"buffers": k.get("buffers", [])} if capture.get("schema") != "dbtp.capture/2" else {}),
            },
        })

        # Aggregate counters
        total = k["launches"]
        agg = {"kind": "gpu_kernel", "name": k["function"], "launches": total}
        if k.get("source_sha256"):
            agg["source_sha256"] = k["source_sha256"]
        aggregates.append(agg)

    return tracks, slices, flows, aggregates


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
            dylib = _build_v1(frida_dir, raw)
            fprof_log = raw / "stalker.log"

            # Baseline run (no hook)
            baseline_stdout = _run_finite(
                spec=spec, root=root, raw=raw, env=_env_base(spec), label="baseline"
            )

            # Profiled run (stalker)
            env_prof = _env_base(spec)
            env_prof["DYLD_INSERT_LIBRARIES"] = str(dylib)
            env_prof["FPROF_MODE"] = "stalker"
            env_prof["FPROF_OUT"]  = str(fprof_log)
            profiled_stdout = _run_finite(
                spec=spec, root=root, raw=raw, env=env_prof, label="profiled"
            )

            if baseline_stdout != profiled_stdout:
                raise ValueError("stdout identity mismatch: stalker run produced different output")

            functions = _parse_stalker_report(fprof_log)
            tracks, slices, flows, aggregates = _convert_stalker(functions)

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
            "capture_summary": {
                "distinct_kernels": len([k for k in capture.get("kernels", []) if k["launches"] > 0]),
                "total_launches": sum(k["launches"] for k in capture.get("kernels", [])),
                "command_buffers": len(capture.get("command_buffers", [])),
            },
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
        "capture_summary": {
            "distinct_kernels": len([k for k in capture.get("kernels", []) if k["launches"] > 0]),
            "total_launches": sum(k["launches"] for k in capture.get("kernels", [])),
            "source_captured": sum(1 for k in capture.get("kernels", []) if k.get("source_sha256")),
            "command_buffers": len(capture.get("command_buffers", [])),
        },
        "note": (
            "GPU kernel timing uses per-command-buffer GPUStartTime/GPUEndTime "
            "(M4 Max measures per-CB, not per-kernel). Individual kernel slices have "
            "time_source=none; command-buffer slices have time_source=measured. "
            "Kernel source is captured from newLibraryWithSource: at model load time."
        ),
    }
    return trace, metadata
