# SPDX-License-Identifier: MIT
"""Validator for dbtp.trace/1. Unknown extension keys are preserved."""
import json
from math import isfinite
from pathlib import Path

SCHEMA = "dbtp.trace/1"
COUNTER_SOURCES = {"measured", "counted", "modeled", "bound"}
TIME_SOURCES = {"measured", "replayed", "estimated_placement", "none"}
KINDS = {"gpu_kernel", "command_buffer", "cpu_function", "phase"}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def load(path):
    return validate(json.loads(Path(path).read_text(), parse_constant=invalid_constant))

def invalid_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")

def validate(trace):
    require(isinstance(trace, dict) and trace.get("schema") == SCHEMA, f"Expected {SCHEMA}")
    run = trace.get("run")
    require(isinstance(run, dict) and all(isinstance(run.get(k), str) and run[k]
            for k in ("workload", "tool", "manifest")), "Invalid run metadata")
    for field in ("tracks", "slices", "flows", "aggregates"):
        require(isinstance(trace.get(field), list) and all(isinstance(x, dict) for x in trace[field]),
                f"Expected object array: {field}")
    tracks = set()
    for track in trace["tracks"]:
        key = track.get("id")
        require(isinstance(key, str) and key and key not in tracks, "Invalid or repeated track id")
        require(track.get("kind") in ("cpu_thread", "gpu_queue"), f"Invalid track kind: {key}")
        tracks.add(key)
    ids = set()
    for event in trace["slices"]:
        key = event.get("id")
        require(type(key) is int and key >= 0 and key not in ids, "Invalid or repeated slice id")
        ids.add(key)
        require(event.get("track") in tracks and event.get("kind") in KINDS and
                isinstance(event.get("name"), str), f"Invalid slice identity: {key}")
        timing = event.get("time_source")
        require(timing in TIME_SOURCES, f"Invalid time source: {key}")
        for field in ("start_ns", "dur_ns"):
            value = event.get(field)
            require((value is None and timing == "none") or (type(value) is int and value >= 0),
                    f"Invalid {field}: {key}")
        counters, provenance = event.get("counters", {}), event.get("counter_source", {})
        require(isinstance(counters, dict) and isinstance(provenance, dict), f"Invalid counters: {key}")
        for name, value in counters.items():
            if value is not None:
                require(type(value) in (int, float) and isfinite(value) and value >= 0 and
                        provenance.get(name) in COUNTER_SOURCES, f"Invalid counter {name}: {key}")
        for field in ("source", "call_site"):
            location = event.get(field)
            if location is not None:
                require(isinstance(location, dict) and Path(location.get("file", "")).is_absolute()
                        and type(location.get("line")) is int and location["line"] > 0,
                        f"Invalid {field}: {key}")
        require(isinstance(event.get("args", {}), dict), f"Invalid arguments: {key}")
    for flow in trace["flows"]:
        require(flow.get("from") in ids and flow.get("to") in ids and isinstance(flow.get("kind"), str),
                "Invalid flow endpoint or kind")
    return trace
