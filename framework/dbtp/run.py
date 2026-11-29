# SPDX-License-Identifier: MIT
import datetime
import importlib
import os
from pathlib import Path
import tomllib

from .trace import validate

ROOT = Path(__file__).resolve().parents[2]
FRAMEWORK = ROOT / "framework"
TOOLS = ("frida", "dynamorio", "qemu")

def specs():
    return {p.stem: tomllib.loads(p.read_text()) for p in sorted((FRAMEWORK / "workloads").glob("*.toml"))}

def collect(workload, tool, mode):
    if workload not in specs():
        raise ValueError(f"Unknown workload: {workload}")
    spec = specs()[workload]
    module_name = f"dbtp.backends.{tool}"
    try:
        backend = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name == module_name:
            raise ValueError(f"{tool} backend is unavailable") from error
        raise
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir = FRAMEWORK / "build" / "runs" / workload / tool / stamp
    (run_dir / "raw").mkdir(parents=True)
    load = os.getloadavg()
    trace, metadata = backend.collect(spec=spec, root=ROOT, run_dir=run_dir, mode=mode or ("metal" if spec.get("gpu") else "cpu"))
    validate(trace)
    if (trace["run"]["workload"], trace["run"]["tool"]) != (workload, tool):
        raise ValueError("Backend returned a different workload or tool")
    return run_dir, trace, {**metadata, "spec": spec, "host_load": load}
