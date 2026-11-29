# SPDX-License-Identifier: MIT
"""Workload-selected model packs. The core accepts captures without a pack."""
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from os.path import commonprefix
import re
import tomllib

PACKS = Path(__file__).resolve().parents[2] / "models"
CALIBRATIONS = PACKS.parent / "calibrations"


@dataclass(frozen=True)
class Model:
    data: dict
    cost: object = None
    write_extent: object = None


@lru_cache
def load_model(name):
    if name is None:
        return Model({})
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Expected a model pack name")
    config = tomllib.loads((PACKS / f"{name}.toml").read_text())
    path = PACKS / f"{name}_cost.py"
    if not path.is_file():
        return Model(config)
    spec = spec_from_file_location(f"dbtp_model_{name}", path)
    cost = module_from_spec(spec)
    spec.loader.exec_module(cost)
    return Model(config, cost.estimate, getattr(cost, "write_extent", None))


@lru_cache
def load_calibration(name):
    if name is None:
        return {}
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Expected a calibration record name")
    return tomllib.loads((CALIBRATIONS / f"{name}.toml").read_text())


def calibration_for(pack, spec=None):
    from ..run import specs

    spec = spec or {}
    if "calibration" in spec:
        return load_calibration(spec["calibration"])
    workload = load_model(pack).data.get("workload")
    if workload:
        return load_calibration(specs().get(workload, {}).get("calibration"))
    return {}


def alias_model(alias):
    for candidate in sorted(PACKS.glob("*.toml")):
        data = tomllib.loads(candidate.read_text())
        if alias.rsplit(".", 1)[-1] in data.get("aliases", ()):
            return candidate.stem, data["workload"]
    raise ValueError(f"No model pack registered for {alias}")


def shared_kernel_prefix(names):
    names = sorted(set(name.removeprefix("custom_kernel_") for name in names))
    if len(names) < 2:
        return ""
    prefix = commonprefix(names).rpartition("_")[0]
    return prefix + "_" if prefix else ""


def short_name(name, model=None, shared_prefix=""):
    if name == "<unresolved>":
        return "unresolved addresses"
    for prefix in (model.data.get("prefixes", ()) if model else ()):
        if name.startswith(prefix):
            name = name.removeprefix(prefix)
            break
    name = name.removeprefix("custom_kernel_").removeprefix(shared_prefix)
    name = re.split(r"\s*[<(]|_(?:bfloat16|float16|float32|floatc|float|half|int32|uint32|int|uint)(?:_|$)",
                    name, maxsplit=1)[0].rstrip("_")
    name = re.sub(r"^(.+?)_(\d+)_(\d+)$", r"\1 \2×\3", name)
    return name if len(name) <= 32 else f"{name[:21]}…{name[-10:]}"


@lru_cache
def measured_work(pack, name, grid, phase):
    model = load_model(pack)
    if model.cost is None:
        return {}, {}
    estimate = model.cost(name, grid, {"function": name, "phase": None if phase in (None, "unknown") else phase})
    if estimate is None:
        return {}, {}
    flops, read, written, basis = estimate
    return dict(flops=flops, bytes_read=read, bytes_written=written), dict(model_basis=basis)
