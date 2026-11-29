# SPDX-License-Identifier: MIT
"""Recover declared Metal arguments without executing captured kernels."""
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .replay import build_native, digest_file, pipeline_spec

RESOURCE_TYPES = {"buffers": (0, "buffer"), "constants": (0, "buffer"),
                  "textures": (2, "texture"), "samplers": (3, "sampler"),
                  "threadgroup_memory": (1, "threadgroup_memory")}


def pipeline_arguments(capture, sources, directory):
    specs, errors = {}, {}
    digest = cache(digest_file)
    for kernel in capture["kernels"]:
        key = kernel.get("pipeline_id")
        if not key or key in errors:
            continue
        try:
            spec = pipeline_spec(kernel, sources, digest)
            if key in specs and specs[key] != spec:
                raise ValueError("pipeline ID refers to different functions")
            specs[key] = spec
        except (OSError, ValueError) as error:
            specs.pop(key, None)
            errors[key] = {"error": str(error)}
    if not specs:
        return errors

    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as scratch, (directory / "reflection.log").open("w") as log:
        executable, request, response = (Path(scratch) / name for name in ("reflect", "cases.json", "result.json"))
        request.write_text(json.dumps([specs[key] for key in sorted(specs)], sort_keys=True))
        build_native(executable, log)
        subprocess.run([str(executable.resolve()), "--reflect", str(request), str(response)],
                       check=True, timeout=120, stdout=log, stderr=log)
        return errors | json.loads(response.read_text())


def keep_declared(record, arguments):
    filtered = {}
    for name, kinds in RESOURCE_TYPES.items():
        if name in record:
            matching = {arg["index"] for arg in arguments or () if arg["type"] in kinds}
            filtered[name] = [slot for slot in record[name] if slot["index"] in matching]
    return {**record, **filtered}


def capture_incomplete(capture):
    return bool(capture.get("incomplete") or any((capture.get("unhooked_calls") or {}).values()))


def apply_reflection(capture, reflection):
    """Keep dispatch order and geometry, even when a binding list is unavailable."""
    kernels, by_pipeline = [], {}
    incomplete = capture_incomplete(capture)
    for kernel in capture["kernels"]:
        key = kernel.get("pipeline_id")
        result = reflection.get(key, {})
        arguments = None if incomplete else result.get("arguments")
        by_pipeline[key] = arguments
        kernels.append({**keep_declared(kernel, arguments), "arguments": arguments})

    sequence = []
    for record in capture.get("sequence", ()):
        if record.get("kind", "dispatch") != "dispatch":
            sequence.append(record)
            continue
        declared = by_pipeline.get(record.get("pipeline_id")) if record.get("pipeline_id") else None
        sequence.append({**keep_declared(record, declared), "bindings_available": declared is not None})
    return {**capture, "kernels": kernels, "sequence": sequence}


def reflected_capture(path, directory):
    raw = path.read_bytes()
    capture = json.loads(raw)
    if capture.get("schema") != "dbtp.capture/2" or not capture.get("sequence"):
        return capture
    if capture_incomplete(capture):
        return apply_reflection(capture, {})

    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / "reflection.json"
    module = Path(__file__)
    identity = {
        "capture_sha256": sha256(raw).hexdigest(),
        "worker_sha256": digest_file(module.with_name("replay.m")),
        "pipeline_reader_sha256": digest_file(module.with_name("replay.py")),
        "reflection_reader_sha256": digest_file(module),
    }
    saved = json.loads(receipt.read_text()) if receipt.is_file() else {}
    if any(saved.get(key) != value for key, value in identity.items()):
        try:
            result = pipeline_arguments(capture, path.parent, directory)
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError(f"Offline Metal reflection failed, see {directory / 'reflection.log'}") from error
        saved = {**identity, "pipelines": result}
        with TemporaryDirectory(dir=directory) as scratch:
            temporary = Path(scratch) / receipt.name
            temporary.write_text(json.dumps(saved, sort_keys=True, indent=2) + "\n")
            temporary.replace(receipt)
    return apply_reflection(capture, saved["pipelines"])
