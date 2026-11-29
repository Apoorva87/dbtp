# SPDX-License-Identifier: MIT
"""Prepare zero-data Metal replays from captured geometry and arguments."""
from collections import Counter
from contextlib import contextmanager
from fcntl import LOCK_EX, flock
from functools import cache
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile


def case_key(case):
    constants = [(i, binding["hex"]) for i, binding in enumerate(case["buffers"])
                 if binding and "hex" in binding]
    payload = [case.get("pipeline_id") or case["name"], case["dispatch_kind"], case["grid"], case["group"],
               case.get("function_constants", []), constants]
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@contextmanager
def replay_guard(ledger, pending):
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.with_suffix(".lock").open("a") as lock:
        flock(lock, LOCK_EX)
        skips = json.loads(ledger.read_text()) if ledger.exists() else {}
        original = dict(skips)
        if pending.exists():
            skips.setdefault(pending.read_text().strip(), "interrupted replay with a command buffer in flight")
        try:
            yield skips
        finally:
            if skips != original:
                with NamedTemporaryFile(mode="w", dir=ledger.parent, delete=False) as output:
                    json.dump(skips, output, sort_keys=True, indent=2)
                    output.write("\n")
                Path(output.name).replace(ledger)
            if pending.exists() and pending.read_text().strip() in skips:
                pending.unlink()


def digest_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def validate_binding_sizes(slots, arguments):
    for argument in arguments:
        if argument.get("type") not in ("buffer", 0):
            raise ValueError("reflected resource is not a supported buffer")
        slot = slots.get(argument["index"])
        if slot is None:
            raise ValueError("reflected argument has no captured binding")
        if "hex" in slot:
            if argument.get("access") not in ("read", "read_only", "readOnly", 0):
                raise ValueError("writable or unknown reflected argument is bound to inline bytes")
            size = len(slot["hex"]) // 2
        else:
            size = slot["bytes"] - slot["offset"]
        if size < argument["size"]:
            raise ValueError("binding is shorter than the reflected argument size")


def pipeline_spec(kernel, sources, hash_path=digest_file):
    name = kernel["function"]
    file, digest = kernel.get("source_file"), kernel.get("source_sha256")
    target = {}
    if file and digest:
        source = (sources / file).resolve()
        if not source.is_relative_to(sources.resolve()) or not source.is_file():
            raise ValueError("captured source unavailable")
        if hash_path(source) != digest:
            raise ValueError("captured source hash mismatch")
        target["source"] = str(source)
    else:
        library, digest = kernel.get("library_path"), kernel.get("library_sha256")
        if not library or not digest:
            raise ValueError("pipeline has no captured source or verified library")
        file = (sources / library).resolve()
        if not file.is_file() or file.suffix != ".metallib":
            raise ValueError("captured Metal library unavailable")
        if hash_path(file) != digest:
            raise ValueError("captured Metal library hash mismatch")
        target["library"] = str(file)
    captured_constants = kernel.get("function_constants")
    if captured_constants is not None and not isinstance(captured_constants, list):
        raise ValueError("Metal function constant payloads must be a list")
    constants = []
    for value in captured_constants or ():
        if not isinstance(value, dict) or type(value.get("type")) is not int:
            raise ValueError("invalid Metal function constant type")
        if not isinstance(value.get("hex"), str):
            raise ValueError("Metal function constant payload unavailable")
        encoded = bytes.fromhex(value["hex"])
        index, name_key = value.get("index"), value.get("name")
        if not encoded or len(encoded) > 64 or not (
            type(index) is int and index >= 0 or isinstance(name_key, str) and name_key
        ):
            raise ValueError("invalid Metal function constant")
        slot = {"index": index} if type(index) is int else {"name": name_key}
        constants.append(dict(**slot, type=value["type"], hex=encoded.hex()))
    if captured_constants is not None:
        target["function_constants"] = sorted(constants, key=lambda value: (value.get("index", -1), value.get("name", "")))
    if kernel.get("pipeline_id"):
        target["pipeline_id"] = kernel["pipeline_id"]
    return dict(**target, name=name)


def build_native(executable, log):
    native = Path(__file__).with_suffix(".m")
    subprocess.run(["/usr/bin/xcrun", "clang", "-O2", "-fobjc-arc", "-framework", "Foundation",
                    "-framework", "Metal", str(native), "-o", str(executable)],
                   check=True, timeout=60, stdout=log, stderr=log)


def recipe(record, kernel, sources, hash_path=digest_file, *, allow_ambiguous=False, require_reflection=False):
    target = pipeline_spec(kernel, sources, hash_path)
    shapes = kernel.get("shapes", ())
    shape = record if "grid" in record and "group" in record else shapes[0] if len(shapes) == 1 else {}
    dispatch = shape.get("dispatch_kind", shape.get("kind"))
    if dispatch not in {"threads", "threadgroups"} or not all(
        len(shape.get(field, ())) == 3 and all(type(n) is int and n > 0 for n in shape[field])
        for field in ("grid", "group")
    ):
        raise ValueError("dispatch geometry missing, ambiguous or indirect")
    if any(record.get(field) for field in ("textures", "samplers", "threadgroup_memory")):
        raise ValueError("additional Metal resources are required")
    slots, allocations = {}, {}
    for buffer in record.get("buffers", ()):
        size, offset = buffer.get("buffer_length", buffer.get("length")), buffer.get("offset")
        if not isinstance(size, int) or not isinstance(offset, int) or not 0 <= offset < size:
            raise ValueError("invalid buffer extent")
        allocation = allocations.setdefault((buffer["id"], size), str(len(allocations)))
        binding = dict(bytes=size, offset=offset, allocation=allocation)
        if "small_hex" in buffer:
            data = bytes.fromhex(buffer["small_hex"])
            if len(data) != size or size > 256:
                raise ValueError("invalid small buffer payload")
            binding["small_hex"] = data.hex()
        slots[buffer["index"]] = binding
    for constant in record.get("constants", ()):
        if "hex" not in constant:
            raise ValueError("inline constant payload unavailable")
        data = bytes.fromhex(constant["hex"])
        if not data or len(data) != constant["length"] or len(data) > 4096:
            raise ValueError("invalid inline constant payload")
        if constant["index"] in slots and not allow_ambiguous:
            raise ValueError("capture lists both a buffer and inline bytes at one argument")
        slots[constant["index"]] = {"hex": data.hex()}
    if any(type(index) is not int or not 0 <= index <= 30 for index in slots):
        raise ValueError("buffer index outside the Metal range")
    arguments = kernel.get("arguments")
    if arguments is None and require_reflection:
        raise ValueError("pipeline reflection is unavailable")
    if arguments is not None:
        validate_binding_sizes(slots, arguments)
    bindings = [slots.get(index) for index in range(max(slots, default=-1) + 1)]
    return dict(**target, grid=shape["grid"], group=shape["group"],
                dispatch_kind=dispatch, buffers=bindings)


def replay_capture(capture_path, directory, ledger, *, capture=None):
    """Serialize GPU replay across runs and retain failed command-buffer identities."""
    seed = Path(__file__).resolve().parents[2] / "replay-skips.json"
    known = json.loads(seed.read_text()) if seed.exists() else {}
    pending = ledger.with_suffix(".active").resolve()
    if capture is None:
        from .reflection import reflected_capture

        capture = reflected_capture(capture_path, directory / "reflection")
    with replay_guard(ledger, pending) as skips:
        return _replay_capture(capture_path, capture, directory, skips, known, pending)


def _replay_capture(capture_path, capture, directory, skips, known, pending):
    from ..graph import WITHDRAWN, ambiguous_capture

    withdraw = ambiguous_capture(capture)
    kernels = {k.get("pipeline_id") or k["function"]: k for k in capture["kernels"]}
    unique, cases, indexes, untimed = {}, [], {}, {}
    omissions = Counter()
    digest = cache(digest_file)
    for index, record in enumerate(capture.get("sequence", ())):
        if record.get("kind", "dispatch") != "dispatch":
            continue
        kernel = kernels.get(record.get("pipeline_id") or record.get("pipeline"))
        if not kernel:
            omissions["pipeline name unavailable"] += 1
            continue
        try:
            case = recipe(record, kernel, capture_path.parent, digest, allow_ambiguous=True,
                          require_reflection=capture.get("schema") == "dbtp.capture/2")
        except (ValueError, OSError) as error:
            omissions[str(error)] += 1
            continue
        failure_key = case_key(case)
        if failure_key in skips or failure_key in known:
            reason = skips.get(failure_key) or known[failure_key]
            status = "untimed: replay error" if reason.startswith("setup:") else "untimed: replay hang"
            omissions[status] += 1
            untimed[str(index)] = status
            continue
        if withdraw:
            omissions[WITHDRAWN] += 1
            continue
        slots = {buffer["index"] for buffer in record.get("buffers", ())}
        if any(constant["index"] in slots for constant in record.get("constants", ())):
            omissions["capture lists both a buffer and inline bytes at one argument"] += 1
            continue
        key = json.dumps(case, sort_keys=True)
        if key not in unique:
            unique[key] = len(cases)
            cases.append(case)
        indexes[index] = unique[key]
    if not cases:
        return {}, dict(omissions), untimed
    directory.mkdir(parents=True, exist_ok=True)
    executable, arguments, output = (directory / name for name in ("replay", "cases.json", "results.json"))
    arguments.write_text(json.dumps({"zero_data": True, "cases": [
        {**case, "failure_key": case_key(case)} for case in cases]}, sort_keys=True) + "\n")
    log_path = directory / "replay.log"
    output.unlink(missing_ok=True)
    with log_path.open("w") as log:
        try:
            build_native(executable, log)
            subprocess.run([str(executable.resolve()), str(arguments), "5", str(output)],
                           check=True, timeout=120, stdout=log, stderr=log,
                           env={**os.environ, "DBTP_REPLAY_PENDING": str(pending)})
        except (OSError, subprocess.SubprocessError) as error:
            print(error, file=log)
    active, rows = None, {}
    for line in log_path.read_text(errors="replace").splitlines():
        if line.startswith("dbtp-replay begin "):
            active = int(line.split()[-1])
        elif line.startswith("dbtp-replay end "):
            active = None
        elif line.startswith("dbtp-replay result "):
            _, _, index, payload = line.split(" ", 3)
            rows[int(index)] = json.loads(payload)
    if output.exists():
        rows.update(enumerate(json.loads(output.read_text())["results"]))
    failed = {i: row["error"] if row.get("command_failed") else "setup: " + row["error"]
              for i, row in rows.items() if row.get("error")}
    if active is not None and active < len(cases):
        failed.setdefault(active, "replay process exited or timed out with a command buffer in flight")
    for i, reason in failed.items():
        skips[case_key(cases[i])] = reason
    timings = {}
    for index, case in indexes.items():
        if case in failed:
            status = "untimed: replay error" if failed[case].startswith("setup:") else "untimed: replay hang"
            omissions[status] += 1
            untimed[str(index)] = status
            continue
        if case not in rows:
            omissions["replay stopped; see replay.log"] += 1
            continue
        seconds = rows[case].get("stage_median_s")
        if seconds and round(seconds * 1e9) > 0:
            timings[str(index)] = round(seconds * 1e9)
        else:
            omissions["pipeline setup or GPU execution failed; see results.json"] += 1
    return timings, dict(omissions), untimed
