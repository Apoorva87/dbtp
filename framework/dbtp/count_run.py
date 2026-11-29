# SPDX-License-Identifier: MIT
"""Run CPU count collectors without recording instrumented duration."""
import datetime
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import subprocess
from uuid import UUID

from .counts import normalize, write


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def process(argv, cwd, environment, raw, label, timeout):
    with (raw / (label + ".stdout")).open("wb") as stdout, (raw / (label + ".stderr")).open("wb") as stderr:
        try:
            subprocess.run(argv, cwd=cwd, env=environment, stdout=stdout, stderr=stderr,
                           timeout=timeout, check=True)
        except subprocess.TimeoutExpired as error:
            raise ValueError(f"{label} timed out after {timeout}s, see {raw / (label + '.stderr')}") from error
        except subprocess.CalledProcessError as error:
            raise ValueError(f"{label} exited with status {error.returncode}, see {raw / (label + '.stderr')}") from error
    return (raw / (label + ".stdout")).read_bytes()


def module_functions(path, uuid):
    info = subprocess.check_output(["xcrun", "otool", "-arch", "arm64", "-l", path], text=True)
    recorded = re.search(r"^\s*uuid ([0-9a-fA-F-]+)$", info, re.MULTILINE)
    if not recorded or UUID(recorded[1]) != UUID(uuid):
        raise ValueError(f"Mach-O UUID differs for count module {path}")
    base = re.search(r"^ +segname __TEXT\n +vmaddr (0x[0-9a-f]+)", info, re.MULTILINE)
    section = re.search(r"^ +sectname __text\n +segname __TEXT\n +addr (0x[0-9a-f]+)\n +size (0x[0-9a-f]+)",
                        info, re.MULTILINE)
    if not base or not section:
        return []
    load = int(base[1], 16)
    start, end = int(section[1], 16) - load, int(section[1], 16) - load + int(section[2], 16)
    symbols = subprocess.check_output(["xcrun", "nm", "-arch", "arm64", "-nm", path], text=True)
    entries = {}
    for address, name in re.findall(r"^([0-9a-f]+) \(__TEXT,__text\) .* (\S+)$", symbols, re.MULTILINE):
        offset = int(address, 16) - load
        if start <= offset < end:
            if name.endswith("_end"):
                entries.setdefault(offset, "")
            elif not name.startswith(("ltmp", "Ltmp")):
                entries[offset] = name
    offsets = sorted(entries)
    return [dict(name=entries[offset], start=offset, end=limit)
            for offset, limit in zip(offsets, offsets[1:] + [end]) if entries[offset]]


def prepare_modules(source, application_paths, tool_paths):
    application_paths = set(map(str, application_paths))
    tool_paths = set(map(str, tool_paths))
    for module in source["modules"]:
        if module["path"] in tool_paths:
            module["role"] = "tool"
        elif module["path"] in application_paths and "cache_uuid" not in module:
            try:
                module["functions"] = module_functions(module["path"], module["uuid"])
            except subprocess.CalledProcessError as error:
                raise ValueError(f"Could not inspect count module {module['path']}") from error


def frida_count_client(root, workload):
    if workload not in {"w1_scalar", "w2_neon"}:
        raise ValueError("Frida count mode currently covers w1_scalar and w2_neon")
    relative_path = "framework/build/frida-count-image-validation/fprof_count.dylib"
    client = root / relative_path
    if not client.is_file():
        raise ValueError(f"Frida count client missing at {relative_path}")
    return client.resolve()


def collect_count(spec, tool, root):
    if tool == "qemu":
        raise ValueError("Count mode has no QEMU block collector yet")
    if "driver" in spec or "ready" in spec or not spec.get("identity", {}).get("stdout"):
        raise ValueError("Count mode requires a finite workload with stdout identity")
    cwd = (root / spec["cwd"]).resolve()
    command = spec["command"]
    binary = (cwd / command[0]).resolve(strict=True)
    argv = [str(binary), *command[1:]]
    environment = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
                   "LANG": "C", "LC_ALL": "C", "TZ": "UTC", "PYTHONHASHSEED": "0",
                   "PYTHONDONTWRITEBYTECODE": "1", **spec.get("env", {})}
    if any(name.startswith(("DYLD_", "FPROF_", "LD_PRELOAD")) for name in environment):
        raise ValueError("Instrumentation settings are present in the workload environment")
    args = [cwd / arg for arg in argv[1:] if not arg.startswith("-")]
    declared = [cwd / path for path in spec.get("count_inputs", [])]
    workload_modules = [str((cwd / path).resolve(strict=True)) for path in spec.get("count_modules", [])]
    files = sorted({path.resolve() for path in [*args, *declared, *map(Path, workload_modules)]
                    if path.is_file()})
    if any(not path.is_file() for path in declared):
        raise ValueError("A declared count input is missing or is not a file")
    binary_hash = hash_file(binary)
    inputs = {str(path): hash_file(path) for path in files}
    run_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = root / "framework" / "build" / "runs" / spec["name"] / tool / run_id
    raw = path / "raw"
    raw.mkdir(parents=True)
    blocks_file = raw / "blocks.json"

    if tool == "dynamorio":
        dr = root / "dynamorio"
        runner = dr / "build/release/bin64/drrun"
        client = dr / "build/dbtprof-count/libdbtprof.dylib"
        if not runner.is_file() or not client.is_file():
            raise ValueError("DynamoRIO count client is missing under dynamorio/build/dbtprof-count")
        runner = runner.resolve()
        client = client.resolve()
        tool_paths = [client, (dr / "build/release/lib64/release/libdrpreload.dylib").resolve()]
        counted_argv = [runner, "-disable_traces", "-max_elide_jmp", "0", "-max_elide_call", "0",
                        "-c", client, "-out", raw / "legacy.csv",
                        "-count", blocks_file, "--", *argv]
        counted_env = environment
    elif tool == "frida":
        client = frida_count_client(root, spec["name"])
        tool_paths = [client]
        counted_env = {**environment, "DYLD_INSERT_LIBRARIES": str(client),
                       "FPROF_MODE": "count", "FPROF_COUNTS_JSON": str(blocks_file)}
        counted_argv = argv
    else:
        raise ValueError(f"Unsupported count collector: {tool}")

    collector_hash = hash_file(client)
    timeout = spec.get("timeout", 60)
    native_stdout = process(argv, cwd, environment, raw, "native", timeout)
    counted_stdout = process(counted_argv, cwd, counted_env, raw, "counted", timeout)
    if native_stdout != counted_stdout:
        raise ValueError(f"Native and counted workload output differs, see {raw}")
    if hash_file(binary) != binary_hash or any(hash_file(Path(p)) != digest for p, digest in inputs.items()):
        raise ValueError(f"Workload binary or inputs changed during collection, see {raw}")
    if hash_file(client) != collector_hash:
        raise ValueError(f"Collector binary changed during collection, see {raw}")
    run = dict(id=run_id, workload=spec["name"], tool=tool, argv=argv, cwd=str(cwd),
               collector_argv=list(map(str, counted_argv)), collector_sha256=collector_hash,
               environment=environment, binary_sha256=binary_hash, input_sha256s=inputs,
               stdout_sha256=sha256(counted_stdout).hexdigest(), workload_modules=workload_modules,
               spec_sha256=sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest())
    if not blocks_file.is_file():
        raise ValueError(f"Count collector did not publish {blocks_file}, see {raw / 'counted.stderr'}")
    source = json.loads(blocks_file.read_text())
    prepare_modules(source, [binary, *workload_modules], tool_paths)
    if spec["name"] == "count_profile" and (matched := re.search(rb" zero_bytes=(\d+)\n$", counted_stdout)):
        size = int(matched[1])
        if size:
            source["coverage"]["zero_block_bytes"] = size
    counts = normalize(source, run)
    write(path / "counts.json", counts)
    return path, counts
