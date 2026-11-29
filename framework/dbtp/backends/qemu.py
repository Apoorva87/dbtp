# SPDX-License-Identifier: MIT
"""Collect QEMU TCG plugin counts for the existing static AArch64 Linux builds."""
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
from pathlib import Path
import re
import shlex
import shutil
import subprocess

from .qemu_support.vm import boot
from ..trace import SCHEMA

PLUGIN_OPTIONS = {
    "regs=on": "Read streaming vector length and predicate registers for SME FLOPs.",
    "mem=on": "Count bytes accessed by translated loads and stores.",
    "flops=on": "Enable scalar, vector and register-dependent FLOP counting.",
    "syms": "Load the fixed ELF symbol address ranges for attribution.",
    "out": "Write the plugin's per-function counters and mnemonic mix on exit.",
}
COUNTER_NAMES = {"insns": "instructions", "ld_bytes": "bytes_read", "st_bytes": "bytes_written"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_report(path):
    regions = defaultdict(dict)
    mixes = defaultdict(Counter)
    region = None
    lines = path.read_text().splitlines()
    header = re.search(r"streaming VL seen=(\d+) bits", lines[0] if lines else "")
    if not header:
        raise ValueError(f"Missing QEMU plugin header in {path}")
    for line in lines:
        if line.startswith("REGION "):
            region = Path(line.split(" lo=", 1)[0][7:]).name
        elif line.startswith("FUNC "):
            name, stats = line[5:].rsplit(" | ", 1)
            values = regions[region].setdefault(name, Counter())
            for key, count in re.findall(r"(\w+)=(\d+)", stats):
                values[COUNTER_NAMES.get(key, key)] += int(count)
        elif line.startswith("MIX "):
            symbols, name, pair = line[4:].split(" | ", 2)
            mnemonic, count = pair.rsplit("=", 1)
            mixes[Path(symbols).name, name][mnemonic] += int(count)
    return regions, mixes, int(header[1])


def collect(*, spec, root, run_dir, mode):
    config = spec.get("qemu")
    if config is None:
        raise ValueError(f'QEMU does not support {spec["name"]}: {spec.get("qemu_unsupported", "no guest workload configured")}')
    if mode != "cpu":
        raise ValueError("QEMU profiles these workloads in CPU mode")

    build = root / "qemu" / "build"
    raw = run_dir / "raw"
    share = raw / "share"
    share.mkdir()
    symbols = root / config["symbols"]
    binaries = [(config["guest_binary"], symbols)]
    if "default_binary" in config:
        binaries.append((config["default_binary"], root / config["default_symbols"]))
    host_cwd = root / spec["cwd"]
    host_cmd = [str(host_cwd / spec["command"][0]), *spec["command"][1:]]
    artifacts = {
        "qemu": build / "qemu/qemu-system-aarch64",
        "plugin": build / "plugins/libdbtprof.dylib",
        "image": build / "images/guest.qcow2",
        "firmware_code": build / "qemu/pc-bios/edk2-aarch64-code.fd",
        "firmware_vars": build / "images/vars.fd",
        "native_binary": Path(host_cmd[0]),
    }
    for name, syms in binaries:
        artifacts[name] = build / "share/bin" / name
        artifacts[syms.name] = syms
    missing = [str(path) for path in artifacts.values() if not path.is_file()]
    if missing:
        raise ValueError("Missing prebuilt QEMU artifacts: " + ", ".join(missing))
    hashes = {name: digest(path) for name, path in artifacts.items()}
    revision = subprocess.check_output(["git", "-C", root / "qemu/src", "rev-parse", "HEAD"], text=True).strip()
    if not revision.startswith("9751c623"):
        raise ValueError(f"Unexpected QEMU source revision: {revision}")

    with (raw / "native.stderr.log").open("w") as stderr:
        native = subprocess.run(host_cmd, cwd=host_cwd, stdout=subprocess.PIPE,
                                stderr=stderr, timeout=60)
    if native.returncode:
        raise ValueError(f"Native baseline failed. See {raw / 'native.stderr.log'}")
    (raw / "native.stdout.log").write_bytes(native.stdout)
    firmware_vars = raw / "vars.fd"
    shutil.copyfile(artifacts["firmware_vars"], firmware_vars)
    svl = "64"
    guest_arg = config.get("args", spec["command"][1:])
    guest_cmds = [
        f"printf '%s\\n' {svl} > /proc/sys/abi/sme_default_vector_length",
        f'test "$(cat /proc/sys/abi/sme_default_vector_length)" = {svl}',
        "mkdir -p /tmp/w",
    ]
    plugin_report = raw / "counts.log"
    options = [str(artifacts["plugin"]), "regs=on", "mem=on", "flops=on"]
    for name, syms in binaries:
        shutil.copy2(artifacts[name], share / name)
        shutil.copyfile(syms, raw / syms.name)
        options.append(f"syms={raw / syms.name}")
        staged = shlex.quote(f"/mnt/host/{name}")
        guest_binary = shlex.quote(name)
        command = shlex.join(["setarch", "-R", f"./{name}", *guest_arg])
        guest_cmds.append(f"cd /tmp/w && cp {staged} {guest_binary} && "
                          f"/usr/bin/time -o {staged}.time -f %e {command} > {staged}.stdout")
    options.append(f"out={plugin_report}")
    try:
        argv, guest = boot(build, raw, share, firmware_vars, ",".join(options), guest_cmds)
    finally:
        if digest(artifacts["image"]) != hashes["image"]:
            raise ValueError(f"Base image SHA-256 changed: {artifacts['image']}")

    regions, mixes, seen_svl = parse_report(plugin_report)
    functions = regions.get(symbols.name)
    if not functions:
        raise ValueError(f"No collected functions for {symbols.name}. See {plugin_report}")
    slices = []
    for i, (name, counters) in enumerate(functions.items()):
        mix = dict(mixes[symbols.name, name])
        slices.append(dict(id=i, track="cpu:guest", kind="cpu_function", name=name,
                           start_ns=None, dur_ns=None, time_source="none", counters=dict(counters),
                           counter_source=dict.fromkeys(counters, "counted"),
                           args=dict(calls=counters["calls"], mnemonic_mix=mix, mnemonic_mix_source="counted")))
    output = [(share / (name + ".stdout")).read_text() for name, _ in binaries]
    guest_wall_ns = int(Decimal((share / (config["guest_binary"] + ".time")).read_text().strip()) * 10**9)
    run = dict(workload=spec["name"], tool="qemu", manifest="manifest.json",
               streaming_vector_length_bytes=int(svl), observed_streaming_bits=seen_svl,
               timing=dict(label="TCG guest time, not native", wall_ns=guest_wall_ns, source="measured"))
    trace = dict(schema=SCHEMA, run=run, tracks=[dict(id="cpu:guest", kind="cpu_thread")],
                 slices=slices, flows=[], aggregates=[])
    metadata = dict(display_name="QEMU TCG", revision=revision, hashes=hashes,
                    commands=[dict(argv=host_cmd, cwd=str(host_cwd)), argv, *[f"guest$ {cmd}" for cmd in guest]],
                    identity=dict(baseline=[native.stdout.decode()], profiled=output),
                    note="Function totals are counted by QEMU TCG. The guest ran offline with a snapshot of the base image.",
                    qemu=dict(plugin_options=PLUGIN_OPTIONS, plugin_source=str(root / "qemu/scripts/plugin/dbtprof.c"),
                              gemm_shape=config.get("gemm_shape")))
    if "hoisted_function" in config:
        name = config["hoisted_function"]
        default = regions[Path(config["default_symbols"]).name][name]
        metadata["qemu"]["hoisting"] = dict(function=name, default_calls=default["calls"],
                                             comparison_calls=functions[name]["calls"],
                                             evidence=str(root / config["hoisting_log"]))
    return trace, metadata
