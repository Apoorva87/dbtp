# SPDX-License-Identifier: MIT
"""Collect QEMU TCG plugin counts for the existing static AArch64 Linux builds."""
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

from .qemu_support.callpaths import write_callpaths
from .qemu_support.vm import boot
from ..trace import SCHEMA

# DC ZVA block size, 4 << DCZID_EL0.BS. QEMU's -cpu max sets BS=4
# (qemu/src/target/arm/cpu64.c:763) and the guest read DCZID_EL0=0x4
# (qemu/logs/2026-11-29-q1-memtest.log). The register API does not expose DCZID_EL0.
DCZVA_BYTES = 64
PLUGIN_OPTIONS = {
    "regs=on": "Read streaming vector length and predicate registers for SME FLOPs.",
    "mem=on": "Count bytes accessed by translated loads and stores, and bytes written by "
              "FEAT_MOPS and DC ZVA helpers (from the size register and the block size).",
    "flops=on": "Enable scalar, vector and register-dependent FLOP counting.",
    f"zva_bytes={DCZVA_BYTES}": "DC ZVA block size: 4 << DCZID_EL0.BS for QEMU -cpu max.",
    "syms": "Load the fixed ELF symbol address ranges for attribution.",
    "out": "Write the plugin's per-function counters and mnemonic mix on exit.",
}
CALL_EVENTS = 2_000_000
CALLPATH_OPTIONS = {
    "callpaths": "Write per-guest-thread call paths (dbtp.callpaths/1), threads keyed by TTBR0_EL1 and TPIDR_EL0.",
    "call_events": "Enter/exit events kept per guest thread; the call tree is never capped.",
}
COUNTER_NAMES = {"insns": "instructions", "ld_bytes": "bytes_read", "st_bytes": "bytes_written"}
# Mnemonics whose bytes a plugin without helper accounting (no helper_mem= in
# the report header) did not see: FEAT_MOPS CPY*/SET* and DC (ZVA).
HELPER_MNEMONIC = re.compile(r"^(cpyf?[pme]\w*|setg?[pme]\w*|dc)$")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_report(path):
    """Return (regions, mixes, streaming VL bits, header fields) of a dbtprof report."""
    regions = defaultdict(dict)
    mixes = defaultdict(Counter)
    region = None
    lines = path.read_text().splitlines()
    header = re.search(r"streaming VL seen=(\d+) bits", lines[0] if lines else "")
    if not header:
        raise ValueError(f"Missing QEMU plugin header in {path}")
    fields = dict(re.findall(r"(helper_mem|zva_bytes|mops_key)=(\S+)", lines[0]))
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
    return regions, mixes, int(header[1]), fields


def function_counters(values, mix, header):
    """Counters for one function, with bytes or FLOPs set to None (unavailable) where
    the plugin could not count them, and the reasons. Never report those as 0."""
    counters, unavailable = dict(values), {}
    if values.get("helper_unsized"):
        unavailable["bytes"] = (f'{values["helper_unsized"]:,} executions of FEAT_MOPS or DC ZVA '
                                "with no known size (registers or zva_bytes unavailable)")
    elif "helper_mem" not in header and any(HELPER_MNEMONIC.match(m) for m in mix):
        unavailable["bytes"] = ("FEAT_MOPS or DC instructions ran, and this plugin build does not "
                                "count the bytes their helpers write")
    if values.get("fp_uncounted_insns"):
        unavailable["flops"] = (f'{values["fp_uncounted_insns"]:,} executions of FP arithmetic '
                                "without a FLOP rule (FP8, SME2p2 MOP4/TMOPA or SVE2.1 forms)")
    if "bytes" in unavailable:
        counters["bytes_read"] = counters["bytes_written"] = None
    if "flops" in unavailable:
        for key in counters:
            if key == "flops" or key.startswith(("flops_", "sve_sme_runtime_")):
                counters[key] = None
    return counters, unavailable


def function_slices(functions, mixes, header):
    """cpu_function slices from parsed FUNC counters and MIX lines of one region."""
    slices = []
    for i, (name, values) in enumerate(functions.items()):
        mix = dict(mixes.get(name, {}))
        counters, unavailable = function_counters(values, mix, header)
        args = dict(calls=values["calls"], mnemonic_mix=mix, mnemonic_mix_source="counted")
        if unavailable:
            args["unavailable"] = unavailable
        slices.append(dict(id=i, track="cpu:guest", kind="cpu_function", name=name,
                           start_ns=None, dur_ns=None, time_source="none", counters=counters,
                           counter_source={key: "counted" for key, value in counters.items()
                                           if value is not None},
                           args=args))
    return slices


def callpaths_enabled():
    """Call paths are on in --mode cpu; DBTP_QEMU_CALLPATHS=0 turns them off to measure their overhead."""
    return os.environ.get("DBTP_QEMU_CALLPATHS", "1") not in ("0", "off")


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
    options = [str(artifacts["plugin"]), "regs=on", "mem=on", "flops=on", f"zva_bytes={DCZVA_BYTES}"]
    callpaths = callpaths_enabled()
    call_events = int(spec.get("call_events", CALL_EVENTS))
    plugin_callpaths = raw / "callpaths.plugin.json"
    if callpaths:
        options += [f"callpaths={plugin_callpaths}", f"call_events={call_events}"]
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

    regions, mixes, seen_svl, header = parse_report(plugin_report)
    functions = regions.get(symbols.name)
    if not functions:
        raise ValueError(f"No collected functions for {symbols.name}. See {plugin_report}")
    slices = function_slices(functions, {name: mixes[symbols.name, name] for name in functions}, header)
    callpath_summary = None
    if callpaths:
        if not plugin_callpaths.is_file():
            raise ValueError(f"The QEMU plugin wrote no call paths. See {raw / 'plugin.log'}")
        callpath_summary = write_callpaths(plugin_callpaths, raw / "callpaths.json", symbols.stem,
                                           sum(values["instructions"] for values in functions.values()))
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
                    qemu=dict(plugin_options={**PLUGIN_OPTIONS, **(CALLPATH_OPTIONS if callpaths else {})},
                              plugin_source=str(root / "qemu/scripts/plugin/dbtprof.c"),
                              gemm_shape=config.get("gemm_shape"),
                              memory_helpers=dict(
                                  header=header, dc_zva_bytes=DCZVA_BYTES,
                                  note=("FEAT_MOPS CPY*/SET* and DC ZVA bytes are counted from the size register "
                                        "and the DC ZVA block size, because QEMU's helpers write host memory "
                                        "without memory callbacks."),
                                  evidence=str(root / "qemu/notes/2026-11-29-review-fixes.md"))))
    if callpath_summary:
        metadata["qemu"]["callpaths"] = dict(
            callpath_summary, file="raw/callpaths.json", plugin_file="raw/callpaths.plugin.json",
            note=("Guest threads are keyed by TTBR0_EL1 base and TPIDR_EL0, never by vCPU. Node counts are "
                  "exclusive. A jump to a function start without a link (B, B.cond, BR) is a tail call that "
                  "replaces the top frame, unless x30 shows a call through code outside the symbol map (a PLT "
                  "stub, _init): see the header of qemu/scripts/plugin/dbtprof.c."))
    if "hoisted_function" in config:
        name = config["hoisted_function"]
        default = regions[Path(config["default_symbols"]).name][name]
        metadata["qemu"]["hoisting"] = dict(function=name, default_calls=default["calls"],
                                             comparison_calls=functions[name]["calls"],
                                             evidence=str(root / config["hoisting_log"]))
    return trace, metadata
