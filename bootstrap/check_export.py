# SPDX-License-Identifier: MIT
"""Scan candidate Git files, or every file in a newly staged export."""
from collections import Counter
import argparse
import getpass
import ipaddress
from pathlib import Path
import re
import socket
import subprocess
from struct import unpack_from
import zlib

LIMIT = 5_000_000
# Published report pages (docs/reports/**) carry a run's data inline; they may be larger, and are still scanned.
REPORT_LIMIT = 20_000_000
SCREENSHOT_LIMIT = 1_000_000
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
CHECKS = {
    "home paths": rb"/(?:Users|home)/",
    "email addresses": rb"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}",
    "private keys or tokens": (
        rb"-----BEGIN [\w ]*PRIVATE KEY-----|"
        rb"(?-i:(?:gh[pousr]_|github_pat_|hf_|sk-(?:proj-)?|xox[baprs]-))[a-z0-9_-]{20,}|"
        rb"(?:AKIA|ASIA)[A-Z0-9]{16}|"
        rb"(?:api[_-]?key|access[_-]?token|client[_-]?secret|password)\s*[:=]\s*['\"][\w+/-]{20,}|"
        rb"\beyJ[\w-]{14,}\.eyJ[\w-]{14,}\.[\w-]{12,}"
    ),
    "internal references": (
        rb"\b(?:" + b"hive" + b"yard|" + b"frida" + b"-eval|" + b"expert" + b"-coder|" +
        b"coord" + b"inator|" + b"build" + rb"er\b|" + b"dbt" + b"-profiler|" + b"buzz" + rb"://|nostr:" + rb"npub)"
    ),
    "local hostnames": rb"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.local\b",
    "temporary paths": rb"/(?:private/)?var/folders/|/private" rb"/tmp/",
}
ADDRESS = re.compile(
    rb"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])|"
    rb"(?<![\w:])(?:[0-9a-f]{1,4}:){2,}[0-9a-f:]+(?![\w:])|"
    rb"(?<![\w:])(?:[0-9a-f]{1,4})?::[0-9a-f:]+(?![\w:])",
    re.IGNORECASE,
)
FORBIDDEN_PARTS = {
    "build", "install", "accepted", "logs", "results", ".venv", "__pycache__",
}
FORBIDDEN_SUFFIXES = {
    ".qcow2", ".metallib", ".log", ".safetensors", ".gguf", ".dylib",
    ".so", ".a", ".o", ".air", ".bin", ".pt", ".gputrace", ".trace", ".xz",
}


def identity_pattern(values):
    values = {value.lower().encode() for value in values if len(value) >= 3}
    return rb"(?<![a-z0-9])(?:" + b"|".join(map(re.escape, sorted(values))) + rb")(?![a-z0-9])" if values else rb"(?!)"


def valid_screenshot(data):
    """Accept non-interlaced RGB or RGBA screenshots without PNG metadata."""
    if not data.startswith(PNG_SIGNATURE) or len(data) < 33:
        return False
    length, kind, width, height, depth, color, compression, filtering, interlace = unpack_from(
        ">I4sIIBBBBB", data, len(PNG_SIGNATURE)
    )
    if ((length, kind, width, height, depth) != (13, b"IHDR", 1440, 900, 8)
            or color not in (2, 6) or (compression, filtering, interlace) != (0, 0, 0)):
        return False
    stride = 1 + width * (3 if color == 2 else 4)
    expected = stride * height
    compressed = bytearray()
    offset = len(PNG_SIGNATURE)
    while offset + 12 <= len(data):
        length, kind = unpack_from(">I4s", data, offset)
        end = offset + 8 + length
        if end + 4 > len(data) or zlib.crc32(data[offset + 4:end]) != unpack_from(">I", data, end)[0]:
            return False
        if kind == b"IEND" and not length and end + 4 == len(data):
            decoder = zlib.decompressobj()
            try:
                pixels = decoder.decompress(compressed, expected + 1)
            except zlib.error:
                return False
            return (len(pixels) == expected and decoder.eof and not decoder.unused_data
                    and all(value < 5 for value in pixels[::stride]))
        if kind == b"IDAT":
            compressed.extend(data[offset + 8:end])
        elif offset != len(PNG_SIGNATURE):
            return False
        offset = end + 4
    return False


def size_limit(path):
    return REPORT_LIMIT if Path(path).parts[:2] == ("docs", "reports") else LIMIT


def checks(path, data, username=None, hostname=None):
    screenshot = path.parent == Path("docs/assets") and path.suffix == ".png"
    image_ok = screenshot and len(data) <= SCREENSHOT_LIMIT and valid_screenshot(data)
    text_data = b"" if screenshot else data
    patterns = dict(CHECKS)
    patterns["local username"] = identity_pattern([getpass.getuser() if username is None else username])
    host = socket.gethostname() if hostname is None else hostname
    patterns["machine hostname"] = identity_pattern([host, host.split(".")[0]])
    found = {
        name for name, rx in patterns.items()
        if re.search(rx, text_data, re.IGNORECASE) or re.search(rx, str(path).encode(), re.IGNORECASE)
    }
    candidates = ADDRESS.findall(text_data) + ADDRESS.findall(str(path).encode())
    for candidate in candidates:
        try:
            ipaddress.ip_address(candidate.decode())
        except ValueError:
            continue
        found.add("IP address literals")
        break
    if len(data) > (SCREENSHOT_LIMIT if screenshot else size_limit(path)):
        found.add("oversized files")
    parts = path.parts
    if (set(parts) & FORBIDDEN_PARTS or path.suffix in FORBIDDEN_SUFFIXES
            or path.name in {"capture.json", "qemu-plugin.h", "model.safetensors.index.json"}
            or parts[:2] in {("frida", "src"), ("dynamorio", "src"), ("qemu", "src"), ("tensorfold", "src")}):
        found.add("excluded material")
    if (screenshot and not image_ok) or re.search(rb"[\x00-\x08\x0b\x0e-\x1f\x7f]", text_data):
        found.add("binary files")
    try:
        text_data.decode("utf-8")
    except UnicodeDecodeError:
        found.add("binary files")
    return found


def candidate_files(root):
    if (root / ".git").exists():
        answer = subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root
        )
        return sorted({Path(name.decode()) for name in answer.split(b"\0") if name})
    return sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file() or p.is_symlink())


def staged_changes(root):
    if not (root / ".git").exists():
        return {}
    # Only inspect a staged blob separately if its working copy differs.
    raw = subprocess.check_output(["git", "diff", "--name-only", "--diff-filter=AMT", "-z"], cwd=root)
    staged = {}
    for name in raw.split(b"\0"):
        if name:
            path = name.decode()
            contents = subprocess.check_output(["git", "show", f":{path}"], cwd=root)
            staged[Path(path)] = contents
    return staged


def scan(root):
    files = candidate_files(root)
    staged = staged_changes(root)
    counts = Counter()
    byte_count = 0
    for relative in files:
        file = root / relative
        if file.is_symlink() or not file.is_file():
            reasons = {"non-regular files"}
        elif file.stat().st_size > size_limit(relative):
            reasons = {"oversized files"}
        else:
            data = file.read_bytes()
            byte_count += len(data)
            reasons = checks(relative, data)
        if relative in staged:
            reasons |= checks(relative, staged[relative])
        for reason in sorted(reasons):
            print(f"{relative}: {reason}")
            counts[reason] += 1
    categories = (*CHECKS, "local username", "machine hostname", "IP address literals",
                  "excluded material", "oversized files", "binary files", "non-regular files")
    print(f"Privacy scan: {len(files)} files, {byte_count:,} bytes")
    for category in categories:
        print(f"  {category}: {counts[category]}")
    return bool(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    raise SystemExit(scan(parser.parse_args().root.resolve()))
