#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fetch verified inputs for a local dbtp checkout."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads(Path(__file__).with_name("pins.json").read_text())
GIT_ENV = {
    **os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def copy_verified(url, target, pin, *, plan):
    print(f"{target.name}: {pin['bytes']:,} bytes from {url}", flush=True)
    if plan:
        return
    algorithm = "sha256" if "sha256" in pin else "sha512"

    def valid(path):
        if not path.is_file() or path.stat().st_size != pin["bytes"]:
            return False
        with path.open("rb") as stream:
            return file_digest(stream, algorithm).hexdigest() == pin[algorithm]

    if valid(target):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        candidate = Path(directory) / target.name
        run("curl", "-qfSL", "--retry", "2", "--proto", "=https", "-o", candidate, url)
        if not valid(candidate):
            raise ValueError(f"Size or {algorithm} mismatch for {target.name}")
        candidate.replace(target)


def fetch_git(name, *, plan):
    pin = PINS["git"][name]
    path = ROOT / pin["directory"]
    print(f'{name} at {pin["revision"]}: estimated {pin["estimate_bytes"]:,} bytes '
          f'from {pin["url"]} before submodules', flush=True)
    if plan:
        return

    def git(*args, cwd=path, **kwargs):
        return run("git", "-c", "credential.helper=", *args, cwd=cwd, env=GIT_ENV, **kwargs)

    revision = pin["revision"]
    patches = sorted((ROOT / "dynamorio/scripts/patches").glob("*.patch")) if name == "dynamorio" else []
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as staging:
            checkout = Path(staging) / "source"
            git("init", "-q", checkout, cwd=path.parent)
            git("remote", "add", "origin", pin["url"], cwd=checkout)
            git("fetch", "--depth=1", "origin", revision, cwd=checkout)
            git("checkout", "--detach", "FETCH_HEAD", cwd=checkout)
            head = git("rev-parse", "HEAD", cwd=checkout, capture_output=True, text=True).stdout.strip()
            if head != revision:
                raise ValueError(f"{name}: expected {revision}, got {head}")
            git("submodule", "update", "--init", "--recursive", "--depth=1", cwd=checkout)
            if patches:
                git("apply", "--check", *patches, cwd=checkout)
                git("apply", *patches, cwd=checkout)
            checkout.rename(path)
    else:
        head = git("rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()
        if head != revision:
            raise ValueError(f"Existing {name} checkout is at {head}. Use a clean checkout at {revision}.")
        if patches:
            git("apply", "--reverse", "--check", *patches)


def frida(*, plan):
    pin = PINS["frida"]
    version = pin["version"]
    name = f"frida-gum-devkit-{version}-macos-arm64.tar.xz"
    archive = ROOT / "frida/build/downloads" / name
    copy_verified(f"https://github.com/frida/frida/releases/download/{version}/{name}", archive, pin, plan=plan)
    if not plan:
        dest = ROOT / "frida/build/devkit"
        dest.mkdir(parents=True, exist_ok=True)
        run("tar", "-xf", archive, "-C", dest)


def debian(*, plan):
    pin = PINS["debian"]
    release = pin["release"]
    filename = f"debian-13-nocloud-arm64-{release}.qcow2"
    url = f"https://cloud.debian.org/images/cloud/trixie/{release}/{filename}"
    copy_verified(url, ROOT / "qemu/build/images" / filename, pin, plan=plan)


def models(which, *, plan):
    model = PINS["models"][which]
    files = model["files"]
    print(f'{model["repo"]} at {model["revision"]}: {sum(f["bytes"] for f in files.values()):,} bytes', flush=True)
    for name, pin in files.items():
        copy_verified(f'https://huggingface.co/{model["repo"]}/resolve/{model["revision"]}/{quote(name)}',
                      ROOT / model["directory"] / name, pin, plan=plan)


def python_stack(*, plan):
    packages = PINS["python"]
    for name, pin in sorted(packages.items()):
        print(f'{name} {pin["version"]}: up to {pin["bytes"]:,} bytes on macOS ARM64', flush=True)
    print(f'Total wheel estimate: {sum(pin["bytes"] for pin in packages.values()):,} bytes', flush=True)
    if plan:
        return
    python = shutil.which("python3.14")
    if not python:
        raise SystemExit("Install Python 3.14 locally before running this target.")
    venv = ROOT / "workloads/.venv"
    run("uv", "--no-config", "--no-python-downloads", "venv", "--python", python, "--allow-existing", venv)
    run("uv", "--no-config", "--no-python-downloads", "pip", "install", "--python", venv / "bin/python",
        "--default-index", "https://pypi.org/simple", "--only-binary", ":all:", "--require-hashes",
        "-r", ROOT / "workloads/w8-mlx-lm.requirements.txt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print download names and sizes only")
    parser.add_argument("target", choices=["frida", "debian", "python", *PINS["git"], *PINS["models"]])
    args = parser.parse_args()
    if args.target in PINS["git"]:
        fetch_git(args.target, plan=args.plan)
    elif args.target in PINS["models"]:
        models(args.target, plan=args.plan)
    else:
        {"frida": frida, "debian": debian, "python": python_stack}[args.target](plan=args.plan)


if __name__ == "__main__":
    main()
