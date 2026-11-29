#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Boot the Debian AArch64 guest under qemu-system-aarch64, log in on the
serial console, run shell commands and power off.

Stdlib only. Every command's output and exit code go to the console log.

Example:
  vm.py --accel tcg --cmd 'uname -a' --console logs/x.console.log
  vm.py --accel tcg --plugin build/qemu/contrib/plugins/libhowvec.dylib \
        --dlog logs/x.plugin.log --cmdfile scripts/run_w1.sh
"""
import argparse
import os
import shlex
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # .../qemu
BUILD = os.path.join(ROOT, "build")
QEMU = os.path.join(BUILD, "qemu", "qemu-system-aarch64")
FW_CODE = os.path.join(BUILD, "qemu", "pc-bios", "edk2-aarch64-code.fd")
IMG_DIR = os.path.join(BUILD, "images")
SHARE = os.path.join(BUILD, "share")
PROMPT = "QPROMPT#"
# Throwaway password for the local, network-isolated test VM. The Debian 13
# nocloud image ships root as "!unprovisioned"; systemd-firstboot sets it.
ROOT_PW = "dbtprof"


class Console:
    def __init__(self, sock, log):
        self.sock = sock
        self.log = log
        self.buf = ""

    def send(self, s):
        self.sock.sendall(s.encode())

    def expect_any(self, needles, timeout):
        """Read until any needle appears; consume through the earliest one."""
        deadline = time.time() + timeout
        while True:
            found = [(self.buf.index(n), n) for n in needles if n in self.buf]
            if found:
                i, n = min(found)
                self.buf = self.buf[i + len(n):]
                return n
            left = deadline - time.time()
            if left <= 0:
                raise TimeoutError(f"timeout waiting for {needles!r}; tail: {self.buf[-300:]!r}")
            self.sock.settimeout(min(left, 5))
            try:
                data = self.sock.recv(65536)
            except socket.timeout:
                continue
            if not data:
                raise EOFError("console closed")
            text = data.decode(errors="replace")
            self.log.write(text)
            self.log.flush()
            self.buf += text

    def expect(self, needle, timeout):
        """Read until needle appears; return text before it."""
        deadline = time.time() + timeout
        while needle not in self.buf:
            left = deadline - time.time()
            if left <= 0:
                raise TimeoutError(f"timeout waiting for {needle!r}; tail: {self.buf[-300:]!r}")
            self.sock.settimeout(min(left, 5))
            try:
                data = self.sock.recv(65536)
            except socket.timeout:
                continue
            if not data:
                raise EOFError("console closed")
            text = data.decode(errors="replace")
            self.log.write(text)
            self.log.flush()
            self.buf += text
        i = self.buf.index(needle)
        before, self.buf = self.buf[:i], self.buf[i + len(needle):]
        return before


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accel", default="tcg", choices=["tcg", "hvf"])
    ap.add_argument("--cpu", default=None, help="default: max for tcg, host for hvf")
    ap.add_argument("--smp", default="2")
    ap.add_argument("--mem", default="4G")
    ap.add_argument("--disk", default=os.path.join(IMG_DIR, "guest.qcow2"))
    ap.add_argument("--vars", default=os.path.join(IMG_DIR, "vars.fd"))
    ap.add_argument("--plugin", action="append", default=[],
                    help="plugin path[,args]; may repeat")
    ap.add_argument("--dlog", default=None, help="QEMU -D log file (plugin output)")
    ap.add_argument("--net", action="store_true", help="add user-mode (slirp) network")
    ap.add_argument("--cmd", action="append", default=[], help="shell command; may repeat")
    ap.add_argument("--cmdfile", default=None, help="file with one shell command per line")
    ap.add_argument("--console", required=True, help="console log path")
    ap.add_argument("--boot-timeout", type=float, default=900)
    ap.add_argument("--cmd-timeout", type=float, default=3600)
    ap.add_argument("--extra", default="", help="extra QEMU args (shell-quoted)")
    a = ap.parse_args()

    cpu = a.cpu or ("max" if a.accel == "tcg" else "host")
    tag = f"{os.getpid()}"
    ser = f"/tmp/qemu-ser-{tag}.sock"
    mon = f"/tmp/qemu-mon-{tag}.sock"
    os.makedirs(SHARE, exist_ok=True)

    args = [QEMU, "-M", "virt", "-accel", a.accel, "-cpu", cpu,
            "-smp", a.smp, "-m", a.mem, "-display", "none",
            "-drive", f"if=pflash,format=raw,readonly=on,file={FW_CODE}",
            "-drive", f"if=pflash,format=raw,file={a.vars}",
            "-drive", f"if=virtio,format=qcow2,file={a.disk}",
            "-virtfs", f"local,path={SHARE},mount_tag=host0,security_model=none,id=fs0",
            "-chardev", f"socket,id=ser0,path={ser},server=on,wait=on",
            "-serial", "chardev:ser0",
            "-monitor", f"unix:{mon},server=on,wait=off"]
    if a.net:
        args += ["-netdev", "user,id=n0", "-device", "virtio-net-pci,netdev=n0"]
    else:
        args += ["-nic", "none"]
    for p in a.plugin:
        args += ["-plugin", p]
    if a.dlog:
        args += ["-d", "plugin", "-D", a.dlog]
    if a.extra:
        args += shlex.split(a.extra)

    cmds = list(a.cmd)
    if a.cmdfile:
        with open(a.cmdfile) as f:
            cmds += [l.rstrip("\n") for l in f if l.strip() and not l.lstrip().startswith("#")]

    log = open(a.console, "w")
    log.write("# host$ " + " ".join(shlex.quote(x) for x in args) + "\n")
    log.flush()
    qlog = open(a.console + ".qemu-stderr", "w")
    t0 = time.time()
    proc = subprocess.Popen(args, stdout=qlog, stderr=subprocess.STDOUT)
    rc_all = 0
    try:
        for _ in range(100):
            if os.path.exists(ser):
                break
            time.sleep(0.1)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(ser)
        c = Console(s, log)
        # systemd-firstboot asks questions on the image's first boot; skip them.
        deadline = time.time() + a.boot_timeout
        while True:
            hit = c.expect_any(["login:", "Press any key to proceed", "new root password",
                                "root password again", "empty to skip"],
                               deadline - time.time())
            if hit == "login:":
                break
            time.sleep(0.5)
            if "password" in hit:
                c.send(ROOT_PW + "\n")
            else:
                c.send("\n")
        t_boot = time.time() - t0
        c.send("root\n")
        if c.expect_any(["# ", "Password:"], 120) == "Password:":
            time.sleep(0.3)
            c.send(ROOT_PW + "\n")  # set by systemd-firstboot on first boot
            if c.expect_any(["# ", "Login incorrect"], 60) != "# ":
                raise RuntimeError("root login failed")
        c.send(f"export PS1='{PROMPT} '; stty -echo cols 200; export TERM=dumb\n")
        time.sleep(1)
        c.send("echo SYNC_$((40+2))\n")
        c.expect("SYNC_42", 60)
        c.expect(PROMPT, 60)
        log.write(f"\n# [host] boot-to-login {t_boot:.1f}s ({a.accel}, cpu={cpu})\n")
        for cmd in ["mkdir -p /mnt/host && (mountpoint -q /mnt/host || mount -t 9p -o trans=virtio,version=9p2000.L host0 /mnt/host)"] + cmds:
            log.write(f"\n# guest$ {cmd}\n")
            log.flush()
            ts = time.time()
            c.send(cmd + "; printf '__R''C=%s__\\n' $?\n")
            out = c.expect("__RC=", a.cmd_timeout)
            rc = c.expect("__", 30)
            c.expect(PROMPT, 30)
            log.write(f"\n# [host] rc={rc} wall={time.time() - ts:.2f}s\n")
            if rc.strip() != "0":
                rc_all = 1
        log.write("\n# guest$ poweroff\n")
        c.send("poweroff\n")
        # Keep draining the console, or QEMU blocks writing guest output.
        t_end = time.time() + 180
        while proc.poll() is None and time.time() < t_end:
            try:
                c.expect_any(["\x00never\x00"], 1)
            except (TimeoutError, EOFError, OSError):
                if proc.poll() is not None:
                    break
                time.sleep(0.2)
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            log.write("# [host] poweroff timeout; sending quit to monitor\n")
            m = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            m.connect(mon)
            m.sendall(b"quit\n")
            proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
            log.write("# [host] qemu killed\n")
        log.write(f"\n# [host] qemu exit={proc.returncode} total wall={time.time() - t0:.1f}s\n")
        log.close()
        qlog.close()
        for p in (ser, mon):
            try:
                os.unlink(p)
            except FileNotFoundError:
                pass
    sys.exit(rc_all)


if __name__ == "__main__":
    main()
