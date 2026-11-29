# SPDX-License-Identifier: MIT
"""Isolated version of qemu/scripts/vm.py's serial-console runner.

This copy takes a per-run share and firmware variables, uses snapshot mode,
and disables networking and the monitor. The caller owns the run files.
"""
import os
import shlex
import socket
import subprocess
from tempfile import TemporaryDirectory
import time

PROMPT = "QPROMPT#"
ROOT_PW = "dbtprof"
MOUNT = "mkdir -p /mnt/host && mount -t 9p -o trans=virtio,version=9p2000.L host0 /mnt/host"


class Console:
    def __init__(self, sock, log):
        self.sock = sock
        self.log = log
        self.buf = ""

    def send(self, s):
        self.sock.sendall(s.encode())

    def expect_any(self, needles, timeout):
        """Read until any needle appears; consume through the earliest one."""
        deadline = time.monotonic() + timeout
        while True:
            found = [(self.buf.index(n), n) for n in needles if n in self.buf]
            if found:
                i, n = min(found)
                self.buf = self.buf[i + len(n):]
                return n
            left = deadline - time.monotonic()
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
        deadline = time.monotonic() + timeout
        while needle not in self.buf:
            left = deadline - time.monotonic()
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


def boot(build, raw, share, firmware_vars, plugin, commands):
    with TemporaryDirectory(prefix="dbtp-qemu-", dir="/tmp") as sock_dir:
        serial = os.path.join(sock_dir, "serial.sock")
        argv = [str(build / "qemu/qemu-system-aarch64"),
                "-M", "virt", "-accel", "tcg", "-cpu", "max", "-smp", "2", "-m", "4G",
                "-display", "none", "-snapshot", "-nic", "none", "-monitor", "none",
                "-drive", f"if=pflash,format=raw,readonly=on,file={build / 'qemu/pc-bios/edk2-aarch64-code.fd'}",
                "-drive", f"if=pflash,format=raw,file={firmware_vars}",
                "-drive", f"if=virtio,format=qcow2,file={build / 'images/guest.qcow2'}",
                "-virtfs", f"local,path={share},mount_tag=host0,security_model=none,id=fs0",
                "-chardev", f"socket,id=ser0,path={serial},server=on,wait=on",
                "-serial", "chardev:ser0", "-plugin", plugin,
                "-d", "plugin", "-D", str(raw / "plugin.log")]
        guest = [MOUNT, *commands, "poweroff"]
        with (raw / "console.log").open("w") as log, (raw / "qemu.stderr.log").open("w") as stderr:
            log.write("# host$ " + shlex.join(argv) + "\n")
            log.flush()
            proc = subprocess.Popen(argv, stdout=stderr, stderr=subprocess.STDOUT)
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                    for _ in range(100):
                        if os.path.exists(serial):
                            break
                        if proc.poll() is not None:
                            raise ValueError(f"QEMU exited during startup. See {stderr.name}")
                        time.sleep(0.1)
                    sock.connect(serial)
                    c = Console(sock, log)
                    deadline = time.monotonic() + 300
                    while True:
                        hit = c.expect_any(["login:", "Press any key to proceed", "new root password",
                                            "root password again", "empty to skip"], deadline - time.monotonic())
                        if hit == "login:":
                            break
                        time.sleep(0.5)
                        c.send((ROOT_PW if "password" in hit else "") + "\n")
                    c.send("root\n")
                    if c.expect_any(["# ", "Password:"], 60) == "Password:":
                        c.send(ROOT_PW + "\n")
                        if c.expect_any(["# ", "Login incorrect"], 60) != "# ":
                            raise ValueError("QEMU guest root login failed")
                    c.send(f"export PS1='{PROMPT} '; stty -echo cols 200; export TERM=dumb\n")
                    c.send("echo SYNC_$((40+2))\n")
                    c.expect("SYNC_42", 60)
                    c.expect(PROMPT, 60)
                    for cmd in guest[:-1]:
                        log.write(f"\n# guest$ {cmd}\n")
                        c.send(cmd + "; printf '__R''C=%s__\\n' $?\n")
                        c.expect("__RC=", 180)
                        status = c.expect("__", 30)
                        c.expect(PROMPT, 30)
                        if status.strip() != "0":
                            raise ValueError(f"QEMU guest command exited {status}. See {log.name}")
                    log.write("\n# guest$ poweroff\n")
                    c.send("poweroff\n")
                    deadline = time.monotonic() + 60
                    while proc.poll() is None and time.monotonic() < deadline:
                        try:
                            c.expect_any(["\x00never\x00"], 1)
                        except TimeoutError:
                            continue
                        except (EOFError, ConnectionResetError):
                            break
                    if proc.wait(timeout=5):
                        raise ValueError(f"QEMU did not exit cleanly. See {stderr.name}")
            except (OSError, EOFError, subprocess.TimeoutExpired) as error:
                raise ValueError(f"QEMU serial session failed. See {log.name}: {error}") from error
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                log.write(f"\n# [host] qemu exit={proc.returncode}\n")
        return argv, guest
