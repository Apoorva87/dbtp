# SPDX-License-Identifier: MIT
import json
from pathlib import Path
import unittest

from check_export import checks, LIMIT

ROOT = Path(__file__).resolve().parents[1]


class ExportChecks(unittest.TestCase):
    def test_rejects_personal_values_and_artifacts(self):
        probes = {
            "home paths": b"/" + b"Users/example/file",
            "email addresses": b"example" + b"@" + b"example.test",
            "private keys or tokens": b"gh" + b"p_" + b"x" * 36,
            "IP address literals": bytes((49, 50, 55, 46, 48, 46, 48, 46, 49)),
            "local hostnames": b"example-machine" + b".lo" + b"cal",
            "machine hostname": b"example-machine",
            "local username": b"example-user",
            "internal references": b"bu" + b"zz://message",
            "oversized files": b" " * (LIMIT + 1),
            "binary files": b"\0",
        }
        for reason, value in probes.items():
            with self.subTest(reason=reason):
                self.assertIn(reason, checks(Path("example.py"), value, "example-user", "example-machine"))
        for item in ("frida/results/kernels/thirdparty.metal", "tensorfold/src/model.c", "w/model.safetensors"):
            with self.subTest(path=item):
                self.assertIn("excluded material", checks(Path(item), b"file"))

    def test_fixture_describes_the_local_metal_source(self):
        fixtures = ROOT / "framework/tests/fixtures"
        expectations = json.loads((fixtures / "metal-binding-expected.json").read_text())
        native_source = (fixtures / "metal-binding-fixture.m").read_text()
        shader_source = (fixtures / "metal-binding-kernels.metal").read_text()
        self.assertEqual(len(expectations), 10)
        for dispatch in expectations:
            name = dispatch["function"]
            self.assertIn(name, native_source)
            if name.startswith("fixture_"):
                self.assertIn(f"kernel void {name}(", shader_source)
            buffers = {slot[0] for slot in dispatch["buffers"]}
            self.assertTrue(buffers.isdisjoint(slot["index"] for slot in dispatch["constants"]))
            for slot in dispatch["constants"]:
                self.assertEqual(slot["length"], len(bytes.fromhex(slot["hex"])))
        self.assertIn("setBufferOffset:", native_source)
        self.assertIn("setBytes:", native_source)

    def test_bootstrap_pins_match_lock(self):
        pins = json.loads((ROOT / "bootstrap/pins.json").read_text())
        lock = (ROOT / "workloads/w8-mlx-lm.requirements.txt").read_text()
        for name, package in pins["python"].items():
            with self.subTest(package=name):
                self.assertIn(f'{name}=={package["version"]}', lock)
                self.assertGreater(package["bytes"], 0)
        for repo in pins["git"].values():
            self.assertRegex(repo["revision"], r"^[a-f0-9]{40}$")
        for model in pins["models"].values():
            self.assertRegex(model["revision"], r"^[a-f0-9]{40}$")
            self.assertTrue(model["files"])
            for file in model["files"].values():
                self.assertRegex(file["sha256"], r"^[a-f0-9]{64}$")
                self.assertGreater(file["bytes"], 0)
