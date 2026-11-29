# SPDX-License-Identifier: MIT
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import struct
import unittest


ROOT = Path(__file__).resolve().parents[2]
STATE = 128 * 128 * 16 * 4  # one 128×128 float state matrix per head, 16 heads


def load(source):
    spec = spec_from_file_location("qwen_cost", ROOT / source)
    model = module_from_spec(spec)
    spec.loader.exec_module(model)
    return model


class QwenCost(unittest.TestCase):
    """Ported from the published release (820e35a): GDN state output follows the shader store path.

    The shader stores the state on save_all || node + 1 == W, so it writes one matrix per row with
    save_all and one matrix otherwise, never one more.
    """

    def check(self, binding_list, rows, save_all, matrices):
        _, buffers, (_, _, written, _) = binding_list(rows, save_all)
        self.assertEqual(struct.unpack("<ii", bytes.fromhex(buffers[6]["hex"])), (rows, save_all))
        self.assertEqual(buffers[8], matrices * STATE)
        self.assertEqual(written, matrices * STATE + rows * 16 * 128 * 2)

    def test_framework_model_writes_one_state_per_stored_node(self):
        model = load("framework/models/qwen35_cost.py")
        for rows, save_all, matrices in ((1, 0, 1), (1, 1, 1), (29, 0, 1), (29, 1, 29)):
            with self.subTest(rows=rows, save_all=save_all):
                self.check(lambda r, s: model.binding_list("gdn_chain", (32, 128, 16), "decode",
                                                           known={"rows": r, "decode": bool(s)}), rows, save_all, matrices)
        self.assertEqual(model.binding_list("gdn_chain", (32, 128, 16), "decode")[2][2], 1_052_672)

    def test_gpumetrics_model_writes_one_state_per_stored_node(self):
        model = load("gpumetrics/model.py")
        for rows, save_all, matrices in ((1, 0, 1), (1, 1, 1), (29, 0, 1), (29, 1, 29)):
            with self.subTest(rows=rows, save_all=save_all):
                self.check(lambda r, s: model.binding_list("gdn_chain", (32, 128, 16), "decode", gdn_dims=(r, s)),
                           rows, save_all, matrices)
        self.assertEqual(model.binding_list("gdn_chain", (32, 128, 16), "decode")[2][2], 1_052_672)


if __name__ == "__main__":
    unittest.main()
