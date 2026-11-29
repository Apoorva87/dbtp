# SPDX-License-Identifier: MIT
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import struct
import unittest


ROOT = Path(__file__).resolve().parents[2]


class QwenCost(unittest.TestCase):
    def test_gdn_state_output_follows_shader_store_path(self):
        for source in ("framework/models/qwen35_cost.py", "gpumetrics/model.py"):
            spec = spec_from_file_location("qwen_cost", ROOT / source)
            model = module_from_spec(spec)
            spec.loader.exec_module(model)
            # The shader stores on save_all || node + 1 == W.
            # It writes one state vector of 128 floats per output channel,
            # across 128 output channels and 16 heads.
            state_bytes = 128 * 128 * 16 * 4
            for rows, save_all, matrices in ((1, 0, 1), (1, 1, 1), (29, 0, 1), (29, 1, 29)):
                with self.subTest(source=source, rows=rows, save_all=save_all):
                    _, buffers, (_, _, written, _) = model.binding_list(
                        "gdn_chain", (32, 128, 16), "decode", gdn_dims=(rows, save_all))
                    self.assertEqual(struct.unpack("<ii", bytes.fromhex(buffers[6]["hex"])), (rows, save_all))
                    self.assertEqual(buffers[8], matrices * state_bytes)
                    self.assertEqual(written, matrices * state_bytes + rows * 16 * 128 * 2)
            self.assertEqual(model.binding_list("gdn_chain", (32, 128, 16), "decode")[2][2], 1_052_672)
