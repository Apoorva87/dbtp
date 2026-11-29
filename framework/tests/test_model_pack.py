# SPDX-License-Identifier: MIT
"""Model-pack behaviour: position-derived roles and shape-exact modeled work."""
import json
from pathlib import Path
import tempfile
import unittest

from dbtp.gpu.model import load_model, short_name
from dbtp.graph import Launch, layer_annotations, layer_segments, read_frida_rounds

FIXTURES = Path(__file__).parent / "fixtures"
NORM = "custom_kernel_qwen35_norm_bfloat16_t_bfloat16_t_bfloat16_t_floatc_bfloat16_t_bfloat16_t"
GDN_CHAIN = ("custom_kernel_qwen35_gdn_chain__bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t_float_"
             "bfloat16_t_float_int32_tc_bfloat16_t_float")
QMM = "custom_kernel_qwen35_qmm_2048_2048_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_floatc_bfloat16_t"
# Frame names as recorded by the w7 capture (framework/build/runs/w7_qwen2b/frida/20261129T043840.468299Z).
DECODE_FRAMES = ["tensorfold-native!command.ComputeEncoder.dispatchThreads",
                 "tensorfold-native!families.qwen3_5.forward.run",
                 "tensorfold-native!families.qwen3_5.backend.Metal.verifyFn",
                 "tensorfold-native!engine.Engine.step"]
PREFILL_FRAMES = ["tensorfold-native!command.ComputeEncoder.dispatchThreads",
                  "tensorfold-native!families.qwen3_5.prefill.step__func_12143",
                  "tensorfold-native!families.qwen3_5.backend.Metal.prefillStepFn",
                  "tensorfold-native!lane_host_fill.step"]


def qwen_step():
    model = load_model("qwen35")
    data = json.loads((FIXTURES / "qwen35_decode_step.json").read_text())
    launches = [Launch(name, (), grid=tuple(grid), short_name=short_name(name, model))
                for name, grid in data["launches"]]
    return launches, model


class Roles(unittest.TestCase):
    def test_qwen35_epilogue_is_the_output_head(self):
        launches, model = qwen_step()
        self.assertEqual(len(launches), 357)
        roles = layer_annotations(launches, layer_segments(launches, model), model)
        self.assertEqual(roles[0], ("Prologue", "Token embedding"))
        self.assertEqual(roles[1], ("Prologue", "Input normalization"))
        self.assertEqual(roles[356], ("Epilogue", "Output head"))
        self.assertEqual(roles[355], ("L23 Attn", "Residual + final norm"))
        self.assertEqual(roles[354], ("L23 Attn", "MLP down-proj"))
        self.assertFalse([role for _, role in roles.values() if role.endswith("?")])

    def test_role_that_does_not_match_its_kernel_is_flagged(self):
        launches, model = qwen_step()
        launches[-1] = Launch(NORM, (), grid=(128, 1, 1))
        roles = layer_annotations(launches, layer_segments(launches, model), model)
        self.assertEqual(roles[356], ("Epilogue", "Output head?"))


class ShapeExactWork(unittest.TestCase):
    def rounds(self, sequence, cases):
        kernels = {}
        for record in sequence:
            kernel = kernels.setdefault(record["pipeline"], {
                "function": record["pipeline"], "pipeline_id": record["pipeline"], "launches": 0,
                "call_sites": []})
            kernel["launches"] += 1
            for site, frames in (("d", DECODE_FRAMES), ("p", PREFILL_FRAMES)):
                if record.get("call_site") == site and all(s["id"] != site for s in kernel["call_sites"]):
                    kernel["call_sites"].append({"id": site, "count": 1, "frames": frames})
        capture = {"kernels": list(kernels.values()),
                   "sequence": [{"cb": 0, "pipeline_id": r["pipeline"], "group": [128, 1, 1], **r}
                                for r in sequence],
                   "command_buffers": [{"seq": 0, "launches": len(sequence)}]}
        with tempfile.TemporaryDirectory() as directory:
            replay = Path(directory) / "replay.json"
            replay.write_text(json.dumps({
                "cases": [{"phase": "decode", "group": [128, 1, 1], **case} for case in cases],
                "results": [{"stage_median_s": 1e-6} for _ in cases]}))
            rounds = list(read_frida_rounds(Path(directory) / "capture.json", replay,
                                            model=load_model("qwen35"), capture_data=capture,
                                            calibration={"replay_phase": "decode"}))
        return rounds[0][2]

    def test_unreplayed_shape_never_inherits_another_shapes_cost(self):
        decode = {"name": NORM, "grid": [128, 1, 1], "flops": 10240, "read_bytes": 12288,
                  "write_bytes": 8192}
        launches = self.rounds([{"pipeline": NORM, "grid": [128, 29, 1]}], [decode])
        self.assertIsNone(launches[0].replay_ns)
        self.assertEqual(launches[0].phase, "unknown")
        self.assertEqual(launches[0].model, ((5 * 2048 * 29, 29 * 4096 * 2 + 4096, 29 * 4096 * 2),))

    def test_phase_comes_from_the_launch_call_site(self):
        decode = {"name": GDN_CHAIN, "grid": [32, 128, 16], "flops": 7 * 16 * 128 * 128, "read_bytes": 1,
                  "write_bytes": 1}
        launches = self.rounds([{"pipeline": GDN_CHAIN, "grid": [32, 128, 16], "call_site": "p"},
                                {"pipeline": GDN_CHAIN, "grid": [32, 128, 16], "call_site": "d"}],
                               [decode])
        prefill, step = launches
        self.assertEqual((prefill.phase, step.phase), ("prefill", "decode"))
        self.assertIsNone(prefill.replay_ns)
        self.assertEqual(prefill.model[0][0], 7 * 16 * 128 * 128 * 29)
        self.assertEqual(step.replay_ns, 1000)
        # The live model of this exact launch wins over the replay case's stored estimate.
        self.assertEqual(step.model[0][0], 7 * 16 * 128 * 128)

    def test_inline_constants_give_rows_without_a_phase(self):
        rows3 = [{"index": 1, "hex": "0300000000080000"}]
        launches = self.rounds([{"pipeline": QMM, "grid": [16384, 1, 1], "constants": rows3}], [])
        self.assertEqual(launches[0].phase, "unknown")
        self.assertEqual(launches[0].model[0][0], 2 * 3 * 2048 * 2048)

    def test_replay_of_much_smaller_work_is_not_reused(self):
        decode = {"name": GDN_CHAIN, "grid": [32, 128, 16], "flops": 7 * 16 * 128 * 128,
                  "read_bytes": 1, "write_bytes": 1}
        rows29 = [{"index": 6, "hex": "1d00000000000000"}]
        launches = self.rounds([{"pipeline": GDN_CHAIN, "grid": [32, 128, 16], "constants": rows29}], [decode])
        self.assertIsNone(launches[0].replay_ns)
        self.assertEqual(launches[0].model[0][0], 7 * 16 * 128 * 128 * 29)

    def test_phase_dependent_work_is_unavailable_without_a_phase(self):
        launches = self.rounds([{"pipeline": QMM, "grid": [16384, 4, 1]}], [])
        self.assertEqual(launches[0].model, ())


if __name__ == "__main__":
    unittest.main()
