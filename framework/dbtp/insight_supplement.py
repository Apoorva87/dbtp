# SPDX-License-Identifier: MIT
"""Load the reviewed isolated replay supplement for one captured phase."""

from hashlib import sha256
import json
from math import isfinite

from .insight import manifest_hashes


def load_replay_supplement(evidence, base_hash, replay_dir, diagnostic_dir, output):
    manifests = {path: manifest_hashes(path) for path in (replay_dir, diagnostic_dir)}
    archived = {}

    def read(directory, name, expected=None):
        raw = (directory / name).read_bytes()
        fingerprint = sha256(raw).hexdigest()
        if fingerprint != manifests[directory].get(name) or (expected is not None and fingerprint != expected):
            raise ValueError(f"Replay supplement hash mismatch for {name}")
        archived[name] = raw
        return json.loads(raw)

    delta = read(replay_dir, "join-delta.json")
    summary = read(replay_dir, "timing-summary.json")
    if delta["source_hashes"]["accepted/kernels.json"] != base_hash:
        raise ValueError("Replay supplement belongs to a different evidence dataset")
    step = delta["command_buffer"]
    launches = [row for row in evidence["kernels"] if row["step"] == step]
    absent = {row["launch"] for row in launches if row["time_ns"] is None}
    known = len(launches) - len(absent)
    if len(launches) != delta["launches"] or known != delta["before"]:
        raise ValueError("Replay supplement launch counts differ from accepted evidence")

    receipts = []
    for name, checksum in sorted(summary["raw_receipt_hashes"].items()):
        if name not in {"correctness.json", "timing-1.json", "timing-2.json", "timing-3.json"}:
            raise ValueError("Unexpected replay receipt filename")
        read(replay_dir, name, checksum)
        receipts.append({"label": name, "path": f"receipts/{name}"})
    if len(receipts) != 4:
        raise ValueError("Expected correctness and three timing receipts")

    spreads = {row["key"]: row for row in summary["recipes"]}
    rows = {}
    counts = {"historical": known, "diagnostic": known}
    for row in delta["rows"]:
        launch = row["launch"]
        if type(launch) is not int or launch not in absent or launch in rows:
            raise ValueError("Replay supplement must cover only launches missing from accepted evidence")
        historical = row["historical_phase_replay_ns"]
        diagnostic = row["diagnostic_phase_replay_ns"]
        is_gdn = row["kind"] == "gdn"
        if (is_gdn and historical is not None) or (not is_gdn and historical != diagnostic):
            raise ValueError("Replay supplement scope differs from the control evidence")
        spread = spreads.get(row["replay_key"]) if diagnostic is not None else None
        if diagnostic is not None:
            if not isfinite(diagnostic) or diagnostic <= 0 or not spread or diagnostic != spread["estimate_ns"]:
                raise ValueError("Replay estimate differs from its timing summary")
            if not (0 < spread["min_sample_ns"] <= spread["min_block_median_ns"] <= diagnostic
                    <= spread["max_block_median_ns"] <= spread["max_sample_ns"] < float("inf")):
                raise ValueError("Replay estimate lies outside its recorded spread")
        counts["historical"] += historical is not None
        counts["diagnostic"] += diagnostic is not None
        rows[launch] = {"historical": historical, "diagnostic": diagnostic, "spread": spread,
                        "historical_holdback": row["historical_holdback"],
                        "diagnostic_holdback": row["diagnostic_holdback"]}
    if (set(rows) != absent or counts["historical"] != delta["historical_shape_matched"]
            or counts["diagnostic"] != delta["diagnostic_phase_shape_matched"]):
        raise ValueError("Replay supplement does not reconcile with either phase")

    diagnostics = []
    for block in range(1, 4):
        prefix = f"{block}-diagnostic"
        name = f"{prefix}/run-receipt.json"
        entry = read(diagnostic_dir, name)
        if (entry["arm"] != "diagnostic" or entry["block"] != block or not entry["control_snapshots"]
                or entry["capture_sha256"] != delta["source_hashes"][f"{prefix}/capture.json"]):
            raise ValueError("Diagnostic capture receipt differs from the replay join")
        diagnostics.append({**{field: entry[field] for field in
                              ("run_id", "command_buffer", "control_snapshots", "target_gpu_elapsed_s")},
                            "path": f"receipts/{name}"})

    for name, raw in archived.items():
        target = output / "receipts" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    receipts.extend({"label": name, "path": f"receipts/{name}"}
                    for name in ("timing-summary.json", "join-delta.json"))
    return {"step": step, "rows": rows, "counts": counts, "archived_count": known,
            "diagnostics": diagnostics, "receipts": receipts,
            "join_sha256": sha256(archived["join-delta.json"]).hexdigest()}
