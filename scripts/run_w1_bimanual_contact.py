#!/usr/bin/env python3
"""W1 bimanual-contact packet entry point.

The production worker is deliberately injected by the reviewed caller. This
CLI only exposes the preflight/one-shot boundary and a synthetic-only smoke
worker; it never discovers data, loads checkpoints, constructs MuJoCo models,
or dispatches a real trajectory evaluation implicitly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ireset.eval import w1_bimanual_contact as protocol  # noqa: E402


def _synthetic_worker(run_root: Path, packet: dict, charge) -> dict:
    """Small protocol-only worker used by tests; no project data is read."""
    records = []
    for demo in protocol.DEMOS:
        for method in protocol.METHODS:
            seed = protocol.METHOD_SEED[method]
            measurement = {
                "demo": demo, "method": method, "seed": seed,
                "reference_frames": 1,
                "longest": {name: {"frames": 0, "duration_s": 0.0, "interval": 0}
                             for name in ("near", "effective", "certified", "effective_and_certified")},
                "validation": {"task_gate_pass": True, "checks": {
                    "robot_ground": {"passed": True}, "robot_box": {"passed": True},
                    "self": {"passed": True},
                }},
            }
            records.append({"demo": demo, "method": method, "variant": "A",
                            "measurement": measurement})
            if method in protocol.MODELS:
                records.append({"demo": demo, "method": method, "variant": "B",
                                "measurement": dict(measurement),
                                "replacement_witness": {
                                    "schema": f"{protocol.SCHEMA}_replacement_witness_v1",
                                    "arm_joint_names": list(protocol.ARM_JOINT_NAMES),
                                    "base_equal": True, "box_equal": True,
                                    "nonarm_joint_equal": True, "arm_equals_teacher": True,
                                }})
    for stage in protocol.STAGE_BUDGET_S:
        start = time.monotonic()
        charge(stage, start)
    replay = protocol.independent_verify(records, lambda row: row["measurement"])
    (run_root / "records.json").write_text(json.dumps(records, sort_keys=True))
    (run_root / "independent_verification.json").write_text(json.dumps(replay, sort_keys=True))
    return {"training_updates": 0, "expected_rows": 30, "processed_rows": 30,
            "independent_verification": replay}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true",
                        help="run only the in-memory protocol smoke worker")
    args = parser.parse_args()
    if not args.synthetic:
        raise SystemExit(
            "real bimanual evaluation is not an implicit CLI action; inject the reviewed "
            "worker through execute_authorized_packet after the packet has been independently approved")
    protocol.execute_authorized_packet(
        project_root=args.project_root,
        packet_path=args.packet,
        authorization_path=args.authorization,
        run_root=args.run_root,
        worker=_synthetic_worker,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
