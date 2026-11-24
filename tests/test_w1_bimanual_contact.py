from __future__ import annotations

import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ireset.eval import w1_bimanual_contact as bc


def _validation(*, task=True, robot=True):
    checks = {
        "robot_ground": {"passed": robot, "worst": 0.0, "limit": 0.002},
        "robot_box": {"passed": robot, "worst": 0.0, "limit": 0.002},
        "self": {"passed": robot, "worst": 0.0, "limit": 0.002},
    }
    return {
        "raw_standard_pass": bool(task and robot),
        "task_gate_pass": task,
        "task_max_mpjpe_m": 0.0 if task else 1.0,
        "task_first_failure_frame": None if task else 2,
        "robot_strict_first_failure_frame": None if robot else 1,
        "keyframe_penetration_first_failure_frame": None if robot else 1,
        "adaptive_penetration_first_failure_frame": None,
        "seam_first_failure_frame": None,
        "checks": checks,
        "penetration_adaptive_max_m": 0.0,
        "box_ground_penetration_max_m": 0.0,
    }


def _measurement(demo, method, seed, *, ref_frames=4, near=2, effective=2,
                certified=1, task=True, robot=True):
    T = 8
    reference = np.zeros(T, dtype=bool)
    reference[2:2 + ref_frames] = True
    left = np.full(T, 0.02)
    right = np.full(T, 0.02)
    left[2:2 + near] = 0.001
    right[2:2 + near] = 0.001
    penetration = np.zeros(T)
    penetration[2 + effective:2 + near] = 0.003
    cert = np.zeros(T, dtype=bool)
    cert[2:2 + certified] = True
    return bc.summarize_method(
        demo, method, seed, reference, left, right, penetration, cert,
        _validation(task=task, robot=robot),
    )


def _records():
    records = []
    for demo in bc.DEMOS:
        for method in bc.METHODS:
            seed = bc.METHOD_SEED[method]
            measurement = _measurement(demo, method, seed)
            records.append({"demo": demo, "method": method, "variant": "A",
                            "measurement": measurement})
            if method in bc.MODELS:
                records.append({
                    "demo": demo, "method": method, "variant": "B",
                    "measurement": _measurement(demo, method, seed, near=3, effective=3),
                    "replacement_witness": {
                        "schema": f"{bc.SCHEMA}_replacement_witness_v1",
                        "arm_joint_names": list(bc.ARM_JOINT_NAMES),
                        "base_equal": True, "box_equal": True,
                        "nonarm_joint_equal": True, "arm_equals_teacher": True,
                    },
                })
    return records


def test_masks_are_reference_gated_and_strict_at_thresholds():
    reference = np.array([True, True, True, False], dtype=bool)
    values = bc.bimanual_masks(
        reference,
        np.array([0.0, bc.HAND_GAP_M, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, bc.PENETRATION_TOL_M, 0.0]),
        np.array([True, True, True, True], dtype=bool),
    )
    assert values["near"].tolist() == [True, False, True, False]
    assert values["effective"].tolist() == [True, False, True, False]
    assert values["certified"].tolist() == [True, True, True, False]
    assert values["effective_and_certified"].tolist() == [True, False, True, False]


def test_interval_rows_never_join_across_reference_intervals():
    reference = np.array([False, True, True, False, True, True, True, False], dtype=bool)
    mask = np.array([False, True, False, False, True, True, False, False], dtype=bool)
    rows = bc.interval_rows(mask, reference)
    assert [(r["reference_interval"], r["start"], r["end"]) for r in rows] == [
        (0, 1, 2), (1, 4, 6)
    ]
    assert all(r["reference_fraction"] <= 1.0 for r in rows)


def test_synthetic_matrix_has_exact_30_row_denominator():
    records = _records()
    assert len(records) == 30
    assert bc.validate_measurement_matrix(records) == []
    verified = bc.independent_verify(records, lambda row: row["measurement"])
    assert verified["complete"] is True
    assert verified["expected_rows"] == 30
    assert verified["matrix_problems"] == []


@pytest.mark.parametrize("mutation", [
    "drop", "duplicate", "teacher_b", "missing_witness", "denominator",
])
def test_matrix_tampering_is_incomplete(mutation):
    records = _records()
    if mutation == "drop":
        records.pop()
    elif mutation == "duplicate":
        records.append(copy.deepcopy(records[0]))
    elif mutation == "teacher_b":
        records.append({"demo": bc.DEMOS[0], "method": "teacher", "variant": "B",
                        "measurement": records[0]["measurement"],
                        "replacement_witness": {"schema": "bad"}})
    elif mutation == "missing_witness":
        records[-1].pop("replacement_witness")
    else:
        records[-1]["measurement"]["reference_frames"] += 1
    problems = bc.validate_measurement_matrix(records)
    assert problems
    verified = bc.independent_verify(records, lambda row: row["measurement"])
    assert verified["complete"] is False


def test_independent_replay_rejects_numeric_and_boolean_tampering():
    records = _records()
    records[0]["measurement"]["counts"]["near"] = True
    result = bc.independent_verify(records, lambda row: _measurement(
        row["demo"], row["method"], row["measurement"]["seed"]))
    assert result["complete"] is False
    assert any("value_mismatch" in item["problem"] or "numeric_mismatch" in item["problem"]
               for item in result["mismatches"])


def test_pair_effects_and_zero_reference_are_explicit():
    a = _measurement(bc.DEMOS[0], "deterministic", 7, ref_frames=0)
    b = _measurement(bc.DEMOS[0], "deterministic", 7, ref_frames=0)
    effect = bc.paired_effects(a, b)
    assert effect["applicable"] is False
    assert effect["effective"] is None
    with pytest.raises(bc.ProtocolError, match="denominator"):
        bc.paired_effects(a, {**b, "reference_frames": 1})


def test_unaffected_pair_digests_are_required_and_bitwise_bound():
    influence = {"robot_ground:foot|ground": False, "self:arm|torso": True}
    assert bc.verify_unaffected_pair_digests(
        influence,
        {"robot_ground:foot|ground": "a"},
        {"robot_ground:foot|ground": "a"},
    )["passed"] is True
    result = bc.verify_unaffected_pair_digests(
        influence,
        {"robot_ground:foot|ground": "a"},
        {"robot_ground:foot|ground": "b"},
    )
    assert result["passed"] is False
    assert result["mismatches"] == ["robot_ground:foot|ground"]


@pytest.mark.parametrize("mutation", ["missing", "extra", "influence_type", "bad_digest"])
def test_unaffected_pair_digest_schema_is_fail_closed(mutation):
    influence = {"robot_ground:foot|ground": False, "self:arm|torso": True}
    a = {"robot_ground:foot|ground": "a"}
    b = {"robot_ground:foot|ground": "a"}
    if mutation == "missing":
        b = {}
    elif mutation == "extra":
        b["self:arm|torso"] = "a"
    elif mutation == "influence_type":
        influence["robot_ground:foot|ground"] = 0
    else:
        b["robot_ground:foot|ground"] = None
    assert bc.verify_unaffected_pair_digests(influence, a, b)["passed"] is False


def test_pair_evidence_rechecks_summary_and_rejects_extra_fields():
    evidence = bc.build_pair_evidence(
        {"robot_ground:foot|ground": False},
        {"robot_ground:foot|ground": "a"},
        {"robot_ground:foot|ground": "a"},
    )
    assert bc.verify_pair_evidence(evidence)["passed"] is True
    evidence["extra"] = True
    assert bc.verify_pair_evidence(evidence)["passed"] is False


def test_pair_evidence_mode_requires_every_counterfactual_row():
    records = _records()
    evidence = bc.build_pair_evidence(
        {"robot_ground:foot|ground": False},
        {"robot_ground:foot|ground": "a"},
        {"robot_ground:foot|ground": "a"},
    )
    b_rows = [row for row in records if row["variant"] == "B"]
    b_rows[0]["pair_evidence"] = evidence
    assert any("pair_evidence_missing" in item
               for item in bc.validate_measurement_matrix(records))


def test_product_loader_and_counterfactual_replace_only_locked_arm_joints(tmp_path: Path):
    from ireset.embodied.g1_spec import JOINT_NAMES

    T = 3
    root = np.zeros((T, 7), dtype=np.float64)
    root[:, 3] = 1.0
    joints = np.arange(T * 29, dtype=np.float64).reshape(T, 29) / 100.0
    box = np.zeros((T, 7), dtype=np.float64)
    box[:, 3] = 1.0
    scene = np.concatenate((root, joints, box), axis=1)
    teacher_joints = joints + 10.0
    teacher_scene = np.concatenate((root, teacher_joints, box), axis=1)
    model_path = tmp_path / "model.npz"
    teacher_path = tmp_path / "teacher.npz"
    np.savez(model_path, root=root, joints=joints, scene=scene)
    np.savez(teacher_path, root=root, joints=teacher_joints, scene=teacher_scene)

    result, witness = bc.build_counterfactual_from_products(model_path, teacher_path, JOINT_NAMES)
    arm_indices = [JOINT_NAMES.index(name) for name in bc.ARM_JOINT_NAMES]
    assert np.array_equal(result[:, 7 + np.asarray(arm_indices)], teacher_joints[:, arm_indices])
    nonarm = [i for i in range(29) if i not in arm_indices]
    assert np.array_equal(result[:, 7 + np.asarray(nonarm)], joints[:, nonarm])
    assert witness["arm_equals_teacher"] is True


def test_authorization_contract_rejects_json_number_coercions():
    auth = {
        "schema": f"{bc.SCHEMA}_authorization_v1", "cohort": bc.COHORT,
        "authorized": True, "packet_sha256": "a" * 64,
        "plan_sha256": "b" * 64, "implementation_sha256": "c" * 64,
        "dispatches": 1, "training_updates": 0, "gpu_hours": 0.0,
        "model_forward_calls": 0, "repair_calls": 0,
        "checklist": {key: True for key in bc.CHECKLIST_FIELDS},
        "nonce": "n" * 24, "stage_budgets_s": dict(bc.STAGE_BUDGET_S),
        "total_budget_s": bc.TOTAL_BUDGET_S, "max_artifact_bytes": bc.MAX_ARTIFACT_BYTES,
    }
    assert bc.validate_authorization(auth, "a" * 64, "c" * 64) == []
    auth["dispatches"] = 1.0
    assert "authorization_call_contract" in bc.validate_authorization(auth, "a" * 64, "c" * 64)
    auth["dispatches"] = 1
    auth["stage_budgets_s"]["source"] = "180"
    assert "authorization_budget_mismatch" in bc.validate_authorization(auth, "a" * 64, "c" * 64)


def test_atomic_json_never_overwrites_existing_file(tmp_path: Path):
    path = tmp_path / "claim.json"
    bc._atomic_json(path, {"value": 1})
    with pytest.raises(FileExistsError):
        bc._atomic_json(path, {"value": 2})
    assert path.read_text().find("1") >= 0
