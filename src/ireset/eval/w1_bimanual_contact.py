"""Paired W1 val6 bimanual-arm counterfactual protocol.

This module deliberately separates metadata admission from trajectory
measurement. The real-source CLI requires a separately reviewed, one-shot
authorization and is never invoked by the synthetic tests.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SCHEMA = "w1_val6_bimanual_arm_counterfactual_v1"
PACKET_SCHEMA = f"{SCHEMA}_packet_v1"
COHORT = "w1_val6_bimanual_arm_counterfactual_v1"
DEMOS = (
    "sub10_largebox_100", "sub12_largebox_008", "sub16_largebox_052",
    "sub3_largebox_018", "sub7_largebox_032", "sub8_largebox_001",
)
METHODS = ("teacher", "deterministic", "diffusion")
MODELS = ("deterministic", "diffusion")
METHOD_SEED = {"teacher": None, "deterministic": 7, "diffusion": 7}
ARM_JOINT_NAMES = tuple(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                  "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
)
HAND_GAP_M = 0.010
PENETRATION_TOL_M = 0.002
FPS = 30
DT = 1.0 / FPS
STAGE_BUDGET_S = {"source": 180.0, "measure": 780.0, "replay": 720.0,
                  "seal_return": 120.0}
TOTAL_BUDGET_S = 1800.0
MAX_ARTIFACT_BYTES = 256 * 1024 * 1024
MAX_DISPATCHES = 1
CHECKLIST_FIELDS = (
    "source_scope_reviewed", "fixed_roster_reviewed", "thresholds_reviewed",
    "budget_reviewed", "implementation_reviewed", "one_shot_dispatch_confirmed",
)

# Frozen val6 inputs. These are read-only identity anchors, not a request to
# open the corresponding trajectory payloads.
FROZEN_FILES = {
    "registration": (
        "derived/experiments/omniretarget_first/20261013_be00c50_w1_de/"
        "freeze/execution_registration.json",
        "5561f68562189b7ba45f7193c280739e6dde5325b4df2ada82e8a9cf69ba5f7e"),
    "raw": (
        "derived/experiments/omniretarget_first/20261013_be00c50_w1_de/"
        "evaluation/raw/attempt_001/raw_eval.json",
        "e277cdb5100054ade489c7ddfb4718d2db638724c032df2c9313966a2dac1599"),
    "detail": (
        "derived/experiments/omniretarget_first/20261013_be00c50_w1_de/"
        "evaluation/detail_val6/attempt_001/detail_report.json",
        "ba744ad3f4eeda6a0d826309738e11b6a22a017f2d9039a258906b840182521c"),
    "final": (
        "derived/experiments/omniretarget_first/20261013_be00c50_w1_de/"
        "decisions/attempt_001/w1_de_final.json",
        "7f1a9a595cf7964e99a929c83d3bcaac4aa3482a96e515228921b7b67a576737"),
}


class ProtocolError(ValueError):
    """Frozen protocol or evidence contract violation."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen_files(project_root: Path) -> dict[str, str]:
    """Check source-file identity only; do not parse trajectory-bearing JSON."""
    root = Path(project_root).resolve()
    observed = {}
    for label, (relative, expected) in FROZEN_FILES.items():
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise ProtocolError(f"frozen_source_missing_or_symlink:{label}")
        actual = sha256_file(path)
        if actual != expected:
            raise ProtocolError(f"frozen_source_hash_mismatch:{label}")
        observed[label] = actual
    return observed


def _read_json_object(path: Path) -> dict:
    def unique_pairs(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ProtocolError(f"duplicate_json_key:{key}")
            out[key] = value
        return out

    try:
        value = json.loads(
            Path(path).read_text(), object_pairs_hook=unique_pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ProtocolError(f"nonfinite_json_constant:{value}")))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"frozen_json_unreadable:{Path(path).name}") from exc
    if not isinstance(value, dict):
        raise ProtocolError(f"frozen_json_not_object:{Path(path).name}")
    return value


def _source_key(row: Mapping[str, Any]) -> tuple[str, str, int | None]:
    demo, method, seed = row.get("demo"), row.get("method"), row.get("seed")
    if not isinstance(demo, str) or method not in METHODS:
        raise ProtocolError("source_row_identity_invalid")
    if method == "teacher":
        if seed is not None:
            raise ProtocolError("teacher_seed_must_be_null")
    elif type(seed) is not int or seed != 7:
        raise ProtocolError("model_seed_must_be_main_seed_7")
    return demo, method, seed


def build_source_registration(project_root: Path) -> dict:
    """Bind the fixed val6 source rows from the frozen D/E metadata.

    Hashes are verified before JSON is parsed. Only row identity and artifact
    references are copied into the new registration; measured metric payloads
    are not used to select or drop rows.
    """
    root = Path(project_root).resolve()
    anchor_hashes = verify_frozen_files(root)
    paths = {k: root / v[0] for k, v in FROZEN_FILES.items()}
    reg, raw, detail, final = (_read_json_object(paths[k])
                               for k in ("registration", "raw", "detail", "final"))
    if reg.get("execution_id") != "w1_de_v1" or reg.get("rosters", {}).get("val6") != list(DEMOS):
        raise ProtocolError("frozen_registration_val6_mismatch")
    if reg.get("evaluation", {}).get("methods") != list(METHODS):
        raise ProtocolError("frozen_registration_methods_mismatch")
    if reg.get("evaluation", {}).get("main_seed") != 7:
        raise ProtocolError("frozen_registration_seed_mismatch")
    if final.get("registration", {}).get("sha256") != anchor_hashes["registration"]:
        raise ProtocolError("frozen_final_registration_binding_mismatch")
    final_artifacts = final.get("artifacts")
    if not isinstance(final_artifacts, Mapping):
        raise ProtocolError("frozen_final_artifact_index_missing")
    for role in ("raw", "detail"):
        source_path = str(paths[role].relative_to(root))
        if final_artifacts.get(source_path) != anchor_hashes[role]:
            raise ProtocolError(f"frozen_final_{role}_binding_mismatch")

    raw_rows = raw.get("rows")
    detail_rows = detail.get("rows")
    if not isinstance(raw_rows, list) or not isinstance(detail_rows, list):
        raise ProtocolError("frozen_rows_not_lists")
    if (detail.get("complete") is not True or detail.get("expected") != 18
            or detail.get("processed") != 18 or detail.get("problems") != []
            or detail.get("val6") != list(DEMOS)):
        raise ProtocolError("frozen_detail_completion_mismatch")
    expected = set(expected_source_keys())
    selected_raw: dict[tuple[str, str, int | None], dict] = {}
    for row in raw_rows:
        if not isinstance(row, dict) or row.get("demo") not in DEMOS:
            continue
        if row.get("method") not in METHODS or (row.get("method") == "diffusion" and row.get("seed") != 7):
            continue
        key = _source_key(row)
        if key in selected_raw:
            raise ProtocolError("frozen_raw_duplicate_key")
        selected_raw[key] = row
    selected_detail: dict[tuple[str, str, int | None], dict] = {}
    for row in detail_rows:
        if not isinstance(row, dict) or row.get("demo") not in DEMOS:
            continue
        if row.get("method") not in METHODS or (row.get("method") == "diffusion" and row.get("seed") != 7):
            continue
        key = _source_key(row)
        if key in selected_detail:
            raise ProtocolError("frozen_detail_duplicate_key")
        selected_detail[key] = row
    if set(selected_raw) != expected or set(selected_detail) != expected:
        raise ProtocolError("frozen_val6_18_row_denominator_mismatch")

    products, curves, references, frame_counts = [], [], {}, {}
    for key in sorted(expected, key=lambda k: (DEMOS.index(k[0]), METHODS.index(k[1]))):
        source, detail_row = selected_raw[key], selected_detail[key]
        product = source.get("product")
        detailed_product = detail_row.get("scene_product")
        curve = detail_row.get("curves")
        reference = detail_row.get("reference")
        if not all(isinstance(x, Mapping) for x in (product, detailed_product, curve, reference)):
            raise ProtocolError("frozen_row_artifact_binding_missing")
        if (product.get("path") != detailed_product.get("path")
                or product.get("sha256") != detailed_product.get("sha256")
                or product.get("identity") != detailed_product.get("identity")):
            raise ProtocolError("frozen_raw_detail_product_disagreement")
        identity = product.get("identity")
        if not isinstance(identity, Mapping):
            raise ProtocolError("frozen_product_identity_missing")
        if (identity.get("execution_registration_sha256") != anchor_hashes["registration"]
                or identity.get("key") != source.get("key")
                or identity.get("demo") != key[0]
                or identity.get("method") != key[1]
                or identity.get("seed") != key[2]
                or identity.get("layout") != "xyz_wxyz_robot36_box7"):
            raise ProtocolError("frozen_product_identity_mismatch")
        T = identity.get("T")
        if type(T) is not int or T <= 0 or source.get("T") != T or detail_row.get("T") != T:
            raise ProtocolError("frozen_product_frame_count_mismatch")
        if key[0] in frame_counts and frame_counts[key[0]] != T:
            raise ProtocolError("frozen_demo_method_frame_count_disagreement")
        frame_counts[key[0]] = T
        for artifact, label in ((product, "product"), (curve, "curve"), (reference, "reference")):
            path, digest = artifact.get("path"), artifact.get("sha256")
            if (not isinstance(path, str) or Path(path).is_absolute()
                    or ".." in Path(path).parts or not _is_sha256(digest)):
                raise ProtocolError(f"frozen_{label}_record_invalid")
        products.append({"demo": key[0], "method": key[1], "seed": key[2],
                         "key": source["key"], "T": T,
                         "path": product["path"], "sha256": product["sha256"],
                         "identity": dict(identity)})
        curves.append({"demo": key[0], "method": key[1], "seed": key[2],
                       "path": curve["path"], "sha256": curve["sha256"]})
        prev = references.setdefault(key[0], {"path": reference["path"],
                                               "sha256": reference["sha256"], "T": T})
        if prev != {"path": reference["path"], "sha256": reference["sha256"], "T": T}:
            raise ProtocolError("frozen_reference_not_shared_per_demo")
    if sum(frame_counts.values()) * 5 != 4535:
        raise ProtocolError("frozen_frame_slot_denominator_mismatch")
    return {
        "schema": f"{SCHEMA}_sources_v1", "cohort": COHORT,
        "demos": list(DEMOS), "methods": list(METHODS), "models": list(MODELS),
        "fps": FPS, "layout": "xyz_wxyz_robot36_box7",
        "anchors": anchor_hashes,
        "registration": {"path": str(paths["registration"].relative_to(root)),
                         "sha256": anchor_hashes["registration"]},
        "raw": {"path": str(paths["raw"].relative_to(root)), "sha256": anchor_hashes["raw"]},
        "detail": {"path": str(paths["detail"].relative_to(root)),
                   "sha256": anchor_hashes["detail"]},
        "final": {"path": str(paths["final"].relative_to(root)), "sha256": anchor_hashes["final"]},
        "artifacts": {"products": products, "curves": curves,
                      "references": [dict(demo=d, **references[d]) for d in DEMOS]},
        "frame_counts": frame_counts, "frame_slots_per_pass": 4535,
    }


def _is_sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _same_json(a: Any, b: Any) -> bool:
    """Type-strict equality for authorization/packet contracts."""
    if isinstance(a, Mapping) or isinstance(b, Mapping):
        return (isinstance(a, Mapping) and isinstance(b, Mapping) and set(a) == set(b)
                and all(_same_json(a[k], b[k]) for k in a))
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))
                and len(a) == len(b)
                and all(_same_json(x, y) for x, y in zip(a, b)))
    if type(a) is not type(b):
        return False
    if isinstance(a, float) and (not math.isfinite(a) or not math.isfinite(b)):
        return False
    return a == b


def expected_source_keys() -> tuple[tuple[str, str, int | None], ...]:
    return tuple((demo, method, METHOD_SEED[method])
                 for demo in DEMOS for method in METHODS)


def validate_source_registration(doc: Mapping[str, Any]) -> list[str]:
    """Validate the exact product/curve/reference denominator and bindings.

    Each product and curve row is keyed by (demo, method, seed); reference
    rows are keyed by demo. Paths must be project-relative, unique and
    SHA-256 bound. This function only inspects registration metadata.
    """
    problems: list[str] = []
    if doc.get("schema") != f"{SCHEMA}_sources_v1":
        problems.append("schema_mismatch")
    if doc.get("cohort") != COHORT:
        problems.append("cohort_mismatch")
    if doc.get("demos") != list(DEMOS):
        problems.append("demo_denominator_mismatch")
    if doc.get("methods") != list(METHODS):
        problems.append("method_denominator_mismatch")
    if doc.get("fps") != FPS:
        problems.append("fps_mismatch")
    if doc.get("layout") != "xyz_wxyz_robot36_box7":
        problems.append("layout_mismatch")
    artifacts = doc.get("artifacts")
    if not isinstance(artifacts, Mapping):
        return problems + ["artifacts_not_mapping"]
    expected_product = {(d, m, s) for d, m, s in expected_source_keys()}
    for role in ("products", "curves"):
        rows = artifacts.get(role)
        if not isinstance(rows, list):
            problems.append(f"{role}_not_list")
            continue
        keys = []
        paths = []
        for i, row in enumerate(rows):
            if not isinstance(row, Mapping):
                problems.append(f"{role}_row_not_mapping:{i}")
                continue
            try:
                key = _source_key(row)
            except ProtocolError:
                problems.append(f"{role}_row_identity_invalid:{i}")
                continue
            keys.append(key)
            if role == "products":
                identity = row.get("identity")
                if (not isinstance(identity, Mapping)
                        or identity.get("demo") != key[0]
                        or identity.get("method") != key[1]
                        or identity.get("seed") != key[2]
                        or identity.get("T") != row.get("T")
                        or identity.get("layout") != doc.get("layout")):
                    problems.append(f"{role}_identity_mismatch:{i}")
                if type(row.get("T")) is not int or row.get("T", 0) <= 0:
                    problems.append(f"{role}_frame_count_invalid:{i}")
            path = row.get("path")
            digest = row.get("sha256")
            if (not isinstance(path, str) or not path or Path(path).is_absolute()
                    or ".." in Path(path).parts):
                problems.append(f"{role}_path_invalid:{i}")
            else:
                paths.append(path)
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)):
                problems.append(f"{role}_sha256_invalid:{i}")
        if set(keys) != expected_product or len(keys) != len(expected_product):
            problems.append(f"{role}_key_multiset_mismatch")
        if len(paths) != len(set(paths)):
            problems.append(f"{role}_paths_not_unique")
    refs = artifacts.get("references")
    if not isinstance(refs, list):
        problems.append("references_not_list")
    else:
        ref_keys, paths = [], []
        for i, row in enumerate(refs):
            if not isinstance(row, Mapping):
                problems.append(f"reference_row_not_mapping:{i}")
                continue
            ref_keys.append(row.get("demo"))
            path, digest = row.get("path"), row.get("sha256")
            if (not isinstance(path, str) or not path or Path(path).is_absolute()
                    or ".." in Path(path).parts):
                problems.append(f"reference_path_invalid:{i}")
            else:
                paths.append(path)
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)):
                problems.append(f"reference_sha256_invalid:{i}")
        if set(ref_keys) != set(DEMOS) or len(ref_keys) != len(DEMOS):
            problems.append("reference_demo_multiset_mismatch")
        if len(paths) != len(set(paths)):
            problems.append("reference_paths_not_unique")
    counts = doc.get("frame_counts")
    if (not isinstance(counts, Mapping) or set(counts) != set(DEMOS)
            or any(type(counts.get(d)) is not int or counts[d] <= 0 for d in DEMOS)
            or sum(counts.values()) * 5 != 4535):
        problems.append("frame_slot_denominator_mismatch")
    if doc.get("frame_slots_per_pass") != 4535:
        problems.append("frame_slot_contract_mismatch")
    anchors = doc.get("anchors")
    if (not isinstance(anchors, Mapping) or set(anchors) != set(FROZEN_FILES)
            or any(not _is_sha256(v) for v in anchors.values())):
        problems.append("frozen_anchor_set_invalid")
    for name in ("registration", "raw", "detail", "final"):
        rec = doc.get(name)
        if (not isinstance(rec, Mapping) or not isinstance(rec.get("path"), str)
                or Path(rec["path"]).is_absolute() or ".." in Path(rec["path"]).parts
                or not _is_sha256(rec.get("sha256"))):
            problems.append(f"source_anchor_invalid:{name}")
        elif isinstance(anchors, Mapping) and rec.get("sha256") != anchors.get(name):
            problems.append(f"source_anchor_hash_disagreement:{name}")
    return problems


def implementation_identity(project_root: Path) -> dict[str, Any]:
    files = (
        "src/ireset/eval/w1_bimanual_contact.py",
        "src/ireset/repair/validation.py",
        "src/ireset/eval/teacher_comparison.py",
        "src/ireset/embodied/g1_spec.py",
        "scripts/eval_generation.py",
        "scripts/omniretarget_w1_de_detail.py",
        "scripts/omniretarget_w1_de_finalize.py",
        "scripts/run_w1_bimanual_contact.py",
        "tests/test_w1_bimanual_contact.py",
        "docs/plans/omniretarget_w1_bimanual_contact_plan.md",
        "uv.lock",
    )
    root = Path(project_root).resolve()
    records = {}
    for relative in files:
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise ProtocolError(f"implementation_file_missing_or_symlink:{relative}")
        records[relative] = sha256_file(path)
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return {"files": records, "sha256": hashlib.sha256(canonical).hexdigest()}


def build_packet_document(project_root: Path, *, implementation: Mapping[str, Any] | None = None) -> dict:
    """Prepare immutable packet contents; does not create a cohort/run root."""
    root = Path(project_root).resolve()
    sources = build_source_registration(root)
    impl = dict(implementation or implementation_identity(root))
    if not _is_sha256(impl.get("sha256")) or not isinstance(impl.get("files"), Mapping):
        raise ProtocolError("implementation_identity_invalid")
    plan_path = root / "docs/plans/omniretarget_w1_bimanual_contact_plan.md"
    plan_sha = sha256_file(plan_path)
    source_blob = json.dumps(sources, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {
        "schema": PACKET_SCHEMA, "cohort": COHORT, "status": "review_required",
        "authorized": False, "plan_sha256": plan_sha,
        "source_registration": sources,
        "source_registration_sha256": hashlib.sha256(source_blob).hexdigest(),
        "implementation_sha256": impl["sha256"], "implementation_files": impl["files"],
        "scope": {"demos": list(DEMOS), "methods": list(METHODS), "models": list(MODELS),
                  "paired_variants": ["A", "B"], "frame_slots_per_pass": 4535,
                  "training_updates": 0, "gpu_hours": 0.0,
                  "model_forward_calls": 0, "repair_calls": 0},
        "stage_budgets_s": dict(STAGE_BUDGET_S), "total_budget_s": TOTAL_BUDGET_S,
        "max_artifact_bytes": MAX_ARTIFACT_BYTES, "max_dispatches": MAX_DISPATCHES,
        "expected_rows": 30,
    }


def freeze_packet_document(project_root: Path, path: Path,
                           document: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Create an immutable packet with exclusive semantics; never overwrites."""
    root, path = Path(project_root).resolve(), Path(path).absolute()
    expected_root = root / "derived" / "audit" / COHORT
    if not path.is_relative_to(expected_root) or path.exists() or path.is_symlink():
        raise ProtocolError("packet_path_not_fresh_audit_descendant")
    packet = dict(document or build_packet_document(root))
    if packet.get("schema") != PACKET_SCHEMA or packet.get("cohort") != COHORT:
        raise ProtocolError("packet_document_identity_mismatch")
    packet["status"] = "packet_frozen"
    packet["authorized"] = False
    packet["frozen_wall_time_ns"] = __import__("time").time_ns()
    _atomic_json(path, packet)
    return {"path": str(path.relative_to(root)), "sha256": sha256_file(path),
            "status": packet["status"], "authorized": False}


def verify_registered_artifacts(project_root: Path,
                                doc: Mapping[str, Any]) -> list[str]:
    """Rehash all declared inputs before use; malformed registration fails closed."""
    problems = validate_source_registration(doc)
    if problems:
        return problems
    root = Path(project_root).resolve()
    for role in ("products", "curves", "references"):
        for row in doc["artifacts"][role]:
            path = root / row["path"]
            try:
                resolved = path.resolve(strict=True)
                if (not resolved.is_file() or root not in resolved.parents
                        or any(p.is_symlink() for p in (path, *path.parents) if p != root)):
                    problems.append(f"artifact_missing:{role}:{row['path']}")
                elif sha256_file(resolved) != row["sha256"]:
                    problems.append(f"artifact_hash_mismatch:{role}:{row['path']}")
            except (OSError, RuntimeError):
                problems.append(f"artifact_unreadable:{role}:{row['path']}")
    return problems


def reference_mask_from_intervals(intervals: Sequence[Mapping[str, Any]], T: int,
                                  *, demo: str | None = None) -> np.ndarray:
    if type(T) is not int or T <= 0 or not isinstance(intervals, Sequence):
        raise ProtocolError("reference_interval_input_invalid")
    result = np.zeros(T, dtype=bool)
    used = set()
    for row in intervals:
        if not isinstance(row, Mapping):
            raise ProtocolError("reference_interval_not_mapping")
        start, end, eff, support = row.get("start"), row.get("end"), row.get("eff"), row.get("sup")
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= T
                or eff not in ("left_hand", "right_hand") or support != "object"):
            continue
        key = (eff, start, end)
        if key in used:
            raise ProtocolError("reference_interval_duplicate")
        used.add(key)
        result[start:end] = True
    if demo in DEMOS and not used:
        return result
    return result


def measurement_from_arrays(*, demo: str, method: str, seed: int | None,
                            reference: np.ndarray, left_gap_m: np.ndarray,
                            right_gap_m: np.ndarray, keyframe_penetration_m: np.ndarray,
                            certified_both: np.ndarray, validation: Mapping[str, Any],
                            replacement_witness: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if demo not in DEMOS or method not in METHODS or seed != METHOD_SEED[method]:
        raise ProtocolError("measurement_identity_invalid")
    result = summarize_method(demo, method, seed, reference, left_gap_m,
                             right_gap_m, keyframe_penetration_m,
                             certified_both, validation)
    if replacement_witness is not None:
        if (replacement_witness.get("schema") != f"{SCHEMA}_replacement_witness_v1"
                or replacement_witness.get("arm_joint_names") != list(ARM_JOINT_NAMES)
                or any(replacement_witness.get(k) is not True for k in
                       ("base_equal", "box_equal", "nonarm_joint_equal", "arm_equals_teacher"))):
            raise ProtocolError("replacement_witness_invalid")
        result["replacement_witness"] = dict(replacement_witness)
    return result


def _longest(mask: np.ndarray) -> tuple[int, int | None, int | None]:
    best, best_start, current, start = 0, None, 0, None
    for i, value in enumerate(np.asarray(mask, dtype=bool)):
        if value:
            if current == 0:
                start = i
            current += 1
            if current > best:
                best, best_start = current, start
        else:
            current, start = 0, None
    return best, best_start, (None if best_start is None else best_start + best)


def bimanual_masks(reference_both: np.ndarray, left_gap_m: np.ndarray,
                   right_gap_m: np.ndarray,
                   keyframe_penetration_m: np.ndarray,
                   certified_both: np.ndarray) -> dict[str, np.ndarray]:
    """Frozen strict inequalities/equalities; all arrays share one T axis."""
    ref = np.asarray(reference_both)
    left, right, pen, cert = map(np.asarray, (left_gap_m, right_gap_m,
                                               keyframe_penetration_m,
                                               certified_both))
    if ref.dtype != np.bool_ or cert.dtype != np.bool_:
        raise ProtocolError("contact_masks_must_be_boolean")
    if any(a.ndim != 1 for a in (ref, left, right, pen, cert)):
        raise ProtocolError("contact_inputs_must_be_1d")
    if len({len(a) for a in (ref, left, right, pen, cert)}) != 1:
        raise ProtocolError("contact_length_mismatch")
    if not all(np.isfinite(a).all() for a in (left, right, pen)):
        raise ProtocolError("contact_measurement_nonfinite")
    near = ref & (left < HAND_GAP_M) & (right < HAND_GAP_M)
    effective = near & (pen <= PENETRATION_TOL_M)
    certified = ref & cert
    return {"reference": ref.copy(), "near": near, "effective": effective,
            "certified": certified,
            "effective_and_certified": effective & certified}


def interval_rows(mask: np.ndarray, reference: np.ndarray,
                  fps: int = FPS) -> list[dict[str, Any]]:
    """Return runs separately inside each half-open reference interval."""
    m = np.asarray(mask, dtype=bool)
    r = np.asarray(reference, dtype=bool)
    if m.ndim != 1 or r.shape != m.shape:
        raise ProtocolError("interval_mask_shape_mismatch")
    rows = []
    for interval_index, (ref_start, ref_end) in enumerate(_true_ranges(r)):
        i = ref_start
        while i < ref_end:
            if not m[i]:
                i += 1
                continue
            start = i
            while i < ref_end and m[i]:
                i += 1
            end = i
            rows.append({"reference_interval": interval_index,
                         "reference_start": ref_start, "reference_end": ref_end,
                         "start": start, "end": end, "frames": end - start,
                         "duration_s": (end - start) / fps,
                         "reference_fraction": (end - start) / (ref_end - ref_start)})
    return rows


def _true_ranges(mask: np.ndarray) -> list[tuple[int, int]]:
    values = np.asarray(mask)
    if values.ndim != 1 or values.dtype != np.bool_:
        raise ProtocolError("reference_mask_must_be_1d_bool")
    rows = []
    start = None
    for i, value in enumerate(values):
        if value and start is None:
            start = i
        elif not value and start is not None:
            rows.append((start, i))
            start = None
    if start is not None:
        rows.append((start, len(values)))
    return rows


def summarize_method(demo: str, method: str, seed: int | None,
                     reference: np.ndarray, left_gap_m: np.ndarray,
                     right_gap_m: np.ndarray, keyframe_penetration_m: np.ndarray,
                     certified_both: np.ndarray,
                     validation: Mapping[str, Any]) -> dict[str, Any]:
    masks = bimanual_masks(reference, left_gap_m, right_gap_m,
                           keyframe_penetration_m, certified_both)
    runs = {name: interval_rows(mask, masks["reference"])
            for name, mask in masks.items() if name != "reference"}
    adapt_max = validation.get("penetration_adaptive_max_m")
    if isinstance(adapt_max, bool) or not isinstance(adapt_max, (int, float)) or not math.isfinite(adapt_max):
        raise ProtocolError("adaptive_penetration_missing_or_invalid")
    # Whole-trajectory quality protection is inherited from the frozen D/E
    # evaluator's report; missing keys are not interpreted as success.
    required = ("raw_standard_pass", "checks", "task_max_mpjpe_m",
                "box_ground_penetration_max_m")
    if any(k not in validation for k in required):
        raise ProtocolError("whole_trajectory_validation_incomplete")
    if not isinstance(validation["checks"], Mapping):
        raise ProtocolError("validation_checks_not_mapping")
    if "robot_ground" not in validation["checks"] or "robot_box" not in validation["checks"] or "self" not in validation["checks"]:
        raise ProtocolError("collision_family_missing")
    for family in ("robot_ground", "robot_box", "self"):
        check = validation["checks"][family]
        if not isinstance(check, Mapping) or type(check.get("passed")) is not bool:
            raise ProtocolError(f"collision_family_invalid:{family}")
    reference_frames = int(np.asarray(reference, dtype=bool).sum())
    longest = {}
    for name, values in runs.items():
        chosen = max(values, key=lambda item: item["frames"], default=None)
        longest[name] = (None if reference_frames == 0 else {
            "frames": 0 if chosen is None else chosen["frames"],
            "duration_s": 0.0 if chosen is None else chosen["duration_s"],
            "interval": None if chosen is None else chosen["reference_interval"],
        })
    first_events = {}
    for name, mask in masks.items():
        if name == "reference":
            continue
        first_events[name] = []
        for interval_index, (start, end) in enumerate(_true_ranges(masks["reference"])):
            hits = np.flatnonzero(mask[start:end])
            first_events[name].append({
                "reference_interval": interval_index, "start": start, "end": end,
                "first_frame": None if not len(hits) else start + int(hits[0]),
                "last_frame_exclusive": None if not len(hits) else start + int(hits[-1]) + 1,
            })
    return {
        "demo": demo, "method": method, "seed": seed,
        "reference_frames": reference_frames,
        "counts": {k: int(v.sum()) for k, v in masks.items()},
        "masks": {k: v.tolist() for k, v in masks.items()},
        "longest": longest,
        "intervals": runs,
        "first_events_by_reference_interval": first_events,
        "collision_families": {
            name: {"passed": validation["checks"][name]["passed"],
                  "keyframe_max_m": validation["checks"][name].get("worst"),
                  "adaptive_max_m": validation.get("penetration_details", {})
                  .get("by_kind", {}).get(name, {}).get("max_adaptive_m")}
            for name in ("robot_ground", "robot_box", "self")},
        "first_failure": {
            "robot_strict_frame": validation.get("robot_strict_first_failure_frame"),
            "task_frame": validation.get("task_first_failure_frame"),
            "keyframe_penetration_frame": validation.get("keyframe_penetration_first_failure_frame"),
            "adaptive_penetration_frame": validation.get("adaptive_penetration_first_failure_frame"),
            "seam_frame": validation.get("seam_first_failure_frame"),
        },
        "validation": dict(validation),
    }


def build_counterfactual(scene_a: np.ndarray, teacher_qpos: np.ndarray,
                         joint_names: Sequence[str]) -> tuple[np.ndarray, dict[str, Any]]:
    """Create B and retain an exact, independently checkable replacement witness."""
    a = np.asarray(scene_a)
    teacher = np.asarray(teacher_qpos)
    b = swap_bimanual_arm_qpos(a, teacher, joint_names)
    names = tuple(joint_names)
    arm = np.asarray([names.index(name) for name in ARM_JOINT_NAMES], dtype=int) + 7
    nonarm = np.asarray([i for i in range(7, 36) if i not in set(arm)], dtype=int)
    witness = {
        "schema": f"{SCHEMA}_replacement_witness_v1",
        "frames": int(len(a)), "arm_joint_names": list(ARM_JOINT_NAMES),
        "arm_joint_indices_qpos": arm.tolist(),
        "base_equal": bool(np.array_equal(a[:, :7], b[:, :7])),
        "box_equal": bool(np.array_equal(a[:, 36:43], b[:, 36:43])),
        "nonarm_joint_equal": bool(np.array_equal(a[:, nonarm], b[:, nonarm])),
        "arm_equals_teacher": bool(np.array_equal(b[:, arm], teacher[:, arm])),
        "source_sha256": hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),
        "teacher_sha256": hashlib.sha256(np.ascontiguousarray(teacher).tobytes()).hexdigest(),
        "counterfactual_sha256": hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest(),
    }
    if not all(witness[key] for key in ("base_equal", "box_equal", "nonarm_joint_equal",
                                         "arm_equals_teacher")):
        raise ProtocolError("counterfactual_witness_failed")
    return b, witness


def load_product_arrays(path: Path) -> dict[str, np.ndarray]:
    """Read one already-registered D/E product without enabling pickle."""
    try:
        with np.load(Path(path), allow_pickle=False) as archive:
            arrays = {key: np.asarray(archive[key]).copy() for key in archive.files}
    except (OSError, ValueError, TypeError) as exc:
        raise ProtocolError(f"product_archive_unreadable:{Path(path).name}") from exc
    required = {"root", "joints", "scene"}
    if not required <= set(arrays):
        raise ProtocolError("product_required_array_missing")
    root, joints, scene = arrays["root"], arrays["joints"], arrays["scene"]
    if (root.ndim != 2 or root.shape[1] != 7 or joints.ndim != 2 or joints.shape[1] != 29
            or scene.shape != (len(root), 43) or len(joints) != len(root)
            or not all(np.isfinite(x).all() for x in (root, joints, scene))):
        raise ProtocolError("product_array_shape_or_finite_invalid")
    if not np.array_equal(scene[:, :7], root) or not np.array_equal(scene[:, 7:36], joints):
        raise ProtocolError("product_scene_arrays_disagree")
    if not np.array_equal(scene[:, 36:43], arrays.get("target_box", scene[:, 36:43])):
        raise ProtocolError("product_box_binding_invalid")
    return arrays


def build_counterfactual_from_products(model_product: Path, teacher_product: Path,
                                       joint_names: Sequence[str]) -> tuple[np.ndarray, dict[str, Any]]:
    """Load A and Teacher products, then construct B without smoothing or retiming."""
    model = load_product_arrays(model_product)
    teacher = load_product_arrays(teacher_product)
    if model["scene"].shape != teacher["scene"].shape:
        raise ProtocolError("paired_product_shape_mismatch")
    if not np.array_equal(model["scene"][:, 36:43], teacher["scene"][:, 36:43]):
        raise ProtocolError("paired_target_box_not_bitwise_equal")
    return build_counterfactual(model["scene"], teacher["scene"], joint_names)


def swap_bimanual_arm_qpos(model_qpos: np.ndarray,
                           teacher_qpos: np.ndarray,
                           joint_names: Sequence[str]) -> np.ndarray:
    """Construct B by replacing exactly the 14 named arm angles, framewise."""
    a, teacher = np.asarray(model_qpos), np.asarray(teacher_qpos)
    names = tuple(joint_names)
    if a.ndim != 2 or teacher.shape != a.shape or a.shape[1] != 43:
        raise ProtocolError("qpos_shape_mismatch")
    if not np.isfinite(a).all() or not np.isfinite(teacher).all():
        raise ProtocolError("qpos_nonfinite")
    if len(names) != 29 or len(set(names)) != 29:
        raise ProtocolError("joint_roster_invalid")
    from ireset.embodied.g1_spec import JOINT_NAMES
    if names != tuple(JOINT_NAMES):
        raise ProtocolError("joint_roster_not_locked_order")
    indices = [names.index(name) for name in ARM_JOINT_NAMES]
    if len(indices) != 14 or len(set(indices)) != 14:
        raise ProtocolError("arm_joint_roster_mismatch")
    out = a.copy()
    out[:, 7 + np.asarray(indices)] = teacher[:, 7 + np.asarray(indices)]
    changed = np.ones(29, dtype=bool)
    changed[np.asarray(indices)] = False
    if not np.array_equal(out[:, :7], a[:, :7]) or not np.array_equal(out[:, 36:], a[:, 36:]) or not np.array_equal(out[:, 7:36][:, changed], a[:, 7:36][:, changed]):
        raise ProtocolError("counterfactual_changed_non_arm_state")
    if not np.array_equal(out[:, 7 + np.asarray(indices)], teacher[:, 7 + np.asarray(indices)]):
        raise ProtocolError("counterfactual_teacher_arm_not_exact")
    return out


def verify_unaffected_collision_pairs(
    model: Any, geom_pairs: Sequence[tuple[int, int]],
    arm_joint_ids: set[int], distances_a: Mapping[tuple[int, int], np.ndarray],
    distances_b: Mapping[tuple[int, int], np.ndarray], *, atol: float = 0.0,
) -> dict[str, Any]:
    """Identify and bitwise-check pairs outside the 14-joint influence set.

    Body ancestry determines kinematic influence. The floating base is fixed
    between A/B, so only the named arm joints enter this classification.
    """
    def influenced(geom_id: int) -> bool:
        body = int(model.geom_bodyid[geom_id])
        while body > 0:
            first = int(model.body_jntadr[body])
            count = int(model.body_jntnum[body])
            if any(int(model.jnt_type[j]) != 0 and j in arm_joint_ids
                   for j in range(first, first + count)):
                return True
            body = int(model.body_parentid[body])
        return False

    checked, discrepancies, unaffected = [], [], []
    for pair in geom_pairs:
        p = tuple(map(int, pair))
        if p not in distances_a or p not in distances_b:
            raise ProtocolError("collision_pair_distance_missing")
        if not influenced(p[0]) and not influenced(p[1]):
            unaffected.append(p)
            a, b = np.asarray(distances_a[p]), np.asarray(distances_b[p])
            if a.shape != b.shape or not np.array_equal(a, b):
                discrepancies.append(p)
            checked.append(p)
    return {"unaffected_pairs": [list(p) for p in unaffected],
            "checked_pairs": [list(p) for p in checked],
            "discrepancies": [list(p) for p in discrepancies],
            "passed": not discrepancies}


def collision_pair_influence(model: Any, geom_pairs: Sequence[tuple[int, int, str]],
                             joint_names: Sequence[str]) -> dict[str, bool]:
    """Map each registered collision geom-pair to arm-joint influence.

    A joint affects geoms on its body and all descendants. Floating-base
    motion is held fixed between A and B and is intentionally not part of the
    replacement influence set.
    """
    names = tuple(joint_names)
    if len(names) != 29 or len(set(names)) != 29:
        raise ProtocolError("joint_roster_invalid")
    if names != tuple(__import__("ireset.embodied.g1_spec", fromlist=["JOINT_NAMES"]).JOINT_NAMES):
        raise ProtocolError("joint_roster_not_locked_order")
    arm_ids = set()
    for name in ARM_JOINT_NAMES:
        jid = int(__import__("mujoco").mj_name2id(
            model, __import__("mujoco").mjtObj.mjOBJ_JOINT, name))
        if jid < 0:
            raise ProtocolError(f"locked_arm_joint_missing:{name}")
        arm_ids.add(jid)
    if len(arm_ids) != 14:
        raise ProtocolError("locked_arm_joint_ids_not_unique")

    def body_influenced(body_id: int) -> bool:
        body = int(body_id)
        while body > 0:
            start, count = int(model.body_jntadr[body]), int(model.body_jntnum[body])
            if any(joint in arm_ids for joint in range(start, start + count)):
                return True
            body = int(model.body_parentid[body])
        return False

    out = {}
    for ga, gb, kind in geom_pairs:
        ga, gb = int(ga), int(gb)
        na = __import__("mujoco").mj_id2name(
            model, __import__("mujoco").mjtObj.mjOBJ_GEOM, ga) or str(ga)
        nb = __import__("mujoco").mj_id2name(
            model, __import__("mujoco").mjtObj.mjOBJ_GEOM, gb) or str(gb)
        key = f"{kind}:{na}|{nb}"
        if key in out:
            raise ProtocolError("collision_pair_identity_duplicate")
        out[key] = (body_influenced(int(model.geom_bodyid[ga]))
                    or body_influenced(int(model.geom_bodyid[gb])))
    return out


def unaffected_invalid_mask(keyframe_violations: Sequence[Mapping[str, Any]],
                            pair_influenced: Mapping[str, bool], T: int) -> np.ndarray:
    mask = np.zeros(T, dtype=bool)
    for item in keyframe_violations:
        if not isinstance(item, Mapping):
            raise ProtocolError("keyframe_violation_not_mapping")
        frame, pair, depth = item.get("frame"), item.get("pair"), item.get("penetration_m")
        if (type(frame) is not int or not 0 <= frame < T
                or pair not in pair_influenced or pair_influenced[pair] is not False
                or isinstance(depth, bool) or not isinstance(depth, (int, float))
                or not math.isfinite(depth) or depth <= PENETRATION_TOL_M):
            continue
        mask[frame] = True
    return mask


def verify_unaffected_pair_digests(influence: Mapping[str, bool],
                                   digest_a: Mapping[str, str],
                                   digest_b: Mapping[str, str]) -> dict[str, Any]:
    """Verify the complete digest contract for unaffected collision pairs.

    The digest maps intentionally contain only pairs classified as unaffected;
    influenced pairs are not required to have equal distances.  Both maps must
    nevertheless have the exact same key set, and the influence mapping is
    type-strict so ``0``/``1`` cannot silently change the denominator.
    """
    problems: list[str] = []
    if not isinstance(influence, Mapping) or not influence:
        return {"unaffected_pair_count": 0, "checked_pairs": [],
                "missing_pairs": [], "mismatches": [], "extra_pairs": [],
                "invalid_pairs": [], "problems": ["influence_not_nonempty_mapping"],
                "passed": False}
    influence_keys = set(influence)
    invalid_influence = sorted(
        str(key) for key, value in influence.items()
        if not isinstance(key, str) or type(value) is not bool
    )
    if invalid_influence:
        problems.append("influence_mapping_invalid")
    unaffected = sorted(key for key, value in influence.items()
                       if isinstance(key, str) and value is False)
    expected = set(unaffected)

    maps = {"a": digest_a, "b": digest_b}
    invalid_pairs: list[str] = []
    map_keys: dict[str, set[str]] = {}
    for label, digests in maps.items():
        if not isinstance(digests, Mapping):
            problems.append(f"digest_{label}_not_mapping")
            map_keys[label] = set()
            continue
        map_keys[label] = set(digests)
        for key, value in digests.items():
            if (not isinstance(key, str) or not isinstance(value, str)
                    or not value):
                invalid_pairs.append(str(key))
        if map_keys[label] - expected:
            problems.append(f"digest_{label}_key_set_drift")
    missing = sorted((expected - map_keys["a"]) | (expected - map_keys["b"]))
    extra = sorted((map_keys["a"] | map_keys["b"]) - expected, key=str)
    if missing:
        problems.append("digest_missing_unaffected_pair")
    if extra:
        problems.append("digest_extra_or_influenced_pair")
    if invalid_pairs:
        problems.append("digest_value_invalid")
    if map_keys["a"] != map_keys["b"]:
        problems.append("digest_key_sets_disagree")
    mismatches = [key for key in unaffected
                  if key in map_keys["a"] and key in map_keys["b"]
                  and digest_a[key] != digest_b[key]]
    if mismatches:
        problems.append("digest_value_mismatch")
    # Keep the legacy, useful per-pair fields while exposing all structural
    # failures to callers that need a fail-closed completion decision.
    return {"unaffected_pair_count": len(unaffected), "checked_pairs": unaffected,
            "missing_pairs": missing, "mismatches": mismatches,
            "extra_pairs": extra, "invalid_pairs": sorted(set(invalid_pairs)),
            "influence_keys": sorted(influence_keys) if not invalid_influence else [],
            "problems": sorted(set(problems)),
            "passed": not problems}


def build_pair_evidence(influence: Mapping[str, bool],
                        digest_a: Mapping[str, str],
                        digest_b: Mapping[str, str]) -> dict[str, Any]:
    """Build the immutable, independently verifiable pair-evidence block."""
    checked = verify_unaffected_pair_digests(influence, digest_a, digest_b)
    return {"schema": f"{SCHEMA}_pair_evidence_v1",
            "influence": {str(k): v for k, v in sorted(influence.items())},
            "digest_a": dict(sorted(digest_a.items())) if isinstance(digest_a, Mapping) else digest_a,
            "digest_b": dict(sorted(digest_b.items())) if isinstance(digest_b, Mapping) else digest_b,
            **checked}


def verify_pair_evidence(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a serialized pair-evidence block without trusting its summary."""
    if not isinstance(evidence, Mapping):
        return {"passed": False, "problems": ["pair_evidence_not_mapping"]}
    required = {"schema", "influence", "digest_a", "digest_b",
                "unaffected_pair_count", "checked_pairs", "missing_pairs",
                "mismatches", "extra_pairs", "invalid_pairs", "influence_keys",
                "problems", "passed"}
    problems = []
    if evidence.get("schema") != f"{SCHEMA}_pair_evidence_v1":
        problems.append("pair_evidence_schema_mismatch")
    if set(evidence) != required:
        problems.append("pair_evidence_extra_fields")
    checked = verify_unaffected_pair_digests(
        evidence.get("influence"), evidence.get("digest_a"), evidence.get("digest_b"))
    problems.extend(checked["problems"])
    for name in ("unaffected_pair_count", "checked_pairs", "missing_pairs", "mismatches",
                 "extra_pairs", "invalid_pairs", "influence_keys"):
        if name in evidence and evidence[name] != checked[name]:
            problems.append(f"pair_evidence_{name}_drift")
    if evidence.get("problems") != checked["problems"]:
        problems.append("pair_evidence_problems_drift")
    if evidence.get("passed") is not checked["passed"]:
        problems.append("pair_evidence_pass_flag_drift")
    return {**checked, "problems": sorted(set(problems)),
            "passed": not problems}


def theoretical_continuous_upper_bound(reference: np.ndarray,
                                       invalid_arm_independent: np.ndarray,
                                       fps: int = FPS) -> dict[str, Any]:
    ref, invalid = np.asarray(reference), np.asarray(invalid_arm_independent)
    if ref.dtype != np.bool_ or invalid.dtype != np.bool_ or ref.shape != invalid.shape:
        raise ProtocolError("upper_bound_mask_contract")
    possible = ref & ~invalid
    length, start, end = _longest(possible)
    interval_bounds = []
    for index, (a, b) in enumerate(_true_ranges(ref)):
        local_len, local_start, local_end = _longest(possible[a:b])
        interval_bounds.append({"interval": index, "reference_start": a,
                                "reference_end": b, "frames": local_len,
                                "start": None if local_start is None else a + local_start,
                                "end": None if local_end is None else a + local_end,
                                "duration_s": local_len / fps,
                                "reference_fraction": local_len / (b - a)})
    return {"frames": length, "start": start, "end": end,
            "duration_s": length / fps,
            "intervals": interval_bounds,
            "reference_frames": int(ref.sum()),
            "valid_frame_theoretical_max_fraction":
                (length / int(ref.sum()) if ref.any() else None)}


def paired_effects(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    if a.get("demo") != b.get("demo") or a.get("method") != b.get("method"):
        raise ProtocolError("pair_identity_mismatch")
    result = {}
    applicable = a.get("reference_frames")
    if type(applicable) is not int or b.get("reference_frames") != applicable:
        raise ProtocolError("pair_reference_denominator_mismatch")
    result["applicable"] = applicable > 0
    for level in ("near", "effective", "certified", "effective_and_certified"):
        av_doc = a.get("longest", {}).get(level)
        bv_doc = b.get("longest", {}).get(level)
        if applicable == 0:
            result[level] = None
            continue
        av = av_doc.get("frames") if isinstance(av_doc, Mapping) else None
        bv = bv_doc.get("frames") if isinstance(bv_doc, Mapping) else None
        if type(av) is not int or type(bv) is not int:
            raise ProtocolError("paired_metric_missing")
        result[level] = {"a_frames": av, "b_frames": bv, "delta_frames": bv - av,
                         "a_duration_s": av / FPS, "b_duration_s": bv / FPS}
    return {"demo": a["demo"], "method": a["method"], **result}


def strict_protection_problems(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """No newly failed strict family and no task pass may regress to failure."""
    if a.get("demo") != b.get("demo") or a.get("method") != b.get("method"):
        return ["strict_pair_identity_mismatch"]
    a_validation, b_validation = a.get("validation"), b.get("validation")
    if not isinstance(a_validation, Mapping) or not isinstance(b_validation, Mapping):
        return ["strict_validation_missing"]
    a_checks, b_checks = a_validation.get("checks"), b_validation.get("checks")
    if not isinstance(a_checks, Mapping) or not isinstance(b_checks, Mapping):
        return ["strict_checks_missing"]
    if set(a_checks) != set(b_checks):
        return ["strict_check_denominator_mismatch"]
    if (any(not isinstance(value, Mapping) for value in a_checks.values())
            or any(not isinstance(value, Mapping) for value in b_checks.values())):
        return ["strict_checks_malformed"]
    problems = [f"new_strict_failure:{name}" for name, row in b_checks.items()
                if row.get("passed") is False and a_checks[name].get("passed") is True]
    task_a = a_validation.get("task_gate_pass")
    task_b = b_validation.get("task_gate_pass")
    if task_a is None or task_b is None:
        problems.append("task_gate_missing")
    elif task_a is True and task_b is False:
        problems.append("task_pass_regressed")
    return problems


def classify_diagnostic(pairs: Sequence[Mapping[str, Any]],
                       all_strict_protections_pass: bool,
                       verifier_passed: bool) -> str:
    """Apply the registered 3/4 directional rule without changing it."""
    if not verifier_passed or len(pairs) != 12:
        return "incomplete"
    by_model = {m: [p for p in pairs if p["method"] == m] for m in MODELS}
    for method, rows in by_model.items():
        applicable = [p for p in rows if p.get("applicable") is True]
        if len(rows) != 6 or len(applicable) != 4:
            return "incomplete"
    enough = all(
        sum(p["effective"]["delta_frames"] > 0 for p in rows if p["applicable"]) >= 3
        and all(p["effective"]["delta_frames"] >= 0 for p in rows if p["applicable"])
        for rows in by_model.values())
    if not enough:
        return "attribution_insufficient"
    cert_enough = all(
        sum(p["effective_and_certified"]["delta_frames"] > 0
            for p in rows if p["applicable"]) >= 3
        and all(p["effective_and_certified"]["delta_frames"] >= 0
                for p in rows if p["applicable"])
        for rows in by_model.values())
    return ("bimanual_arm_local_effect_supported" if cert_enough and all_strict_protections_pass
            else "effective_contact_only_or_protection_failed")


def expected_measurement_keys() -> set[tuple[str, str, str]]:
    keys = {(demo, method, "A") for demo in DEMOS for method in METHODS}
    keys.update((demo, method, "B") for demo in DEMOS for method in MODELS)
    return keys


def validate_measurement_matrix(records: Sequence[Mapping[str, Any]]) -> list[str]:
    problems = []
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        return ["measurement_rows_not_sequence"]
    keys = []
    by_key = {}
    b_rows_with_pair_evidence = []
    for i, row in enumerate(records):
        if not isinstance(row, Mapping):
            problems.append(f"measurement_row_not_mapping:{i}")
            continue
        demo, method, variant = row.get("demo"), row.get("method"), row.get("variant")
        if demo not in DEMOS or method not in METHODS or variant not in ("A", "B"):
            problems.append(f"measurement_row_identity_invalid:{i}")
            continue
        if variant == "B" and method not in MODELS:
            problems.append(f"teacher_counterfactual_forbidden:{i}")
            continue
        key = (demo, method, variant)
        keys.append(key)
        by_key[key] = row
        measurement = row.get("measurement")
        if (not isinstance(measurement, Mapping)
                or measurement.get("demo") != demo or measurement.get("method") != method
                or measurement.get("seed") != METHOD_SEED[method]):
            problems.append(f"measurement_payload_identity_mismatch:{i}")
        if variant == "B" and not isinstance(row.get("replacement_witness"), Mapping):
            problems.append(f"replacement_witness_missing:{i}")
        if variant == "B" and "pair_evidence" in row:
            b_rows_with_pair_evidence.append((i, row))
    expected = expected_measurement_keys()
    if set(keys) != expected or len(keys) != len(expected):
        problems.append("measurement_key_multiset_mismatch")
    # Once a worker emits detail evidence, every B row must carry and pass the
    # same independently verifiable block.  Legacy synthetic fixtures that do
    # not exercise detail evidence remain valid and do not opt into this mode.
    pair_mode = bool(b_rows_with_pair_evidence)
    if pair_mode:
        for index, row in enumerate(records):
            if not isinstance(row, Mapping) or row.get("variant") != "B":
                continue
            if "pair_evidence" not in row:
                problems.append(f"pair_evidence_missing:{index}")
                continue
            checked = verify_pair_evidence(row["pair_evidence"])
            problems.extend(f"pair_evidence:{index}:{p}" for p in checked["problems"])
    for demo in DEMOS:
        for model in MODELS:
            a, b = by_key.get((demo, model, "A")), by_key.get((demo, model, "B"))
            if a is None or b is None:
                continue
            ma, mb = a.get("measurement"), b.get("measurement")
            if not isinstance(ma, Mapping) or not isinstance(mb, Mapping):
                continue
            if ma.get("reference_frames") != mb.get("reference_frames"):
                problems.append(f"paired_reference_denominator_mismatch:{demo}:{model}")
            problems.extend(f"{demo}:{model}:{p}"
                            for p in strict_protection_problems(ma, mb))
    return problems


def _compare_tree(recorded: Any, fresh: Any, path: str = "measurement",
                  *, atol: float = 1e-12, rtol: float = 1e-12) -> list[str]:
    if isinstance(fresh, Mapping):
        if not isinstance(recorded, Mapping) or set(recorded) != set(fresh):
            return [f"{path}:fields_mismatch"]
        return [problem for key in sorted(fresh)
                for problem in _compare_tree(recorded[key], fresh[key], f"{path}.{key}",
                                            atol=atol, rtol=rtol)]
    if isinstance(fresh, (list, tuple)):
        if not isinstance(recorded, (list, tuple)) or len(recorded) != len(fresh):
            return [f"{path}:length_mismatch"]
        return [problem for i, (a, b) in enumerate(zip(recorded, fresh))
                for problem in _compare_tree(a, b, f"{path}[{i}]", atol=atol, rtol=rtol)]
    if fresh is None or isinstance(fresh, (str, bool, int)):
        return [] if type(recorded) is type(fresh) and recorded == fresh else [f"{path}:value_mismatch"]
    if isinstance(fresh, float):
        if (not math.isfinite(fresh) or isinstance(recorded, bool)
                or not isinstance(recorded, (int, float)) or not math.isfinite(recorded)
                or abs(recorded - fresh) > atol + rtol * abs(fresh)):
            return [f"{path}:numeric_mismatch"]
        return []
    return [] if type(recorded) is type(fresh) and recorded == fresh else [f"{path}:value_mismatch"]


def _strict_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def validate_authorization(auth: Mapping[str, Any], packet_sha256: str,
                           implementation_sha256: str) -> list[str]:
    problems = []
    if auth.get("schema") != f"{SCHEMA}_authorization_v1":
        problems.append("authorization_schema")
    if auth.get("cohort") != COHORT or auth.get("authorized") is not True:
        problems.append("authorization_not_active")
    if auth.get("packet_sha256") != packet_sha256:
        problems.append("authorization_packet_mismatch")
    if not _is_sha256(auth.get("plan_sha256")):
        problems.append("authorization_plan_identity_missing")
    if auth.get("implementation_sha256") != implementation_sha256:
        problems.append("authorization_implementation_mismatch")
    if type(auth.get("dispatches")) is not int or auth.get("dispatches") != 1 \
            or type(auth.get("training_updates")) is not int or auth.get("training_updates") != 0:
        problems.append("authorization_call_contract")
    if any(type(auth.get(key)) not in (int, float) or isinstance(auth.get(key), bool)
           or auth.get(key) != 0 for key in ("gpu_hours", "model_forward_calls", "repair_calls")):
        problems.append("authorization_zero_call_contract")
    checklist = auth.get("checklist")
    if (not isinstance(checklist, Mapping) or set(checklist) != set(CHECKLIST_FIELDS)
            or any(checklist.get(key) is not True for key in CHECKLIST_FIELDS)):
        problems.append("authorization_checklist_incomplete")
    nonce = auth.get("nonce")
    if not isinstance(nonce, str) or len(nonce) < 24:
        problems.append("authorization_nonce_invalid")
    budgets = auth.get("stage_budgets_s")
    if not _same_json(budgets, STAGE_BUDGET_S):
        problems.append("authorization_budget_mismatch")
    if (type(auth.get("total_budget_s")) not in (int, float)
            or isinstance(auth.get("total_budget_s"), bool)
            or auth.get("total_budget_s") != TOTAL_BUDGET_S
            or type(auth.get("max_artifact_bytes")) is not int
            or auth.get("max_artifact_bytes") != MAX_ARTIFACT_BYTES):
        problems.append("authorization_cap_mismatch")
    return problems


def _atomic_json(path: Path, doc: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(doc, sort_keys=True, indent=2, allow_nan=False).encode()
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.link(temp_name, path)  # never overwrite a consumed authorization/root
        dfd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _replace_json(path: Path, doc: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(doc, sort_keys=True, indent=2, allow_nan=False).encode()
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
        dfd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def execute_authorized_packet(*, project_root: Path, packet_path: Path,
                              authorization_path: Path, run_root: Path,
                              worker: Callable[[Path, Mapping[str, Any], Callable[[str], None]], Mapping[str, Any]],
                              clock: Callable[[], float] = __import__("time").monotonic) -> dict[str, Any]:
    """Fail-closed single dispatch wrapper. Worker is injected by the CLI.

    No executor may create/claim a run directory until the external one-shot
    authorization, source hashes and unique empty root have passed.
    """
    root = Path(project_root).resolve()
    packet_path, auth_path, run_root = map(Path, (packet_path, authorization_path, run_root))
    if not packet_path.is_file() or not auth_path.is_file():
        raise ProtocolError("packet_or_authorization_missing")
    packet_sha = sha256_file(packet_path)
    packet = _read_json_object(packet_path)
    auth = _read_json_object(auth_path)
    if (packet.get("schema") != PACKET_SCHEMA or packet.get("cohort") != COHORT
            or packet.get("status") != "packet_frozen" or packet.get("authorized") is not False):
        raise ProtocolError("packet_schema_or_cohort_mismatch")
    expected_scope = {
        "demos": list(DEMOS), "methods": list(METHODS), "models": list(MODELS),
        "paired_variants": ["A", "B"], "frame_slots_per_pass": 4535,
        "training_updates": 0, "gpu_hours": 0.0,
        "model_forward_calls": 0, "repair_calls": 0,
    }
    if packet.get("scope") != expected_scope:
        raise ProtocolError("packet_scope_drift")
    if (packet.get("stage_budgets_s") != STAGE_BUDGET_S
            or packet.get("total_budget_s") != TOTAL_BUDGET_S
            or packet.get("max_artifact_bytes") != MAX_ARTIFACT_BYTES
            or packet.get("max_dispatches") != MAX_DISPATCHES
            or packet.get("expected_rows") != 30):
        raise ProtocolError("packet_budget_or_denominator_drift")
    implementation = packet.get("implementation_sha256")
    if not _is_sha256(implementation):
        raise ProtocolError("implementation_identity_missing")
    problems = validate_authorization(auth, packet_sha, implementation)
    problems += validate_source_registration(packet.get("source_registration", {}))
    if (auth.get("plan_sha256") != packet.get("plan_sha256")
            or auth.get("source_registration_sha256") != packet.get("source_registration_sha256")):
        problems.append("authorization_source_binding_mismatch")
    if auth.get("stage_budgets_s") != STAGE_BUDGET_S:
        problems.append("authorization_stage_budget_mismatch")
    current_impl = implementation_identity(root)
    if packet.get("implementation_files") != current_impl["files"]:
        problems.append("implementation_files_drift")
    plan_path = root / "docs/plans/omniretarget_w1_bimanual_contact_plan.md"
    if packet.get("plan_sha256") != sha256_file(plan_path):
        problems.append("plan_identity_drift")
    source_blob = json.dumps(packet.get("source_registration"), sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(source_blob).hexdigest() != packet.get("source_registration_sha256"):
        problems.append("source_registration_digest_mismatch")
    problems += verify_registered_artifacts(root, packet.get("source_registration", {}))
    if problems:
        raise ProtocolError("preflight:" + ",".join(problems))

    run_root = run_root.absolute()
    cohort_root = run_root.parent
    expected_parent = root / "derived" / "experiments" / "omniretarget_first"
    if (cohort_root.name != COHORT or cohort_root.parent.resolve() != expected_parent.resolve()
            or cohort_root.exists() or run_root.exists()):
        raise ProtocolError("cohort_or_run_root_not_fresh")
    if not run_root.is_relative_to(expected_parent):
        raise ProtocolError("run_root_outside_registered_experiment_root")
    t0 = clock()
    # The exclusive cohort claim is created only after authorization and all
    # source/code identities pass. A crash after this point consumes the run.
    cohort_root.mkdir(parents=True, exist_ok=False)
    _atomic_json(cohort_root / "dispatch.claim.json", {
        "schema": f"{SCHEMA}_dispatch_claim_v1", "cohort": COHORT,
        "packet_sha256": packet_sha, "authorization_sha256": sha256_file(auth_path),
        "claimed_monotonic": t0, "dispatches": 1, "training_updates": 0,
    })
    run_root.mkdir(parents=False, exist_ok=False)
    ledger = {"schema": f"{SCHEMA}_ledger_v1", "cohort": COHORT,
              "packet_sha256": packet_sha, "authorization_sha256": sha256_file(auth_path),
              "status": "running", "started_monotonic": t0,
              "training_updates": 0, "dispatches": 1, "stages": [],
              "measured_wall_s": None}
    _atomic_json(run_root / "ledger.json", ledger)
    stage_order = tuple(STAGE_BUDGET_S)
    last_stage_end = t0

    def stage_charge(name: str, start: float) -> None:
        nonlocal last_stage_end
        now = clock()
        if (isinstance(start, bool) or not isinstance(start, (int, float))
                or not math.isfinite(start) or start < last_stage_end or start > now):
            raise ProtocolError(f"stage_clock_invalid:{name}")
        elapsed = now - start
        index = len(ledger["stages"])
        if index >= len(stage_order) or name != stage_order[index]:
            raise ProtocolError(f"stage_order_or_duplicate:{name}")
        if (not math.isfinite(elapsed) or elapsed < 0
                or elapsed > STAGE_BUDGET_S[name]):
            raise ProtocolError(f"stage_budget_exceeded:{name}")
        ledger["stages"].append({"stage": name, "elapsed_s": elapsed})
        ledger["measured_wall_s"] = now - t0
        if ledger["measured_wall_s"] > TOTAL_BUDGET_S:
            raise ProtocolError("total_budget_exceeded")
        _replace_json(run_root / "ledger.json", ledger)
        last_stage_end = clock()

    failure = None
    try:
        report = worker(run_root, packet, stage_charge)
        if (not isinstance(report, Mapping) or report.get("training_updates") != 0
                or report.get("expected_rows") != 30 or report.get("processed_rows") != 30
                or not isinstance(report.get("independent_verification"), Mapping)
                or report["independent_verification"].get("complete") is not True):
            raise ProtocolError("worker_result_invalid_or_updates_nonzero")
        if tuple(row.get("stage") for row in ledger["stages"]) != stage_order:
            raise ProtocolError("worker_stage_ledger_incomplete")
        total_bytes = sum(p.stat().st_size for p in run_root.rglob("*") if p.is_file())
        if total_bytes > MAX_ARTIFACT_BYTES:
            raise ProtocolError("artifact_budget_exceeded")
        ledger["result"] = dict(report)
        ledger["status"] = "complete"
    except BaseException as exc:
        failure = exc
        ledger["status"] = "incomplete"
        ledger["failure"] = f"{type(exc).__name__}:{exc}"
    reserve = 1.0
    sealed = False
    for attempt in range(4):
        observed = clock() - t0
        ledger["measured_wall_s"] = observed + reserve
        ledger["seal_attempt"] = attempt + 1
        ledger["seal_tail_reserve_s"] = reserve
        ledger["authorization_consumed"] = True
        if ledger["measured_wall_s"] > TOTAL_BUDGET_S:
            ledger["status"] = "incomplete"
            ledger["failure"] = ledger.get("failure", "return_budget_exceeded")
            break
        final_path = run_root / "ledger.final.json"
        try:
            if final_path.exists():
                _replace_json(final_path, ledger)
            else:
                _atomic_json(final_path, ledger)
        except OSError as exc:
            ledger["status"] = "incomplete"
            ledger["failure"] = f"final_ledger_write:{type(exc).__name__}"
            break
        post = clock() - t0
        if post <= ledger["measured_wall_s"]:
            sealed = True
            break
        reserve = max(reserve * 2.0, post - observed + 1.0)
    if not sealed:
        ledger["status"] = "incomplete"
        ledger["cost_coverage_unproven"] = True
        ledger["failure"] = ledger.get("failure", "seal_tail_reserve_unverifiable")
        ledger["measured_wall_s"] = max(float(ledger.get("measured_wall_s") or 0.0),
                                         clock() - t0)
        try:
            final_path = run_root / "ledger.final.json"
            if final_path.exists():
                _replace_json(final_path, ledger)
            else:
                _atomic_json(final_path, ledger)
        except OSError:
            pass
    if failure is not None:
        raise failure
    if not sealed or ledger["status"] != "complete":
        raise ProtocolError("execution_incomplete_or_return_uncovered")
    return ledger


def independent_verify(records: Sequence[Mapping[str, Any]],
                       reevaluate: Callable[[Mapping[str, Any]], Mapping[str, Any]]) -> dict[str, Any]:
    """Fresh evaluator callback over all 30 sealed A/B/Teacher records."""
    expected = expected_measurement_keys()
    keys, mismatches = [], []
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        return {"complete": False, "expected_rows": len(expected), "observed_rows": 0,
                "key_multiset_passed": False, "matrix_problems": ["records_not_sequence"],
                "mismatches": []}
    for index, row in enumerate(records):
        if not isinstance(row, Mapping):
            mismatches.append({"index": index, "problem": "record_not_mapping"})
            continue
        key = (row.get("demo"), row.get("method"), row.get("variant"))
        if not all(isinstance(part, str) for part in key):
            mismatches.append({"index": index, "problem": "record_key_invalid"})
            continue
        keys.append(key)
        try:
            fresh = reevaluate(row)
        except Exception as exc:  # damaged evidence becomes incomplete
            mismatches.append({"key": list(key), "problem": f"replay_error:{type(exc).__name__}"})
            continue
        mismatches.extend({"key": list(key), "problem": p}
                          for p in _compare_tree(row.get("measurement"), fresh))
    complete_keys = set(keys) == expected and len(keys) == len(expected)
    matrix_problems = validate_measurement_matrix(records)
    return {"complete": complete_keys and not mismatches,
            "expected_rows": len(expected), "observed_rows": len(keys),
            "key_multiset_passed": complete_keys, "matrix_problems": matrix_problems,
            "mismatches": mismatches,
            "complete": complete_keys and not mismatches and not matrix_problems}
