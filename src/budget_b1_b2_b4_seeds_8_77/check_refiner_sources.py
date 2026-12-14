#!/usr/bin/env python3
"""Read explicitly evidenced MAIN source/receipt paths and write a separate report.

Standard library only. Never imports research code, opens a checkpoint, discovers
files recursively, starts a process, changes a source, or touches GPU state.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import sys


EXPECTED = {
    "ch5_common.py": "fb9559c905210f83693bfd0190394d79c5c549482ef8ca59c2e78d69ebfd327e",
    "ch5_vendor/test8_original.py": "9df5d48ab150c77df8b05074374bcfbe9dee49def83648235b94d41cd9576ab6",
    "ch5_vendor/segment_graph_original.py": "17fae45921bf966613a7053dd8e8fcf0a8a6bc28f12359e46f1d0fdb2d6b601e",
}
PACKAGE = Path(__file__).resolve().parent
REPORT_FOLDER = "exp_REFINER_HASH_CHECK_v2"
MAX_INPUT_BYTES = 8 * 1024 * 1024


def file_read(path):
    """Read one regular file; no glob, traversal, source import or write."""
    path = Path(path)
    record = {"path": str(path), "status": "unconfirmed"}
    try:
        before = path.stat()
        if not stat.S_ISREG(before.st_mode):
            record.update(status="not_regular_file")
            return record, None
        if before.st_size > MAX_INPUT_BYTES:
            record.update(status="over_size_limit", size_bytes=before.st_size)
            return record, None
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            data = stream.read(MAX_INPUT_BYTES + 1)
            ended = os.fstat(stream.fileno())
        after = path.stat()
        stamp = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
        stable = stamp(before) == stamp(opened) == stamp(ended) == stamp(after)
        stable = stable and len(data) == before.st_size
        record.update(
            status="read" if stable else "changed_during_read",
            resolved_path=str(path.resolve()), size_bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(), stable_during_read=stable,
            modified_utc=datetime.fromtimestamp(before.st_mtime, timezone.utc).isoformat(),
        )
        return record, data if stable else None
    except FileNotFoundError:
        record.update(status="missing")
    except OSError as error:
        record.update(status="unreadable", error_type=type(error).__name__,
                      error_errno=error.errno)
    return record, None


def source_check(path, expected):
    record, data = file_read(path)
    record["expected_sha256"] = expected
    if data is not None:
        record["status"] = "match" if record["sha256"] == expected else "mismatch"
    return record


def checked_relative(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Provenance contains a non-relative input path.")
    return root / relative


def json_input(path):
    record, data = file_read(path)
    if data is None:
        return record, None
    try:
        value = json.loads(data)
        if not isinstance(value, dict):
            raise ValueError("Expected JSON object")
        return record, value
    except (ValueError, UnicodeError) as error:
        record.update(status="invalid_json", error_type=type(error).__name__)
        return record, None


def historical_check(root, spec, evaluator_sha):
    identity_record, identity = json_input(checked_relative(root, spec["identity_relative_path"]))
    complete_record, complete = json_input(checked_relative(root, spec["complete_relative_path"]))
    result = {"job": spec["job"], "split": spec["split"],
              "required_for_main_test_claim": spec["required_for_main_test_claim"],
              "identity_file": identity_record, "complete_file": complete_record,
              "status": "unconfirmed"}
    if identity is None or complete is None:
        return result
    params = identity.get("parameters")
    if not isinstance(params, dict):
        result.update(status="mismatch", reason="identity.parameters is missing or not an object")
        return result
    try:
        computed_digest = hashlib.sha256(json.dumps(
            params, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode("utf-8")).hexdigest()
    except (ValueError, TypeError):
        result.update(status="mismatch", reason="identity parameters cannot be canonically serialized")
        return result
    code_hashes = params.get("code_sha256")
    expected_code = dict(EXPECTED, **{"seed_evaluation.py": evaluator_sha})
    memberships = params.get("membership")
    checkpoint = params.get("checkpoint", {})
    receipt_checkpoint = complete.get("checkpoint", {})
    if not isinstance(checkpoint, dict):
        checkpoint = {}
    if not isinstance(receipt_checkpoint, dict):
        receipt_checkpoint = {}
    checks = {
        "identity_digest_matches": identity.get("sha256") == computed_digest,
        "refiner_and_evaluator_hashes_match": isinstance(code_hashes, dict) and
            all(code_hashes.get(name) == expected for name, expected in expected_code.items()),
        "identity_job_matches": params.get("method") == spec["method"] and
            params.get("train_seed") == spec["seed"] and params.get("split") == spec["split"],
        "identity_map_count_matches": isinstance(memberships, list) and
            len(memberships) == spec["expected_maps"],
        "identity_checkpoint_matches": checkpoint.get("sha256") == spec["expected_checkpoint_sha256"] and
            checkpoint.get("num_timesteps") == 40001536,
        "completion_identity_matches": complete.get("identity") == identity.get("sha256"),
        "completion_job_and_count_match": complete.get("state") == "completed" and
            complete.get("method") == spec["method"] and complete.get("seed") == spec["seed"] and
            complete.get("split") == spec["split"] and complete.get("n_maps") == spec["expected_maps"],
        "completion_checkpoint_matches": receipt_checkpoint.get("sha256") ==
            spec["expected_checkpoint_sha256"] and receipt_checkpoint.get("num_timesteps") == 40001536,
    }
    result.update(status="recorded_hashes_match" if all(checks.values()) else "mismatch",
                  checks=checks, recorded_code_sha256=code_hashes,
                  recorded_identity_sha256=identity.get("sha256"),
                  computed_identity_sha256=computed_digest,
                  recorded_checkpoint_sha256=checkpoint.get("sha256"),
                  recorded_evaluation_settings=params.get("evaluation"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PACKAGE.parent,
                        help="Suite root; default is this separate v2 package's parent.")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error("Suite root does not exist; no source search or report was attempted.")
    config_file = PACKAGE / "provenance" / "refiner_server_paths.json"
    config_record, config = json_input(config_file)
    if config is None or config.get("expected_refiner_sha256") != EXPECTED:
        parser.error("Provenance configuration is unreadable or differs from fixed expected source hashes.")
    source_dir = checked_relative(root, config["main_source_directory_relative"])
    sources = [source_check(source_dir / name, expected) for name, expected in EXPECTED.items()]
    delivered = [source_check(PACKAGE / name, expected) for name, expected in EXPECTED.items()]
    entrypoints = [source_check(source_dir / name, config[key]) for name, key in
                  [("seed_evaluation.py", "main_evaluator_sha256"), ("run_seed8_77.py", "main_runner_sha256")]]
    historical = [historical_check(root, spec, config["main_evaluator_sha256"])
                  for spec in config["historical_evaluation_records"]]
    test_records = [record for record in historical if record["required_for_main_test_claim"]]
    sources_match = all(record["status"] == "match" for record in sources)
    delivered_match = all(record["status"] == "match" for record in delivered)
    historical_match = len(test_records) == 4 and all(
        record["status"] == "recorded_hashes_match" for record in test_records)
    any_mismatch = any(record["status"] == "mismatch" for record in
                       sources + delivered + entrypoints + historical)
    overall = "mismatch_requires_review" if any_mismatch else (
        "current_and_recorded_MAIN_test_hashes_match" if sources_match and delivered_match and historical_match
        else "unconfirmed_missing_evidence")
    now = datetime.now(timezone.utc)
    report = {
        "schema_version": "refiner_hash_check_v2", "checked_utc": now.isoformat(),
        "suite_root": str(root), "recorded_server_suite_root": config["recorded_server_suite_root"],
        "run_context": "recorded_server_root" if str(root) == config["recorded_server_suite_root"] else
            "alternate_or_local_root_not_the_recorded_server_location",
        "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "provenance_file": config_record, "overall_status": overall,
        "current_MAIN_refiner_source_hashes": sources, "delivered_v2_refiner_source_hashes": delivered,
        "current_MAIN_entrypoint_hashes": entrypoints,
        "historical_MAIN_record_checks": historical,
        "conclusions": {
            "current_MAIN_refiner_bytes_match_expected": sources_match,
            "delivered_v2_refiner_bytes_match_expected": delivered_match,
            "four_MAIN_test_identity_and_completion_records_match": historical_match,
            "all_eight_MAIN_test_validation_records_match": all(
                record["status"] == "recorded_hashes_match" for record in historical),
            "historical_server_claim_at_build_was_unconfirmed": True,
        },
        "limits": [
            "Current-source equality and historical evaluation receipts are separate evidence.",
            "A matching receipt records the source identity; this script does not rerun evaluation or verify all result CSV contents.",
            "Only the explicit paths in the provenance configuration are read; no recursive discovery is used.",
            "Missing or unreadable inputs remain unconfirmed. No substitute is created or loaded.",
            "No checkpoint, training source snapshot, plan, log, package or running process is modified.",
            "No Torch/SB3 import, CUDA query, GPU work, subprocess or model loading occurs.",
        ],
    }
    report_dir = root / REPORT_FOLDER
    if report_dir.is_symlink() or report_dir.resolve() != report_dir:
        parser.error("Refusing a redirected report directory.")
    if report_dir == PACKAGE or PACKAGE in report_dir.parents or source_dir in report_dir.parents:
        parser.error("Report must be outside the immutable source packages.")
    report_dir.mkdir(exist_ok=True)
    output = report_dir / ("refiner_hash_check_" + now.strftime("%Y%m%dT%H%M%S_%fZ") +
                           "_" + str(os.getpid()) + ".json")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print("[REFINER HASH CHECK] " + overall)
    for record in sources:
        print("[CURRENT MAIN] " + record["status"] + " " + record["path"])
    for record in historical:
        print("[RECORDED MAIN] " + record["status"] + " " + record["job"] + "/" + record["split"])
    print("Report: " + str(output))
    print("Only this separate report was written. Existing jobs and packages were not modified.")
    return 1 if any_mismatch else (0 if overall == "current_and_recorded_MAIN_test_hashes_match" else 2)


if __name__ == "__main__":
    sys.exit(main())
