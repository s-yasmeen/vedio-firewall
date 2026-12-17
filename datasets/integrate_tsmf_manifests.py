"""Integrate cleaned dataset manifests into a common TSMF index.

This creates metadata-only indexes; it never copies media, embeddings, or identity data.
Dataset-native labels and metadata are preserved in native_metadata_json.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DATASETS = {
    "CREMA-D": {
        "manifest": "data/processed/cremad/cremad_manifest.csv",
        "subject": "actor_id",
        "label": "emotion",
        "label_code": "emotion_code",
        "intensity": "intensity",
        "split": "split",
        "path": "path",
        "identity_expected": True,
    },
    "RAVDESS": {
        "manifest": "data/processed/ravdess/ravdess_video_speech_manifest.csv",
        "subject": "actor_id",
        "label": "emotion",
        "label_code": "emotion_code",
        "intensity": "intensity",
        "split": "split",
        "path": "path",
        "identity_expected": True,
    },
    "Aff-Wild2": {"manifest": "data/processed/affwild2/manifest.csv", "identity_expected": False},
    "Oulu-CASIA": {"manifest": "data/processed/oulu_casia/manifest.csv", "identity_expected": True},
    "MAFW": {"manifest": "data/processed/mafw/manifest.csv", "identity_expected": False},
    "CK+": {"manifest": "data/processed/ckplus/manifest.csv", "identity_expected": True},
    "4DFAB": {"manifest": "data/processed/4dfab/manifest.csv", "identity_expected": True},
    "BP4D+": {"manifest": "data/processed/bp4d_plus/manifest.csv", "identity_expected": True},
}

FIELDS = [
    "dataset", "source_path", "subject_id", "split", "task_label",
    "task_label_native_code", "intensity", "identity_eligible",
    "identity_exclusion_reason", "file_bytes", "native_metadata_json",
]


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _normalize(dataset: str, spec: dict, rows: list[dict]) -> list[dict]:
    normalized = []
    for row in rows:
        subject_col = spec.get("subject")
        subject = row.get(subject_col, "").strip() if subject_col else ""
        identity_eligible = bool(subject) and bool(spec.get("identity_expected"))
        exclusion = "" if identity_eligible else (
            "stable_subject_id_missing" if not subject else "identity_not_authorized_or_supported"
        )
        normalized.append({
            "dataset": dataset,
            "source_path": row.get(spec.get("path", "path"), ""),
            "subject_id": subject,
            "split": row.get(spec.get("split", "split"), ""),
            "task_label": row.get(spec.get("label", "emotion"), ""),
            "task_label_native_code": row.get(spec.get("label_code", "emotion_code"), ""),
            "intensity": row.get(spec.get("intensity", "intensity"), ""),
            "identity_eligible": str(identity_eligible).lower(),
            "identity_exclusion_reason": exclusion,
            "file_bytes": row.get("bytes", ""),
            "native_metadata_json": json.dumps(row, sort_keys=True, ensure_ascii=False),
        })
    return normalized


def integrate(root: Path, output: Path, require_all: bool = False) -> dict:
    root = Path(root)
    combined = []
    status = {}
    for dataset, spec in DATASETS.items():
        manifest = root / spec["manifest"]
        if not manifest.is_file():
            status[dataset] = {"status": "missing_clean_manifest", "manifest": str(manifest)}
            continue
        rows = _read_csv(manifest)
        if not rows:
            status[dataset] = {"status": "empty_manifest", "rows": 0, "manifest": str(manifest)}
            continue
        normalized = _normalize(dataset, spec, rows)
        combined.extend(normalized)
        status[dataset] = {
            "status": "integrated",
            "rows": len(normalized),
            "subjects": len({r["subject_id"] for r in normalized if r["subject_id"]}),
            "identity_eligible_rows": sum(r["identity_eligible"] == "true" for r in normalized),
            "manifest": str(manifest),
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(combined)

    report = {
        "system": "TSMF",
        "integrated_rows": len(combined),
        "datasets_integrated": [name for name, item in status.items() if item["status"] == "integrated"],
        "datasets_missing_or_empty": [name for name, item in status.items() if item["status"] != "integrated"],
        "dataset_status": status,
        "output_manifest": str(output),
        "guardrail": "Native labels are retained. Do not pool task labels across datasets without an explicit mapping and protocol.",
    }
    report_path = output.with_name("tsmf_dataset_integration_audit.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if require_all and report["datasets_missing_or_empty"]:
        raise RuntimeError(
            "Not all eight dataset manifests are available. See "
            f"{report_path} for exact missing/empty datasets."
        )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("data/processed/tsmf_integrated_manifest.csv"))
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    print(json.dumps(integrate(args.root, args.output, args.require_all), indent=2))


if __name__ == "__main__":
    main()
