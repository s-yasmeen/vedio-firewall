import csv
from pathlib import Path

from datasets.integrate_tsmf_manifests import integrate


def _write_manifest(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def test_integrator_combines_available_manifests_and_reports_missing(tmp_path):
    _write_manifest(
        tmp_path / "data/processed/cremad/cremad_manifest.csv",
        {
            "path": "/media/crema.mp4", "actor_id": "1001", "split": "train",
            "emotion": "happy", "emotion_code": "HAP", "intensity": "HI", "bytes": "12345",
        },
    )
    _write_manifest(
        tmp_path / "data/processed/ravdess/ravdess_video_speech_manifest.csv",
        {
            "path": "/media/ravdess.mp4", "actor_id": "02", "split": "test",
            "emotion": "sad", "emotion_code": "04", "intensity": "normal", "bytes": "23456",
        },
    )

    report = integrate(
        tmp_path,
        tmp_path / "data/processed/tsmf_integrated_manifest.csv",
    )

    assert report["integrated_rows"] == 2
    assert report["datasets_integrated"] == ["CREMA-D", "RAVDESS"]
    assert "Aff-Wild2" in report["datasets_missing_or_empty"]

    with (tmp_path / "data/processed/tsmf_integrated_manifest.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["dataset"] for row in rows} == {"CREMA-D", "RAVDESS"}
    assert all(row["identity_eligible"] == "true" for row in rows)
    assert rows[0]["native_metadata_json"]
