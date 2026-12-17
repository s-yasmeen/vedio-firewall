from pathlib import Path

from datasets.cremad_manifest import parse_clip, audit_manifest


def test_parse_cremad_filename_all_fields():
    row = parse_clip(Path("1001_DFA_ANG_XX.flv"))
    assert row is not None
    assert row["actor_id"] == "1001"
    assert row["sentence_code"] == "DFA"
    assert row["emotion_code"] == "ANG"
    assert row["intensity"] == "XX"


def test_parse_cremad_rejects_unknown_codes():
    assert parse_clip(Path("1001_BAD_ANG_XX.flv")) is None
    assert parse_clip(Path("1001_DFA_HAPPY_XX.flv")) is None
    assert parse_clip(Path("1001_DFA_ANG_UNKNOWN.flv")) is None


def test_audit_manifest_reports_full_coverage_fields():
    rows = [
        {"actor_id": "1001", "emotion_code": "ANG", "sentence_code": "DFA", "intensity": "XX", "split": "train"},
        {"actor_id": "1002", "emotion_code": "HAP", "sentence_code": "IEO", "intensity": "LO", "split": "test"},
    ]
    out = audit_manifest(rows)
    assert out["clips"] == 2
    assert out["actors"] == 2
    assert out["emotions"] == ["ANG", "HAP"]
    assert out["sentences"] == ["DFA", "IEO"]
    assert out["intensities"] == ["LO", "XX"]
