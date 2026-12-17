"""Build a clean, actor-disjoint manifest for RAVDESS video-only speech clips.

Raw media stays in the user's data directory. This script never modifies source files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

EMOTIONS = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}
INTENSITIES = {"01": "normal", "02": "strong"}
MIN_BYTES = 10_000


def actor_splits(actor_ids: list[str]) -> dict[str, str]:
    """Deterministic actor-disjoint split, including small smoke-test subsets."""
    ordered = sorted(actor_ids, key=lambda x: hashlib.sha256(x.encode()).hexdigest())
    n = len(ordered)
    if n < 3:
        raise ValueError("At least three distinct actors are required for train/validation/test splits")
    n_train = max(1, round(n * 2 / 3))
    n_test = max(1, round(n / 6))
    n_val = n - n_train - n_test
    if n_val < 1:
        n_train, n_val, n_test = n - 2, 1, 1
    splits = {}
    for i, actor in enumerate(ordered):
        splits[actor] = "train" if i < n_train else "validation" if i < n_train + n_val else "test"
    return splits


def parse_name(path: Path):
    parts = path.stem.split("-")
    if len(parts) != 7 or not all(x.isdigit() for x in parts):
        return None, "filename_not_seven_numeric_fields"
    modality, channel, emotion, intensity, statement, repetition, actor = parts
    if modality != "02":
        return None, "not_video_only_modality"
    if channel != "01":
        return None, "not_speech_channel"
    if emotion not in EMOTIONS:
        return None, "unknown_emotion_code"
    if intensity not in INTENSITIES:
        return None, "unknown_intensity_code"
    if emotion == "01" and intensity == "02":
        return None, "invalid_strong_neutral_condition"
    if statement not in {"01", "02"} or repetition not in {"01", "02"}:
        return None, "invalid_statement_or_repetition"
    if not actor.isdigit() or not 1 <= int(actor) <= 24:
        return None, "invalid_actor_id"
    return {
        "filename": path.name,
        "path": str(path.resolve()),
        "actor_id": actor,
        "emotion_code": emotion,
        "emotion": EMOTIONS[emotion],
        "intensity_code": intensity,
        "intensity": INTENSITIES[intensity],
        "statement": statement,
        "repetition": repetition,
        "modality": modality,
        "channel": channel,
        "bytes": path.stat().st_size,
    }, None


def probe_video(path: Path) -> tuple[bool | None, str]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None, "ffprobe_not_installed"
    cmd = [ffprobe, "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=codec_name,width,height,duration",
           "-of", "json", str(path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            return False, "ffprobe_error"
        info = json.loads(proc.stdout)
        streams = info.get("streams", [])
        if not streams:
            return False, "no_video_stream"
        s = streams[0]
        if not s.get("width") or not s.get("height"):
            return False, "missing_video_dimensions"
        return True, f'{s.get("codec_name","unknown")}:{s["width"]}x{s["height"]}'
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return False, "probe_failed"


def build(root: Path, output: Path, copy_clean: bool = False):
    candidates = sorted(root.rglob("*.mp4"))
    parsed, rejected = [], []
    for path in candidates:
        row, reason = parse_name(path)
        if reason:
            rejected.append({"path": str(path), "reason": reason})
            continue
        if path.stat().st_size < MIN_BYTES:
            rejected.append({"path": str(path), "reason": "file_too_small"})
            continue
        ok, probe = probe_video(path)
        if ok is False:
            rejected.append({"path": str(path), "reason": probe})
            continue
        row["video_probe"] = probe
        parsed.append(row)

    splits = actor_splits(sorted({r["actor_id"] for r in parsed}))
    for row in parsed:
        row["split"] = splits[row["actor_id"]]

    output.mkdir(parents=True, exist_ok=True)
    fields = ["filename", "path", "actor_id", "emotion_code", "emotion",
              "intensity_code", "intensity", "statement", "repetition",
              "modality", "channel", "bytes", "video_probe", "split"]
    with (output / "ravdess_video_speech_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(parsed)
    with (output / "ravdess_rejected_files.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "reason"])
        w.writeheader()
        w.writerows(rejected)

    if copy_clean:
        for row in parsed:
            src = Path(row["path"])
            dest = output / "clean_media" / f'actor_{row["actor_id"]}' / row["emotion"] / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(src, dest)

    audit = {
        "dataset": "RAVDESS",
        "scope": "video-only speech (modality 02, channel 01)",
        "candidate_mp4_files": len(candidates),
        "accepted_clips": len(parsed),
        "rejected_files": len(rejected),
        "actors": len({r["actor_id"] for r in parsed}),
        "emotion_counts": {k: sum(r["emotion"] == v for r in parsed) for k, v in EMOTIONS.items()},
        "split_actor_counts": {
            split: len({r["actor_id"] for r in parsed if r["split"] == split})
            for split in ("train", "validation", "test")
        },
        "probe_status": {
            "verified": sum(r["video_probe"] not in {"ffprobe_not_installed"} for r in parsed),
            "not_checked": sum(r["video_probe"] == "ffprobe_not_installed" for r in parsed),
        },
        "note": "Manifest split is actor-disjoint. Inspect rejected_files.csv and audit counts before training.",
    }
    (output / "ravdess_cleaning_audit.json").write_text(json.dumps(audit, indent=2))
    return audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_root", type=Path)
    ap.add_argument("--output", type=Path, default=Path("data/processed/ravdess"))
    ap.add_argument("--copy-clean", action="store_true")
    args = ap.parse_args()
    print(json.dumps(build(args.raw_root, args.output, args.copy_clean), indent=2))


if __name__ == "__main__":
    main()
