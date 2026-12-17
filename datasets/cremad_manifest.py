"""Build deterministic, subject-disjoint manifests for the full CREMA-D corpus."""
from __future__ import annotations

from pathlib import Path
import csv
import hashlib

EMOTIONS = {
    "ANG": "anger", "DIS": "disgust", "FEA": "fear",
    "HAP": "happy", "NEU": "neutral", "SAD": "sad",
}
SENTENCES = {"IEO", "TIE", "IOM", "IWW", "TAI", "MTI", "IWL", "ITH", "DFA", "ITS", "TSI", "WSI"}
INTENSITIES = {"LO", "MD", "HI", "XX"}
VIDEO_EXTENSIONS = {".flv", ".mp4", ".mov", ".avi"}
MIN_REAL_VIDEO_BYTES = 1000


def stable_bucket(actor_id: str) -> int:
    return int(hashlib.sha256(actor_id.encode()).hexdigest()[:8], 16) % 100


def split_actor(actor_id: str) -> str:
    bucket = stable_bucket(actor_id)
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "validation"
    return "test"


def parse_clip(path: Path):
    """Parse ActorID_Sentence_Emotion_Intensity and reject malformed filenames."""
    parts = path.stem.upper().split("_")
    if len(parts) != 4:
        return None
    actor, sentence, emotion, intensity = parts
    if not (actor.isdigit() and len(actor) == 4):
        return None
    if sentence not in SENTENCES or emotion not in EMOTIONS or intensity not in INTENSITIES:
        return None
    return {
        "path": str(path),
        "actor_id": actor,
        "sentence_code": sentence,
        "emotion_code": emotion,
        "emotion": EMOTIONS[emotion],
        "intensity": intensity,
        "split": split_actor(actor),
    }


def build_manifest(root: str, output_csv: str, include_lfs_stubs: bool = False):
    """Recursively index all video files; LFS pointer stubs are excluded by default."""
    root = Path(root)
    rows = []
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if not include_lfs_stubs and p.stat().st_size <= MIN_REAL_VIDEO_BYTES:
            continue
        row = parse_clip(p)
        if row:
            row["bytes"] = p.stat().st_size
            rows.append(row)
    rows.sort(key=lambda x: x["path"])
    fields = ["path", "actor_id", "sentence_code", "emotion_code", "emotion", "intensity", "split", "bytes"]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def audit_manifest(rows):
    """Return coverage counts without exposing any biometric media."""
    return {
        "clips": len(rows),
        "actors": len({r["actor_id"] for r in rows}),
        "emotions": sorted({r["emotion_code"] for r in rows}),
        "sentences": sorted({r["sentence_code"] for r in rows}),
        "intensities": sorted({r["intensity"] for r in rows}),
        "split_actor_counts": {
            split: len({r["actor_id"] for r in rows if r["split"] == split})
            for split in ("train", "validation", "test")
        },
    }


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--output", default="cremad_manifest.csv")
    args = ap.parse_args()
    rows = build_manifest(args.root, args.output)
    print(json.dumps(audit_manifest(rows), indent=2))
