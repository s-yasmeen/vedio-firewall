"""Download RAVDESS video speech actor archives from the Zenodo record.

Downloads are large (~13 GB for all 24 actor speech archives). The script uses
temporary .part files and verifies the archive MD5 values from Zenodo's API.
It does not extract or upload biometric media to GitHub.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
import zipfile
from pathlib import Path

API = "https://zenodo.org/api/records/1188976"


def fetch_record():
    req = urllib.request.Request(API, headers={"User-Agent": "TSMF-dataset-preparation/1.0"})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path):
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "TSMF-dataset-preparation/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    partial.replace(destination)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("data/raw/ravdess/archives"))
    ap.add_argument("--actors", default="all", help="all or comma-separated actor IDs, e.g. 1,2,3")
    ap.add_argument("--extract", action="store_true")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    record = fetch_record()
    files = {f["key"]: f for f in record.get("files", [])}
    actors = range(1, 25) if args.actors.lower() == "all" else [int(x) for x in args.actors.split(",")]
    selected = [f"Video_Speech_Actor_{actor:02d}.zip" for actor in actors]
    missing = [name for name in selected if name not in files]
    if missing:
        raise RuntimeError("Zenodo record did not list expected archive(s): " + ", ".join(missing))

    report = []
    for name in selected:
        meta = files[name]
        dest = args.output / name
        expected = meta.get("checksum", "").replace("md5:", "")
        if dest.exists() and expected and md5_file(dest) == expected:
            status = "already_verified"
        else:
            if dest.exists():
                dest.unlink()
            for attempt in range(3):
                try:
                    download(meta["links"]["self"] + "/content", dest)
                    actual = md5_file(dest)
                    if expected and actual != expected:
                        dest.unlink(missing_ok=True)
                        raise RuntimeError(f"MD5 mismatch for {name}: {actual} != {expected}")
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            status = "downloaded_and_verified" if expected else "downloaded_checksum_unavailable"

        extracted = None
        if args.extract:
            target = args.output.parent / "extracted"
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest) as zf:
                bad = zf.testzip()
                if bad:
                    raise RuntimeError(f"Corrupt ZIP member in {name}: {bad}")
                base = target.resolve()
                for member in zf.infolist():
                    resolved = (target / member.filename).resolve()
                    if resolved != base and base not in resolved.parents:
                        raise RuntimeError(f"Unsafe ZIP member path in {name}: {member.filename}")
                zf.extractall(target)
            extracted = str(target)
        report.append({"file": name, "bytes": dest.stat().st_size, "status": status, "extracted_to": extracted})

    (args.output / "download_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
