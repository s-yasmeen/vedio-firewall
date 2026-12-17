"""Full-corpus TSMF benchmark orchestrator for CREMA-D video.

The orchestrator audits dataset completeness before running empirical stages. It does not
download or redistribute biometric media; supply a locally obtained, hydrated VideoFlash
directory and follow the dataset's access and license conditions.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import re
import sys

from datasets.cremad_manifest import build_manifest, audit_manifest

NAME_RE = re.compile(
    r"^(?P<actor>\d{4})_(?P<sentence>IEO|TIE|IOM|IWW|TAI|MTI|IWL|ITH|DFA|ITS|TSI|WSI)_"
    r"(?P<emotion>ANG|DIS|FEA|HAP|NEU|SAD)_(?P<intensity>LO|MD|HI|XX)$",
    re.I,
)


def audit_dataset(root: Path, require_full: bool = False) -> dict:
    root = Path(root)
    manifest_path = Path("results") / "tsmf_cremad_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_manifest(str(root), str(manifest_path))
    audit = audit_manifest(rows)
    audit["dataset_root"] = str(root.resolve())
    audit["manifest"] = str(manifest_path)
    audit["expected_reference"] = {"clips": 7442, "actors": 91, "sentences": 12, "emotions": 6, "intensities": 4}
    audit["full_corpus_check"] = bool(
        audit["clips"] >= 7000
        and audit["actors"] >= 90
        and len(audit["sentences"]) == 12
        and len(audit["emotions"]) == 6
        and len(audit["intensities"]) == 4
    )
    if require_full and not audit["full_corpus_check"]:
        raise RuntimeError(
            "Full CREMA-D check failed. Expected approximately 7,442 hydrated clips, "
            "91 actors, 12 sentence prompts, 6 emotions and 4 intensity codes. "
            f"Observed: {json.dumps(audit, sort_keys=True)}"
        )
    return audit


def run_stages(root: Path, stages: list[str], folds: int, seed: int) -> dict:
    outputs = {}
    if "spectrum" in stages:
        from experiments.run_cremad_privacy_utility_spectrum import run
        outputs["spectrum"] = run(str(root), folds=folds, seed=seed)
    if "suppression" in stages:
        from experiments.run_cremad_identity_suppression_sweep import run
        outputs["identity_suppression"] = run(str(root), folds=folds, seed=seed)
    if "facenet" in stages:
        from experiments.run_facenet_cremad import run
        outputs["facenet"] = run(str(root), max_actors=0, seed=seed)
    if "arcface" in stages:
        from experiments.run_arcface_cremad import run
        outputs["arcface"] = run(str(root), max_actors=0, seed=seed)
    return outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="Path to the hydrated CREMA-D VideoFlash directory")
    ap.add_argument("--stages", default="spectrum,suppression",
                    help="Comma-separated: spectrum,suppression,facenet,arcface")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--require-full", action="store_true",
                    help="Fail unless near-complete CREMA-D coverage is present")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(root)
    audit = audit_dataset(root, require_full=args.require_full)
    Path("results").mkdir(exist_ok=True)
    Path("results/tsmf_cremad_dataset_audit.json").write_text(json.dumps(audit, indent=2))
    print("DATASET AUDIT")
    print(json.dumps(audit, indent=2))

    stages = [x.strip().lower() for x in args.stages.split(",") if x.strip()]
    allowed = {"spectrum", "suppression", "facenet", "arcface"}
    unknown = sorted(set(stages) - allowed)
    if unknown:
        raise ValueError(f"Unknown stages: {unknown}; allowed={sorted(allowed)}")
    results = run_stages(root, stages, args.folds, args.seed)
    summary = {
        "system": "TSMF",
        "dataset": "CREMA-D",
        "dataset_audit": audit,
        "stages_completed": list(results),
        "results": results,
        "interpretation_guardrail": (
            "Only empirical outputs from this run are results. Dataset completeness and "
            "simulation outputs are not privacy guarantees or clinical validation."
        ),
    }
    Path("results/tsmf_full_cremad_summary.json").write_text(json.dumps(summary, indent=2))
    print("TSMF RUN SUMMARY")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
