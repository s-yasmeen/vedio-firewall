# TSMF multi-dataset expansion plan

This plan separates datasets that can support **both identity-risk and task-utility evaluation** from datasets that are suitable only for task-utility or cross-domain stress testing. Dataset availability does not imply permission to redistribute or use it commercially. Confirm each provider's current access and license terms before acquisition.

## Dataset roles

| Dataset | Scale / subjects | TSMF use | Identity evaluation suitability |
|---|---:|---|---|
| CREMA-D | 7,442 clips / 91 actors | Primary video benchmark; emotion task; temporal release experiments | Strong: actor IDs are encoded in filenames |
| Aff-Wild2 | 564 videos / 554 subjects / ~2.8M frames | External in-the-wild task-utility validation: expressions, action units, valence/arousal | Potentially strong; verify subject/video identity mapping in the authorized annotation package before implementing identity splits |
| MAFW | 10,045 clips | External task-utility and domain-shift evaluation; single and compound expressions | Do not assume identity labels are available. Use for task utility unless authorized metadata provides stable subject IDs |
| RAVDESS | 7,356 files / 24 actors | Controlled audiovisual/video-only cross-dataset validation; emotion and intensity tasks | Strong: actor IDs are encoded in filenames |
| Oulu-CASIA VIS/NIR | 2,880 videos / 80 subjects | Cross-sensor and controlled expression validation | Strong if the acquired release retains subject IDs |
| CK+ | 593 sequences / 123 subjects; 327 emotion-labelled sequences | Small controlled sanity-check and ablation dataset | Suitable for subject-disjoint checks, but too small to serve as the main evidence |
| 4DFAB | 180 subjects / >1.8M 3D meshes | 3D / longitudinal biometric stress test, where access and processing resources permit | Strong subject structure; different 3D modality requires a dedicated adapter |
| BP4D+ | 140 subjects; multimodal, very large collection | Optional spontaneous-expression / AU extension | Subject structure exists; acquisition and storage burden are substantial |

## Recommended acquisition order

### Tier 1 — implement next
1. **RAVDESS video-only speech subset**: actor-labelled, 1,440 target clips (60 per actor), selected from the 24 per-actor speech archives by retaining modality 02 and channel 01. The repository now includes `datasets/download_ravdess.py` and `datasets/clean_ravdess.py` for checksum-verified acquisition, filename parsing, media validation, rejection logs and actor-disjoint manifests.
2. **Oulu-CASIA VIS**: subject-labelled videos; use VIS first, then NIR as a modality-shift experiment if licensing and format permit.
3. **Aff-Wild2**: request access and inspect annotation metadata. Use as the primary external in-the-wild utility benchmark; enable identity evaluation only if stable subject IDs and permitted use are confirmed.

### Tier 2 — external utility and robustness
4. **MAFW**: use its 10,045 clips for out-of-domain task utility and compound-expression evaluation. Do not claim identity-risk evaluation without stable subject identity labels.
5. **CK+**: use as a small controlled diagnostic dataset, not as evidence of large-scale generalization.

### Tier 3 — advanced biometric extension
6. **4DFAB**: investigate access and a separate 3D representation pipeline.
7. **BP4D+**: consider only after storage, access terms and compute are budgeted.

## Evaluation rules

- Maintain a separate dataset adapter and metadata manifest for every source; never concatenate raw datasets and assume their labels are equivalent.
- Identity evaluation requires stable subject IDs and a defined attacker split. If those are absent, the dataset is task-only.
- For identity attacks, keep train/test clips disjoint and report whether the threat is closed-set or open-set.
- For task utility, use subject-disjoint partitions wherever stable subject IDs exist.
- Do not pool test subjects across datasets. Train on one dataset and evaluate on another for cross-dataset generalization.
- Harmonize only the common emotion classes for cross-dataset comparisons; preserve each dataset's native labels for dataset-specific results.
- For sequence-level leakage, construct repeated-release groups from distinct clips/segments and test budgets 2, 4 and 8. Prevent overlapping frames or source clips from leaking across train/test partitions.
- Report dataset-specific metrics and confidence intervals. Do not hide poor results by averaging incompatible datasets.
- Dataset license, consent, access conditions, and redistribution restrictions must be recorded before any download or use.

## Suggested benchmark matrix

| Experiment | Train | Test | Identity attack | Task utility |
|---|---|---|---|---|
| E1 | CREMA-D | CREMA-D actor-disjoint | Yes | Yes |
| E2 | RAVDESS | RAVDESS actor-disjoint | Yes | Yes |
| E3 | Oulu-CASIA VIS | Oulu-CASIA VIS subject-disjoint | Yes, if IDs preserved | Yes |
| E4 | CREMA-D | RAVDESS | Report only if identity protocol is comparable | Yes, common classes |
| E5 | CREMA-D | Aff-Wild2 | Only after stable identity mapping is verified | Yes |
| E6 | CREMA-D | MAFW | No unless identity IDs are confirmed | Yes, native and mapped labels |
| E7 | CK+ | CK+ subject-disjoint | Yes, exploratory only | Yes |
| E8 | 4DFAB | 4DFAB subject-disjoint | Yes, with 3D-specific attackers | Yes, if labels support task |

## Important scope distinction

A larger number of clips is not automatically a stronger privacy evaluation. The critical dimensions are independent subjects, multiple recordings per subject, varied sessions/conditions, stable identity labels, and enough distinct releases to test cumulative leakage. The multi-dataset design should increase diversity in those dimensions rather than merely inflate frame counts.


## Acquisition, cleaning and integration gate

The project must not begin the expanded TSMF benchmark until all eight dataset rows have an explicit disposition: downloaded and verified, access requested/approved, or unavailable with a documented reason. Never mark a dataset as integrated merely because its download script exists.

| Dataset | Acquisition route / gate | Cleaning and integration gate |
|---|---|---|
| CREMA-D | Official repository requires Git LFS for hydrated media; confirm the full video files are present rather than LFS pointer stubs. | Run `datasets/cremad_manifest.py`; verify actor-disjoint splits and expected coverage. |
| RAVDESS | Official Zenodo record; downloader verifies archive checksums. Published dataset terms include CC BY-NC-SA 4.0. | Run `datasets/clean_ravdess.py`; inspect audit and rejected-file report. |
| Aff-Wild2 | Access request and applicable EULA required; do not assume public direct download. | Verify official annotation package, video-to-subject mapping, and label availability before enabling identity evaluation. |
| Oulu-CASIA | Confirm the exact VIS/NIR release, access conditions, and subject metadata with the dataset provider before acquisition. | Build a release-specific parser; preserve VIS/NIR as separate modality metadata. |
| MAFW | Signed academic EULA and provider approval required; non-commercial research use only and redistribution is prohibited. | Parse the released annotations; use task utility unless stable subject IDs are explicitly supplied and authorized. |
| CK+ | Access request and EULA approval through the official distribution portal. | Preserve sequence and subject IDs; verify subject-disjoint partitions. |
| 4DFAB | Current iBUG resource page does not provide a direct download link; provider contact/access confirmation is required. | Dedicated 3D-mesh/sequence adapter; do not force into the 2D-video preprocessing path. |
| BP4D+ | Provider/COVE access route; approximately 10 TB, so obtain approval and confirm storage/compute before acquisition. | Dedicated multimodal adapter; retain synchronized modality and subject metadata. |

### Common manifest integration

The metadata-only integration utility is `datasets/integrate_tsmf_manifests.py`. It combines cleaned dataset manifests into a common index while preserving every source row in `native_metadata_json`; it does not copy media or embeddings.

After each dataset-specific cleaner has produced its manifest, run:

```bash
python datasets/integrate_tsmf_manifests.py
```

The utility writes `data/processed/tsmf_integrated_manifest.csv` and `data/processed/tsmf_dataset_integration_audit.json`. Use `--require-all` for the final readiness gate; it exits with an error if any of the eight expected manifests is missing or empty:

```bash
python datasets/integrate_tsmf_manifests.py --require-all
```

Current implementation status: the common integration adapter is implemented for CREMA-D and RAVDESS. The remaining six datasets still require dataset-specific acquisition approval/release inspection and cleaners. No dataset media has been downloaded by the remote development environment. Keep all raw archives, video, 3D meshes, face crops and embeddings outside GitHub.
