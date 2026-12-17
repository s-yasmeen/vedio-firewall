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
