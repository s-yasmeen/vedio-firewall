# TSMF — Biometric Privacy Firewall

**TSMF** is the current working name for a task-aware biometric privacy firewall research system. The project is in an algorithm-development and empirical-validation phase; it is not currently being prepared as a paper.

## Research objective

> What is the minimum task-sufficient information that can be released while measured identity exposure remains within a predefined risk threshold, including across repeated disclosures?

## Core mechanisms

1. **Minimum disclosure** — search for the least revealing representation that satisfies privacy and task-utility constraints.
2. **Task-conditioned release** — preservation targets depend on the authorized downstream task.
3. **Attacker-verified privacy** — decisions use measured identity-attack evidence, not visual appearance alone.
4. **Cumulative privacy accounting** — previous releases and sequence-level evidence are considered.
5. **Disclosure-aware authorization** — a release is allowed, restricted or blocked based on current evidence and release history.
6. **Fail-closed behavior** — if no operating point satisfies the configured gates, the output is blocked.
7. **Privacy–utility attestation** — every decision can emit a machine-readable record of the operating point and policy thresholds.

## Current scientific guardrail

The repository contains empirical experiment code and a deterministic controller simulation. Simulation outputs are **not research results**. A release is not considered private because it is blurred, pixelated, compressed or low-dimensional. It must pass independent identity attackers and the task-utility gate.

## Primary larger-scale benchmark: CREMA-D video

- Full reference corpus: 7,442 clips from 91 actors.
- Six emotion labels, 12 sentence prompts and four intensity levels.
- Primary task: facial-emotion classification.
- Privacy task: identity verification/identification from single and repeated protected releases.
- Protocol: actor-disjoint task evaluation; clip-disjoint identity-attacker evaluation within known actors; repeated-release aggregation at budgets 2, 4 and 8.
- Run the dataset audit before any model evaluation.

The dataset is not included in this repository. Follow the official CREMA-D access process and license terms. Use Git LFS to obtain hydrated video files; ZIP downloads may contain pointer stubs rather than the actual videos.

## Architecture

```text
Biometric video
     |
     v
Task policy + prior disclosure history
     |
     v
Adaptive minimum-disclosure representation
     |
     +------> Identity attacker ensemble
     |                |
     |                v
     |        Cumulative risk estimator
     |                |
     v                v
Task utility evaluator ---> Privacy–Utility gate
                              /          \
                           PASS          FAIL
                            |              |
                         RELEASE      RESTRICT/BLOCK
                            |
                            v
                   Disclosure ledger + attestation
```

## Quick start

```bash
pip install -r requirements.txt
python experiments/run_simulation.py
pytest -q
```

## Full CREMA-D experiment

Point the runner to the hydrated `VideoFlash` directory:

```bash
python experiments/run_tsmf_full_cremad.py /path/to/CREMA-D/VideoFlash \
  --require-full --stages spectrum,suppression --folds 5 --seed 42
```

Optional stronger face-recognition attacks:

```bash
python experiments/run_tsmf_full_cremad.py /path/to/CREMA-D/VideoFlash \
  --require-full --stages facenet,arcface
```

The FaceNet and ArcFace stages have additional model dependencies and may require GPU resources. They are deliberately separate from the first full-corpus task/attacker sweep.

## Experimental outputs

- `results/tsmf_cremad_dataset_audit.json`
- `results/cremad_privacy_utility_spectrum.json`
- `results/cremad_identity_suppression_sweep.json`
- `results/tsmf_full_cremad_summary.json`

Do not commit biometric videos or raw face embeddings. Commit scripts, dataset manifests only where permitted, and aggregate results that do not expose participant media.

## Development policy

- Keep the original TAPF implementation history intact; TSMF is the current system name.
- Preserve baseline methods for comparison.
- Report all failed privacy gates; never convert attacker failure or face-detection failure into a privacy success.
- Keep task and identity evaluation splits actor/clip-disjoint according to their distinct threat models.
- No clinical deployment or privacy guarantee is claimed from these research experiments.
