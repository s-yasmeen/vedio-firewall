# TSMF dataset protocol

TSMF does not redistribute biometric datasets from this repository.

## Primary benchmark: CREMA-D video

Official project: https://github.com/CheyneyComputerScience/CREMA-D  
Official mirror: https://gitlab.com/cs-cooper-lab/crema-d-mirror

CREMA-D contains 7,442 original audiovisual clips from 91 actors, with six emotion labels, 12 sentence prompts and four intensity levels. The complete Git LFS checkout is approximately 7.55 GB.

The official project asks users who access its GitHub repository to complete its dataset-user registration form. Follow the current official access instructions and review the ODbL database license and DbCL content license before use. Attribute the dataset appropriately.

Important: a ZIP download may contain Git LFS pointer stubs rather than playable video. Use a Git LFS clone and verify that video files are hydrated (the pipeline excludes files <=1,000 bytes).

### Local layout

```text
CREMA-D/
  VideoFlash/
    1001_DFA_ANG_XX.flv
    ...
  VideoDemographics.csv
  ...
```

### TSMF protocol

- Include all 12 sentence prompts, six emotions and four intensity levels.
- Use subject-disjoint folds for task-model training and evaluation.
- For identity attacks, use distinct clips for attacker training and testing while preserving a closed-set known-identity threat model; report this explicitly.
- Test repeated-release budgets of 2, 4 and 8 observations, using non-overlapping release groups.
- Report detection failures and unreadable clips separately; never interpret them as privacy success.
- Evaluate Original, Blur, Pixelation, Static TAPF baseline, identity-suppression baseline and TSMF candidate representations on identical source clips.

## External benchmarks

- **LFW** — independent face-verification/privacy evaluation, with a documented protocol.
- **FER+ / FER2013** — independent expression-utility evaluation. Obtain images through an authorized source and respect their terms.

## Data handling

Do not commit full biometric datasets, raw face crops, embeddings or intermediate biometric features to this repository. Store code, approved manifests, hashes/split identifiers where permitted, and non-identifying aggregate metrics only.
