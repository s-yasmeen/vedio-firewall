# RAVDESS acquisition and cleaning

Official record: https://zenodo.org/records/1188976  
License: CC BY-NC-SA 4.0. This dataset is non-commercial under the published license; a separate commercial license is available from the dataset authors. Follow the license, attribution and access conditions before use.

## TSMF acquisition scope

The first pass downloads the 24 per-actor **Video_Speech_Actor_XX.zip** archives. These archives contain both audio-visual and video-only variants. The cleaner keeps only MP4 files whose filename encodes modality `02` (video-only) and channel `01` (speech). This produces a target set of 1,440 clips across 24 actors. It excludes audio-only, audio-visual and song recordings.

The full video-speech archive set is approximately 13 GB. Do not store these archives, extracted videos, face crops or embeddings in GitHub.

## Commands

From the repository root:

```bash
python datasets/download_ravdess.py --actors all --extract
python datasets/clean_ravdess.py data/raw/ravdess/extracted --output data/processed/ravdess
```

For a smaller smoke test, download a few actors first:

```bash
python datasets/download_ravdess.py --actors 1,2,3 --extract
python datasets/clean_ravdess.py data/raw/ravdess/extracted --output data/processed/ravdess-smoke
```

Install FFmpeg (for `ffprobe`) to verify that each candidate has a readable video stream. Without it, the cleaner still checks naming, modality, file size and metadata, but marks video integrity as not checked.

## Cleaning outputs

- `ravdess_video_speech_manifest.csv`: accepted clips and parsed metadata.
- `ravdess_rejected_files.csv`: excluded files and explicit reasons.
- `ravdess_cleaning_audit.json`: counts by emotion and actor split.
- Optional `clean_media/`: copied valid clips when `--copy-clean` is supplied.

The actor split is deterministic and disjoint (16 train / 4 validation / 4 test actors when all 24 actors are present). Check the audit and rejected-file report before training. Do not treat successful decoding as proof of consent or suitability for every downstream use.
