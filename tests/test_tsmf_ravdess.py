from pathlib import Path

from datasets.clean_ravdess import actor_splits, parse_name


def _named_file(tmp_path, filename):
    path = tmp_path / filename
    path.write_bytes(b"test-video-placeholder")
    return path


def test_ravdess_filename_parser_accepts_video_only_speech(tmp_path):
    row, reason = parse_name(_named_file(tmp_path, "02-01-06-01-02-01-12.mp4"))
    assert reason is None
    assert row["actor_id"] == "12"
    assert row["emotion"] == "fearful"
    assert row["intensity"] == "normal"


def test_ravdess_filename_parser_rejects_audio_visual_and_song(tmp_path):
    assert parse_name(_named_file(tmp_path, "01-01-06-01-02-01-12.mp4"))[1] == "not_video_only_modality"
    assert parse_name(_named_file(tmp_path, "02-02-06-01-02-01-12.mp4"))[1] == "not_speech_channel"


def test_ravdess_filename_parser_rejects_invalid_strong_neutral(tmp_path):
    assert parse_name(_named_file(tmp_path, "02-01-01-02-02-01-12.mp4"))[1] == "invalid_strong_neutral_condition"


def test_actor_splits_are_disjoint_and_cover_small_and_full_sets():
    for count in (3, 4, 24):
        actors = [f"{i:02d}" for i in range(1, count + 1)]
        splits = actor_splits(actors)
        assert set(splits) == set(actors)
        assert {splits[a] for a in actors} == {"train", "validation", "test"}
        groups = [{a for a, split in splits.items() if split == name}
                  for name in ("train", "validation", "test")]
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
