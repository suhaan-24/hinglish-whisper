import numpy as np
import pytest
import soundfile as sf

from hinglish_whisper.config import apply_override, deep_merge
from hinglish_whisper.data import (build_utterances, cut_clips, read_manifest, select_by_recording,
                                   to_mono_16k, write_manifest)


def test_to_mono_16k_downmixes_and_resamples():
    stereo_8k = np.ones((8000, 2), dtype=np.float32) * 0.5  # 1 s at 8 kHz
    out = to_mono_16k(stereo_8k, 8000, 16000)
    assert out.ndim == 1
    assert out.dtype == np.float32
    assert abs(len(out) - 16000) <= 1
    assert np.allclose(out[1000:-1000], 0.5, atol=1e-3)  # constant signal survives resampling


def test_build_utterances_filters_and_counts(kaldi_dir):
    utts, stats = build_utterances(kaldi_dir, min_dur=0.5, max_dur=30.0)
    assert sorted(u["id"] for u in utts) == ["recA_1", "recA_2", "recB_1"]
    assert stats["dropped_empty_text"] == 1
    assert stats["dropped_too_long"] == 1
    assert stats["dropped_too_short"] == 1
    assert stats["dropped_no_segment"] == 1
    assert stats["kept"] == 3
    a1 = next(u for u in utts if u["id"] == "recA_1")
    assert a1["text"] == "मुझे ek blue jacket दिखाओ"
    assert a1["duration"] == 3.0 and a1["recording"] == "recA"


def test_cut_clips_writes_16k_mono_with_right_length(kaldi_dir, tmp_path):
    utts, _ = build_utterances(kaldi_dir, 0.5, 30.0)
    rows = cut_clips(utts, tmp_path / "out", 16000)
    for r in rows:
        info = sf.info(r["audio"])
        assert info.samplerate == 16000 and info.channels == 1
        assert abs(info.duration - r["duration"]) < 1e-3
    a2 = next(r for r in rows if r["id"] == "recA_2")
    assert abs(a2["duration"] - 4.5) < 1e-3


def test_select_by_recording_is_deterministic_and_disjoint(kaldi_dir):
    utts, _ = build_utterances(kaldi_dir, 0.5, 30.0)
    val = select_by_recording(utts, hours=0.0001, seed=1)  # tiny target -> exactly one recording
    assert len({u["recording"] for u in val}) == 1
    assert val == select_by_recording(utts, hours=0.0001, seed=1)
    train = select_by_recording(utts, hours=None, seed=2, exclude={u["recording"] for u in val})
    assert not {u["recording"] for u in val} & {u["recording"] for u in train}
    assert len(val) + len(train) == len(utts)


def test_manifest_roundtrip_keeps_unicode(tmp_path):
    rows = [{"id": "x", "text": "मुझे ek jacket", "duration": 1.0}]
    write_manifest(rows, tmp_path / "m.jsonl")
    assert read_manifest(tmp_path / "m.jsonl") == rows
    assert "मुझे" in (tmp_path / "m.jsonl").read_text(encoding="utf-8")  # stored as text, not \u escapes


def test_config_merge_and_override():
    merged = deep_merge({"train": {"lr": 1, "steps": 10}, "seed": 1}, {"train": {"steps": 2}})
    assert merged == {"train": {"lr": 1, "steps": 2}, "seed": 1}
    apply_override(merged, "train.steps=500")
    apply_override(merged, "data.max=null")
    assert merged["train"]["steps"] == 500 and merged["data"]["max"] is None


def test_remove_test_overlap(kaldi_dir, tmp_path):
    from hinglish_whisper.data import remove_test_overlap
    utts, _ = build_utterances(kaldi_dir, 0.5, 30.0)
    processed = tmp_path / "processed"
    # mucs_test contains recA_1's sentence written with different case and punctuation
    write_manifest([{"id": "t1", "text": "मुझे EK blue jacket, दिखाओ!"}], processed / "mucs_test" / "manifest.jsonl")
    write_manifest([{"id": "b1", "text": "hello दुनिया"}], processed / "mucs_blind" / "manifest.jsonl")
    kept, stats = remove_test_overlap(utts, processed)
    assert [u["id"] for u in kept] == ["recA_2"]
    assert stats["dropped_same_text_as_mucs_test"] == 1
    assert stats["dropped_same_text_as_mucs_blind"] == 1


def test_remove_test_overlap_needs_test_sets_prepared(kaldi_dir, tmp_path):
    from hinglish_whisper.data import remove_test_overlap
    utts, _ = build_utterances(kaldi_dir, 0.5, 30.0)
    with pytest.raises(FileNotFoundError):
        remove_test_overlap(utts, tmp_path)


def test_completed_archive_requires_matching_remote_size(tmp_path, monkeypatch):
    from urllib.error import HTTPError
    from hinglish_whisper.data import download

    archive = tmp_path / "data.tar.gz"
    archive.write_bytes(b"123")
    url = "https://example.org/data.tar.gz"

    def end_of_file(req):
        raise HTTPError(url, 416, "range", {"Content-Range": "bytes */3"}, None)

    monkeypatch.setattr("urllib.request.urlopen", end_of_file)
    assert download(url, archive) == archive
    archive.write_bytes(b"1234")
    with pytest.raises(HTTPError):
        download(url, archive)
