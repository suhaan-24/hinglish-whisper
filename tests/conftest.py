"""Shared test fixtures: tiny fake datasets written to a temporary folder."""

import json

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def kaldi_dir(tmp_path):
    """A fake MUCS-style folder: 2 stereo 8 kHz 'lectures' + Kaldi text/segments files.

    Using 8 kHz stereo on purpose checks that we resample to 16 kHz and downmix to mono.
    """
    root = tmp_path / "mucs" / "train"
    (root / "transcripts").mkdir(parents=True)
    sr = 8000
    for rec in ("recA", "recB"):
        audio = np.random.default_rng(0).uniform(-0.1, 0.1, size=(sr * 40, 2)).astype(np.float32)
        sf.write(root / f"{rec}.wav", audio, sr)
    (root / "transcripts" / "text").write_text(
        "recA_1 मुझे ek blue jacket दिखाओ\n"
        "recA_2 यह python का tutorial है\n"
        "recA_3 \n"                      # empty transcript -> dropped
        "recB_1 hello दुनिया\n"
        "recB_2 बहुत लंबा segment\n"      # 35 s -> dropped (too long)
        "recB_3 छोटा\n"                   # 0.2 s -> dropped (too short)
        "recB_4 no segment for this one\n",  # missing from segments -> dropped
        encoding="utf-8")
    (root / "transcripts" / "segments").write_text(
        "recA_1 recA 0.0 3.0\nrecA_2 recA 3.5 8.0\nrecA_3 recA 9.0 10.0\n"
        "recB_1 recB 1.0 2.5\nrecB_2 recB 2.5 37.5\nrecB_3 recB 38.0 38.2\n")
    return root


@pytest.fixture
def tiny_manifest(tmp_path):
    """12 short random-noise clips at 16 kHz with Hinglish text, as a manifest.jsonl."""
    rng = np.random.default_rng(0)
    texts = ["मुझे ek blue jacket दिखाओ", "under 2000 वाला", "red shoes चाहिए", "यह कितने का है"]
    rows = []
    for i in range(12):
        path = tmp_path / "clips" / f"u{i}.wav"
        path.parent.mkdir(exist_ok=True)
        sf.write(path, rng.uniform(-0.1, 0.1, 16000).astype(np.float32), 16000)
        rows.append({"id": f"u{i}", "audio": str(path), "text": texts[i % 4], "duration": 1.0,
                     "recording": f"r{i % 3}", "speaker": None})
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return manifest
