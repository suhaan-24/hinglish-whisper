import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hinglish_whisper.evaluate import load_report, mucs_official, save_report, score, script_aware_wer, transcribe


def test_score_perfect_after_normalisation():
    m = score(["मुझे Blue jacket दिखाओ!"], ["मुझे blue jacket दिखाओ"])
    assert m["wer"] == 0 and m["cer"] == 0 and m["script_aware_wer"] == 0


def test_score_counts_edits():
    m = score(["blue jacket", "दिखाओ", "मुझे"], ["blue shirt", "", "please मुझे"])
    assert m["ref_words"] == 4
    assert (m["substitutions"], m["deletions"], m["insertions"]) == (1, 1, 1)
    assert m["wer"] == pytest.approx(75.0)


@pytest.mark.parametrize("hyps", [["a"], ["a", "b", "c"], ["a", None]])
def test_incomplete_predictions_are_not_skipped(hyps):
    with pytest.raises(ValueError, match="prediction"):
        score(["a", "b"], hyps)
    with pytest.raises(ValueError, match="prediction"):
        mucs_official(["a", "b"], hyps, None, None)


def test_no_scorable_words():
    with pytest.raises(ValueError, match="nonempty"):
        score(["@"], ["at"])
    with pytest.raises(ValueError, match="nonempty"):
        script_aware_wer([""], ["at"])


def test_empty_references_are_skipped():
    m = score(["a b", "", "*"], ["a b", "anything", "x"])  # "*" normalises to empty
    assert m["utterances"] == 1 and m["skipped_empty_refs"] == 2 and m["wer"] == 0


def test_script_aware_forgives_other_script_spelling():
    refs, hyps = ["फॉन्ट को bold करें"], ["font को बोल्ड करें"]
    m = score(refs, hyps)
    assert m["wer"] == pytest.approx(50.0)          # plain WER: 2 of 4 words 'wrong'
    assert m["script_aware_wer"] == 0.0             # but both were heard correctly
    assert m["forgiven_cross_script"] == 2
    assert ["फॉन्ट", "font", 1] in m["forgiven_pairs"]


def test_script_aware_folds_spelling_variants():
    m = script_aware_wer(["नज़र जहाँ"], ["नजर जहां"])
    assert m["script_aware_wer"] == 0 and m["forgiven_cross_script"] == 0


def test_script_aware_still_counts_real_errors():
    m = score(["blue jacket दिखाओ"], ["red जूता दिखाओ"])
    assert m["script_aware_wer"] == pytest.approx(100 * 2 / 3)
    assert m["forgiven_cross_script"] == 0


def test_mucs_official(tmp_path):
    punct = tmp_path / "punct.txt"
    punct.write_text("dot .\nडॉट .\n", encoding="utf-8")
    words = tmp_path / "words.txt"
    words.write_text("फॉन्ट font\n", encoding="utf-8")
    refs = ["contact @ spoken tutorial . org", "font बदलें", ""]
    hyps = ["contact @ spoken tutorial dot org", "फॉन्ट बदलें", "x"]
    m = mucs_official(refs, hyps, punct, words)
    assert m["skipped_empty_refs"] == 1
    assert m["official_wer"] == pytest.approx(100 * 1 / 8)   # only फॉन्ट is wrong
    assert m["official_t_wer"] == 0.0


def test_script_mix_counts_output_scripts():
    from hinglish_whisper.evaluate import script_mix
    m = script_mix(["मुझे blue jacket", "کیا ہے"])
    assert m["word_script_pct"] == {"latin": 40.0, "deva": 20.0, "arabic": 40.0}
    assert m["utterances_switching_pct"] == 50.0


def test_resume_checks_all_settings(tmp_path):
    path = tmp_path / "run.json"
    settings = {"model": "tiny", "decoding": {"batch_size": 16, "seed": 42}, "environment": {"device": "cpu"}}
    report = load_report(path, settings, resume=False)
    report["predictions"] = {"test": {"hi": {"u1": "मुझे"}}}
    save_report(path, report)
    assert load_report(path, settings, resume=True) == report
    for change in ({"decoding": {"batch_size": 8, "seed": 42}}, {"decoding": {"batch_size": 16, "seed": 0}},
                   {"environment": {"device": "cuda"}}, {"model_revision": None}):
        with pytest.raises(ValueError, match="settings"):
            load_report(path, {**settings, **change}, resume=True)


def test_interrupted_save_keeps_last_report(tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    save_report(path, {"first": True})

    def fail_replace(self, target):
        raise OSError("disconnected")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="disconnected"):
        save_report(path, {"second": True})
    assert json.loads(path.read_text()) == {"first": True}


def test_cap_ignores_eos_padding_and_restores_clip_order(tiny_manifest):
    rows = [json.loads(line) for line in tiny_manifest.read_text().splitlines()[:2]]
    rows[1]["duration"] = 2.0  # sorted first
    model = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.float32,
        generation_config=SimpleNamespace(max_length=448, eos_token_id=0, lang_to_id={"<|hi|>": 1, "<|en|>": 2}),
        detect_language=lambda **kwargs: torch.tensor([1, 2]),
        generate=lambda **kwargs: torch.tensor([[1] * 444, [2] * 13 + [0] * 431]),
    )
    processor = SimpleNamespace(
        feature_extractor=lambda *args, **kwargs: SimpleNamespace(input_features=torch.zeros(1, 80, 2)),
        tokenizer=SimpleNamespace(batch_decode=lambda *args, **kwargs: ["long", "short"]),
    )
    run = transcribe(model, processor, rows, language=None, batch_size=2, num_workers=0)
    assert run["hit_length_cap"] == 1
    assert run["hyps"] == ["short", "long"]
    assert run["languages"] == ["en", "hi"]
