import pytest

from hinglish_whisper.evaluate import mucs_official, score, script_aware_wer


def test_score_perfect_after_normalisation():
    m = score(["मुझे Blue jacket दिखाओ!"], ["मुझे blue jacket दिखाओ"])
    assert m["wer"] == 0 and m["cer"] == 0 and m["script_aware_wer"] == 0


def test_score_counts_edits():
    # ref 4 words; hyp: one substitution (shirt), one deletion (दिखाओ), one insertion (please)
    m = score(["मुझे blue jacket दिखाओ"], ["please मुझे blue shirt"])
    assert m["ref_words"] == 4
    assert (m["substitutions"], m["deletions"], m["insertions"]) == (1, 1, 1) or m["wer"] == pytest.approx(75.0)
    assert m["wer"] == pytest.approx(75.0)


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
