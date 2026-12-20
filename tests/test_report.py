from hinglish_whisper.data import read_manifest
from hinglish_whisper.report import split_stats


def test_split_stats_counts(tiny_manifest):
    s = split_stats(read_manifest(tiny_manifest))
    assert s["utterances"] == 12
    assert s["hours"] == round(12 / 3600, 3)
    assert s["recordings"] == 3
    assert s["speakers"] is None  # no speaker labels in the fixture
    # texts cycle through 4 sentences; "यह कितने का है" is the only one without a switch
    assert s["utterances_switching_pct"] == 75.0
    assert s["utterances_only_devanagari_pct"] == 25.0
    assert abs(sum(s["word_script_pct"].values()) - 100) < 0.1
