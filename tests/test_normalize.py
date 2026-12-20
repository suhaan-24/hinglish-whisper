from hinglish_whisper.normalize import basic_clean, utterance_switches, word_script


def test_word_script():
    assert word_script("दिखाओ") == "deva"     # matras are Devanagari too
    assert word_script("jacket") == "latin"
    assert word_script("hello,") == "latin"   # punctuation ignored
    assert word_script("2000") == "digit"
    assert word_script("café") == "latin"
    assert word_script("...") == "other"
    assert word_script("jacketवाला") == "mixed"


def test_utterance_switches():
    assert utterance_switches("मुझे ek blue jacket दिखाओ") == 2
    assert utterance_switches("मुझे 2 blue") == 1      # digits are skipped
    assert utterance_switches("यह हिंदी है") == 0
    assert utterance_switches("") == 0


def test_basic_clean_nfc_and_whitespace():
    precomposed, decomposed = "\u0958", "\u0915\u093c"  # क़ written two ways
    # U+0958 is a Unicode "composition exclusion": NFC turns it INTO the two-code-point form.
    assert basic_clean(precomposed) == basic_clean(decomposed) == decomposed
    assert basic_clean("  a   b ") == "a b"
