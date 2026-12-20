import pytest

from hinglish_whisper.normalize import (basic_clean, fold_spelling, normalize, romanize, sound_key,
                                        sounds_alike, utterance_switches, word_script)

# ---------------------------------------------------------------- normalize()


def test_rule1_nfc_and_lowercase():
    assert normalize("Hello WORLD") == "hello world"
    assert normalize("\u0958") == normalize("\u0915\u093c")  # क़ precomposed vs decomposed


def test_rule2_devanagari_digits_become_ascii_and_numbers_stay_digits():
    assert normalize("२०२४ में") == "2024 में"
    assert normalize("दस साल") == "दस साल"  # number words are left alone


def test_rule3_punctuation_between_digits_is_deleted():
    assert normalize("version 3.3.4") == "version 334"   # how MUCS writes it
    assert normalize("under 2,000") == "under 2000"
    assert normalize("1/2") == "12"


def test_rule4_apostrophes_are_deleted():
    assert normalize("you're") == "youre"   # how CoSHE writes it
    assert normalize("don’t") == "dont"     # curly apostrophe too


def test_rule5_other_punctuation_and_symbols_become_spaces():
    assert normalize("type करें: gcc") == "type करें gcc"
    assert normalize("ctrl + alt + t") == "ctrl alt t"
    assert normalize("contact @spokentutorial org") == "contact spokentutorial org"
    assert normalize("gnu/linux") == "gnu linux"
    assert normalize("हाँ। ठीक है!") == "हाँ ठीक है"   # danda is punctuation
    assert normalize("  a   b ") == "a b"


def test_normalize_keeps_devanagari_marks():
    # matras, nukta and chandrabindu are letters' parts, not punctuation
    assert normalize("मज़बूत जहाँ दिखाओ") == "मज़बूत जहाँ दिखाओ"


def test_normalize_is_idempotent():
    s = "Mujhe ek BLUE denim jacket दिखाओ, under 2,000! you're २ ok?"
    assert normalize(normalize(s)) == normalize(s)


# ----------------------------------------------------------- script detection


def test_word_script():
    assert word_script("दिखाओ") == "deva"
    assert word_script("jacket") == "latin"
    assert word_script("hello,") == "latin"
    assert word_script("2000") == "digit"
    assert word_script("café") == "latin"
    assert word_script("...") == "other"
    assert word_script("jacketवाला") == "mixed"
    assert word_script("کیا") == "arabic"     # Urdu, which Whisper sometimes outputs for Hindi speech


def test_utterance_switches():
    assert utterance_switches("मुझे ek blue jacket दिखाओ") == 2
    assert utterance_switches("मुझे 2 blue") == 1
    assert utterance_switches("यह हिंदी है") == 0
    assert utterance_switches("") == 0


def test_basic_clean():
    assert basic_clean("  a   b ") == "a b"


# ---------------------------------------------------- script-aware tools


def test_fold_spelling():
    assert fold_spelling("नज़र") == "नजर"
    assert fold_spelling("जहाँ") == "जहां"
    assert fold_spelling("font") == "font"


def test_romanize_schwa_rules():
    assert romanize("बटन") == "batan"              # final schwa dropped
    assert romanize("इनफार्मेशन") == "inpharmeshan"  # medial schwa dropped (V C _ C V); ph -> f happens in sound_key
    assert romanize("थंबनेल").startswith("thamb")    # anusvara before b is 'm'


@pytest.mark.parametrize("english,devanagari", [
    # pairs seen in the MUCS transcripts
    ("button", "बटन"), ("compiler", "कम्पाइलर"), ("tutorial", "ट्यूटोरियल"), ("link", "लिंक"),
    ("operating", "ऑपरेटिंग"), ("office", "ऑफिस"), ("font", "फॉन्ट"), ("toolbar", "टूलबार"),
    # shopping words the demo will use
    ("jacket", "जैकेट"), ("denim", "डेनिम"), ("blue", "ब्लू"),
])
def test_sounds_alike_true_pairs(english, devanagari):
    assert sounds_alike(english, devanagari), (sound_key(english), sound_key(devanagari))


@pytest.mark.parametrize("a,b", [
    ("in", "आने"), ("let", "लाता"),       # short words: vowel positions differ
    ("jacket", "जूता"),                   # different words
    ("font", "font"), ("फॉन्ट", "फॉन्ट"),   # same script is never 'forgiven' (that is just a hit or an error)
])
def test_sounds_alike_rejects(a, b):
    assert not sounds_alike(a, b)


@pytest.mark.xfail(strict=True, reason="known limitation: English plural 's' sounds like z, but the key "
                   "merges z with j. Not fixed because the key was frozen before the held-out evaluation.")
def test_known_miss_plural_s_as_z():
    assert sounds_alike("shoes", "शूज़")


def test_acronyms_are_spelled_out():
    assert sound_key("dvd") == sound_key("डीवीडी")
