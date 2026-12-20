"""Text utilities for Hinglish transcripts.

Phase 1 only needs to tell which script a word is written in (for the data
report). The full normalisation function used for scoring is written in phase 2,
after we have looked at real transcripts.
"""

from __future__ import annotations

import unicodedata


def char_script(ch: str) -> str:
    cp = ord(ch)
    if 0x0900 <= cp <= 0x097F or 0xA8E0 <= cp <= 0xA8FF:  # Devanagari + Devanagari Extended
        return "deva"
    if ch.isascii() and ch.isalpha():
        return "latin"
    if unicodedata.category(ch).startswith("L") and "LATIN" in unicodedata.name(ch, ""):
        return "latin"  # accented Latin letters such as é
    if ch.isdigit():
        return "digit"
    return "other"


def word_script(word: str) -> str:
    """Script of one word: 'deva', 'latin', 'digit', 'mixed' or 'other' (punctuation only).

    Punctuation and symbols are ignored, so 'hello,' is 'latin'.
    Devanagari vowel signs (matras) are inside the Devanagari block, so 'दिखाओ' is 'deva'.
    """
    scripts = {char_script(c) for c in word} - {"other"}
    if not scripts:
        return "other"
    if len(scripts) == 1:
        return scripts.pop()
    return "mixed"


def utterance_switches(text: str) -> int:
    """Number of Devanagari<->Latin switch points between neighbouring words.

    Digits, punctuation and mixed words are skipped, so 'मुझे 2 blue' counts one switch.
    """
    seq = [s for s in (word_script(w) for w in text.split()) if s in ("deva", "latin")]
    return sum(1 for a, b in zip(seq, seq[1:]) if a != b)


def basic_clean(text: str) -> str:
    """Placeholder until phase 2: Unicode NFC and collapsed whitespace only."""
    return " ".join(unicodedata.normalize("NFC", text).split())
