"""Text normalisation and script tools for Hinglish.

`normalize()` is the ONE function applied identically to references, Whisper
baseline output, fine-tuned output and any API output before scoring.

The script-aware tools (`fold_spelling`, `sound_key`, `sounds_alike`) are used
only by the script-aware WER in evaluate.py.
"""

from __future__ import annotations

import re
import unicodedata

# ----------------------------------------------------------------- normalize()

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
APOSTROPHES = "'\u2018\u2019`\u00b4"  # ' ‘ ’ ` ´


def is_punct_or_symbol(ch: str) -> bool:
    """True for Unicode punctuation (P*) and symbols (S*): . , ! ? । @ + $ = _ and so on."""
    return unicodedata.category(ch)[0] in "PS"


def normalize(text: str) -> str:
    """Normalise a transcript for scoring. The five rules, in order:

    1. Unicode NFC, and lowercase (only Latin letters have case).
    2. Devanagari digits ०-९ become 0-9. Numbers stay as digits; we never turn
       digits into words or words into digits.
    3. Punctuation between two digits is deleted: 3.3.4 -> 334, 2,000 -> 2000
       (MUCS writes version numbers like 334).
    4. Apostrophes are deleted: you're -> youre (CoSHE writes it this way).
    5. Every other punctuation mark or symbol becomes a space; spaces are collapsed.
    """
    text = unicodedata.normalize("NFC", text).lower()                    # rule 1
    text = text.translate(DEVANAGARI_DIGITS)                             # rule 2
    chars = list(text)
    for i in range(1, len(chars) - 1):                                   # rule 3
        if chars[i - 1].isdigit() and chars[i + 1].isdigit() and is_punct_or_symbol(chars[i]):
            chars[i] = ""
    text = "".join(c for c in chars if c not in APOSTROPHES)             # rule 4
    text = "".join(" " if is_punct_or_symbol(c) else c for c in text)    # rule 5
    return unicodedata.normalize("NFC", " ".join(text.split()))


# ----------------------------------------------------------- script detection


def char_script(ch: str) -> str:
    cp = ord(ch)
    if 0x0900 <= cp <= 0x097F or 0xA8E0 <= cp <= 0xA8FF:  # Devanagari + Devanagari Extended
        return "deva"
    if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0xFB50 <= cp <= 0xFEFF:
        return "arabic"  # Whisper sometimes writes Hindi speech as Urdu, in Arabic script
    if ch.isascii() and ch.isalpha():
        return "latin"
    if unicodedata.category(ch).startswith("L") and "LATIN" in unicodedata.name(ch, ""):
        return "latin"  # accented Latin letters such as é
    if ch.isdigit():
        return "digit"
    return "other"


def word_script(word: str) -> str:
    """Script of one word: 'deva', 'latin', 'arabic', 'digit', 'mixed' or 'other' (punctuation only).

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
    """Unicode NFC and collapsed whitespace only (kept for reference; scoring uses normalize())."""
    return " ".join(unicodedata.normalize("NFC", text).split())


# ------------------------------------------------- script-aware scoring tools

NUKTA, VIRAMA, CHANDRABINDU, ANUSVARA = "\u093c", "\u094d", "\u0901", "\u0902"


def fold_spelling(word: str) -> str:
    """Remove Hindi spelling variation that does not change the word: drop the nukta
    (नज़र -> नजर) and write chandrabindu as anusvara (जहाँ -> जहां). Both datasets
    use both spellings of the same words."""
    w = unicodedata.normalize("NFD", word).replace(NUKTA, "").replace(CHANDRABINDU, ANUSVARA)
    return unicodedata.normalize("NFC", w)


# A rough romanisation, designed for matching English loanwords, not for reading.
CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh",
    "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d",
    "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r",
    "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
}
WITH_NUKTA = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f", "य": "y"}
VOWELS = {  # independent vowels and vowel signs (matras)
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri", "ए": "e", "ऐ": "ai",
    "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o",
    "ौ": "au", "ॉ": "o", "ॅ": "e", ANUSVARA: "n", CHANDRABINDU: "n", "ः": "h",
}
MATRAS = set("ािीुूृेैोौॉॅ")


LABIALS = set("पफबभम")


def romanize(word: str) -> str:
    """Devanagari -> rough Latin, for matching English loanwords.

    Each consonant carries an inherent 'a' unless a vowel sign or virama follows it.
    Hindi does not pronounce every inherent 'a' (schwa deletion):
      - word-final: बटन is 'batan', not 'batana';
      - between a vowel+consonant and a consonant+vowel (V C _ C V):
        इनफार्मेशन is 'infarmeshan', not 'inafarmeshan'.
    An anusvara before p/ph/b/bh/m is pronounced 'm' (थंबनेल -> 'thambnel').
    """
    w = unicodedata.normalize("NFD", word)
    seq = []  # list of (text, kind) with kind in {"C", "V", "schwa"}
    i = 0
    while i < len(w):
        c = w[i]
        if c in CONSONANTS:
            r = CONSONANTS[c]
            if i + 1 < len(w) and w[i + 1] == NUKTA:
                r = WITH_NUKTA.get(c, r)
                i += 1
            seq.append((r, "C"))
            nxt = w[i + 1] if i + 1 < len(w) else ""
            if nxt and nxt not in MATRAS and nxt != VIRAMA:
                seq.append(("a", "schwa"))
        elif c in (ANUSVARA, CHANDRABINDU):
            nxt = w[i + 1] if i + 1 < len(w) else ""
            seq.append(("m" if nxt in LABIALS else "n", "C"))
        elif c in VOWELS:
            seq.append((VOWELS[c], "V"))
        i += 1
    # word-final schwa is never pronounced
    if seq and seq[-1][1] == "schwa":
        seq.pop()
    # medial schwa deletion, right to left: V C [a] C V
    kind = lambda k: "V" if k == "schwa" else k
    for j in range(len(seq) - 3, 1, -1):
        if (seq[j][1] == "schwa" and seq[j - 1][1] == "C" and kind(seq[j - 2][1]) == "V"
                and seq[j + 1][1] == "C" and kind(seq[j + 2][1]) == "V"):
            del seq[j]
    return "".join(t for t, _ in seq)


LETTER_NAMES = dict(zip("abcdefghijklmnopqrstuvwxyz", [
    "e", "bi", "si", "di", "i", "ef", "ji", "ech", "ai", "je", "ke", "el", "em", "en", "o", "pi",
    "kyu", "ar", "es", "ti", "yu", "vi", "dablyu", "eks", "vai", "jed"]))

ENGLISH_SPELLING = [  # common English spellings -> how they sound (applied to Latin words only)
    (r"tion", "shan"), (r"sion", "shan"), (r"ture", "chur"),
    (r"^wr", "r"), (r"^kn", "n"), (r"igh", "i"), (r"qu", "kw"),
    (r"(?<=[aeiou])w(?![aeiou])", ""),   # 'w' that ends a vowel is part of the vowel: down, flow, view
    (r"c(?=[eiy])", "s"),                # soft c: office -> offise
    (r"g(?=[eiy])", "j"),                # soft g: image -> imaje
    (r"(?<=[^aeiou])e$", ""),            # silent final e: file -> fil
]


def sound_key(word: str) -> str:
    """A rough pronunciation key, comparable across scripts.

    Devanagari is romanised (see romanize). English spellings are rewritten towards
    their sound (ENGLISH_SPELLING). Then spellings of the same sound are merged
    (ph/f, c/k, z/j, w/v), 'h' is dropped, every run of vowels becomes 'V' and doubled
    letters are merged. Keeping vowel *positions* (V) stops short words like
    'in' (Vn) matching 'आने' (VnV).
    """
    if word_script(word) == "deva":
        w = romanize(word)
    else:
        w = re.sub(r"[^a-z0-9]", "", word.lower())
        if w and not re.search(r"[aeiouy0-9]", w):
            # no vowels: an acronym read letter by letter (dvd -> 'di vi di', like डीवीडी)
            w = "".join(LETTER_NAMES[c] for c in w)
        for pattern, repl in ENGLISH_SPELLING:
            w = re.sub(pattern, repl, w)
    w = re.sub(r"[^a-z0-9]", "", w)
    for a, b in (("ph", "f"), ("ck", "k"), ("x", "ks"), ("q", "k"), ("c", "k"),
                 ("w", "v"), ("z", "j"), ("h", "")):
        w = w.replace(a, b)
    w = re.sub(r"[aeiouy]+", "V", w)
    return re.sub(r"(.)\1+", r"\1", w)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def sounds_alike(a: str, b: str, min_consonants_for_fuzzy: int = 3) -> bool:
    """True if two words in DIFFERENT scripts plausibly are the same spoken word.

    Exact key match, or (for longer words only) keys one edit apart. Short words
    must match exactly, because short keys collide easily.
    """
    if {word_script(a), word_script(b)} != {"deva", "latin"}:
        return False
    ka, kb = sound_key(a), sound_key(b)
    if ka == kb:
        return True
    n_cons = min(sum(c != "V" for c in ka), sum(c != "V" for c in kb))
    return n_cons >= min_consonants_for_fuzzy and edit_distance(ka, kb) <= 1
