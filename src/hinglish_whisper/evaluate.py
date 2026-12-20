"""Scoring: WER, CER, script-aware WER, and the official MUCS 2021 WER / T-WER.

Every system (baseline, fine-tuned, API) is scored by `score()`, which applies the
same normalize() to references and hypotheses.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import jiwer

from .normalize import fold_spelling, normalize, sounds_alike


def _drop_empty_refs(refs: list[str], hyps: list[str]) -> tuple[list[str], list[str], int]:
    """WER is undefined for an empty reference (any output would be 100% insertions).
    Like the official MUCS script, such utterances are skipped and counted."""
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    return [p[0] for p in pairs], [p[1] for p in pairs], len(refs) - len(pairs)


def script_aware_wer(refs: list[str], hyps: list[str]) -> dict:
    """WER that does not punish writing a word in the 'other' script.

    1. Fold spelling variants in both texts (nukta dropped, chandrabindu -> anusvara).
    2. Align reference and hypothesis words as for normal WER.
    3. A substituted pair counts as correct if the two words are in different scripts
       and sound alike (normalize.sounds_alike), e.g. reference 'फॉन्ट', hypothesis 'font'.

    Every forgiven pair is returned, so the metric can be audited.
    """
    fold = lambda t: " ".join(fold_spelling(w) for w in t.split())
    refs, hyps = [fold(r) for r in refs], [fold(h) for h in hyps]
    out = jiwer.process_words(refs, hyps)
    forgiven = Counter()
    for ref_words, hyp_words, chunks in zip(out.references, out.hypotheses, out.alignments):
        for ch in chunks:
            if ch.type != "substitute":
                continue
            for r, h in zip(ref_words[ch.ref_start_idx:ch.ref_end_idx], hyp_words[ch.hyp_start_idx:ch.hyp_end_idx]):
                if sounds_alike(r, h):
                    forgiven[(r, h)] += 1
    n_ref = sum(len(r) for r in out.references)
    errors = out.substitutions + out.deletions + out.insertions - sum(forgiven.values())
    return {"script_aware_wer": 100 * errors / n_ref,
            "forgiven_cross_script": sum(forgiven.values()),
            "forgiven_pairs": [[r, h, n] for (r, h), n in forgiven.most_common()]}


def score(references: list[str], hypotheses: list[str]) -> dict:
    """All our metrics, as percentages. Inputs are raw texts; normalize() is applied here."""
    refs, hyps, skipped = _drop_empty_refs([normalize(r) for r in references],
                                           [normalize(h) for h in hypotheses])
    w = jiwer.process_words(refs, hyps)
    c = jiwer.process_characters(refs, hyps)
    n_ref = sum(len(r) for r in w.references)
    return {
        "utterances": len(refs), "skipped_empty_refs": skipped, "ref_words": n_ref,
        "wer": 100 * w.wer, "substitutions": w.substitutions, "deletions": w.deletions,
        "insertions": w.insertions, "cer": 100 * c.cer,
        **script_aware_wer(refs, hyps),
    }


# ------------------------------------------------------ official MUCS scorer


def _read_mapping(path: Path) -> dict[str, str]:
    """First occurrence wins, as in the official compute_wer.py."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts and parts[0] not in out:
            out[parts[0]] = " ".join(parts[1:])
    return out


def mucs_official(references: list[str], hypotheses: list[str],
                  punct_mapping: Path, word_mapping: Path) -> dict:
    """Re-implementation of the MUCS 2021 blind-test scorer (inference/compute_wer.py).

    It does NOT use our normalize(): it only lowercases, maps spoken punctuation words
    in the hypothesis to symbols ('dot' -> '.'), and for T-WER also maps Devanagari
    spellings of English words to English ('फॉन्ट' -> 'font'). Kept separate so our
    numbers can be compared with the challenge leaderboard.
    """
    punct, words = _read_mapping(punct_mapping), _read_mapping(word_mapping)
    refs = [" ".join(r.lower().split()) for r in references]
    hyps = [" ".join(punct.get(t, t) for t in h.lower().split()) for h in hypotheses]
    refs, hyps, skipped = _drop_empty_refs(refs, hyps)
    t_hyps = [" ".join(words.get(t, t) for t in h.split()) for h in hyps]
    return {"official_wer": 100 * jiwer.wer(refs, hyps),
            "official_t_wer": 100 * jiwer.wer(refs, t_hyps),
            "skipped_empty_refs": skipped}
