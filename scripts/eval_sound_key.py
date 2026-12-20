"""Measure how well sound_key() matches English words with their Devanagari spellings.

Ground truth: hin2engwords.txt from the MUCS 2021 blind-test package (the official
T-WER mapping, built with Google transliteration plus manual correction).
The pairs are split 50/50 with a fixed seed: tune on 'dev', report 'test' once.

    python scripts/eval_sound_key.py --split dev
    python scripts/eval_sound_key.py --split test --save   # writes results/sound_key_eval.json
"""

import argparse
import json
import random
from pathlib import Path

from hinglish_whisper.normalize import normalize, sound_key, sounds_alike, word_script

MAPPING = Path("data/processed/mucs_blind/hin2engwords.txt")


def load_pairs() -> list[tuple[str, str]]:
    pairs = set()
    for line in MAPPING.read_text(encoding="utf-8").splitlines():
        parts = normalize(line).split()
        # keep one-word-to-one-word pairs; multi-word English targets cannot be a single substitution
        if len(parts) == 2 and word_script(parts[0]) == "deva" and word_script(parts[1]) == "latin":
            pairs.add((parts[0], parts[1]))
    return sorted(pairs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--show", type=int, default=0, help="print this many misses")
    args = ap.parse_args()

    pairs = load_pairs()
    rng = random.Random(0)
    shuffled = pairs[:]
    rng.shuffle(shuffled)
    half = len(shuffled) // 2
    split = shuffled[:half] if args.split == "dev" else shuffled[half:]

    exact = sum(sound_key(d) == sound_key(e) for d, e in split)
    alike = [(d, e) for d, e in split if sounds_alike(d, e)]

    # Negatives: each Devanagari word against 20 English words from OTHER pairs.
    english = [e for _, e in split]
    neg_total = neg_hits = 0
    neg_examples = []
    for d, e in split:
        for other in rng.sample(english, 21):
            if other == e:
                continue
            neg_total += 1
            if sounds_alike(d, other):
                neg_hits += 1
                neg_examples.append((d, other))
            if neg_total % 20 == 0:
                break

    result = {
        "split": args.split, "pairs": len(split), "total_pairs_in_file": len(pairs),
        "recall_exact_key_pct": round(100 * exact / len(split), 1),
        "recall_sounds_alike_pct": round(100 * len(alike) / len(split), 1),
        "negatives_tested": neg_total,
        "false_match_pct": round(100 * neg_hits / neg_total, 2),
        "false_match_examples": neg_examples[:15],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.show:
        misses = [(d, e, sound_key(d), sound_key(e)) for d, e in split if (d, e) not in set(alike)]
        for m in misses[: args.show]:
            print("MISS", *m)
    if args.save:
        Path("results/sound_key_eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
