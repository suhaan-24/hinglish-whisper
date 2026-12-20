"""Sanity-check the metrics on the MUCS blind test with synthetic hypotheses.

Each hypothesis is the reference with (a) every English word that appears in the
official hin2engwords.txt mapping rewritten in Devanagari, (b) '.' spoken as 'dot',
(c) every 7th word deleted. So we know the 'truth': the cross-script words were all
heard correctly, and the deletions are the only real errors.

    python scripts/check_metrics_on_blind.py   # writes results/metric_check_blind.json
"""

import json
from pathlib import Path

from hinglish_whisper.data import read_manifest
from hinglish_whisper.evaluate import mucs_official, score

BLIND = Path("data/processed/mucs_blind")


def main() -> None:
    inverse = {}
    for line in (BLIND / "hin2engwords.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            inverse.setdefault(parts[1], parts[0])
    refs = [r["text"] for r in read_manifest(BLIND / "manifest.jsonl")]
    hyps = []
    for ref in refs:
        toks = [inverse.get(t, t) for t in ref.lower().split()]
        toks = ["dot" if t == "." else t for t in toks]
        hyps.append(" ".join(t for i, t in enumerate(toks) if i % 7 != 6))
    ours = score(refs, hyps)
    official = mucs_official(refs, hyps, BLIND / "punct.mapping.txt", BLIND / "hin2engwords.txt")
    result = {
        "utterances": ours["utterances"],
        "wer": round(ours["wer"], 2), "cer": round(ours["cer"], 2),
        "script_aware_wer": round(ours["script_aware_wer"], 2),
        "forgiven_cross_script": ours["forgiven_cross_script"],
        "official_wer": round(official["official_wer"], 2),
        "official_t_wer": round(official["official_t_wer"], 2),
        "top_forgiven_pairs": ours["forgiven_pairs"][:10],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    Path("results/metric_check_blind.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
