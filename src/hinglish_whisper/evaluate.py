"""Scoring: WER, CER, script-aware WER, and the official MUCS 2021 WER / T-WER.

Every system (baseline, fine-tuned, API) is scored by `score()`, which applies the
same normalize() to references and hypotheses.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import jiwer
import torch
from torch.utils.data import DataLoader, Dataset

from .config import config_arg_parser, load_config
from .data import load_audio, read_manifest
from .normalize import fold_spelling, normalize, sounds_alike, utterance_switches, word_script


def _check_pairs(refs: list[str], hyps: list[str]) -> None:
    if len(refs) != len(hyps):
        raise ValueError(f"got {len(refs)} references but {len(hyps)} predictions")
    if any(not isinstance(h, str) for h in hyps):
        raise ValueError("missing prediction (use an empty string for a silent output)")


def _drop_empty_refs(refs: list[str], hyps: list[str]) -> tuple[list[str], list[str], int]:
    """WER is undefined for an empty reference (any output would be 100% insertions).
    Like the official MUCS script, such utterances are skipped and counted."""
    pairs = [(r, h) for r, h in zip(refs, hyps, strict=True) if r]
    if not pairs:
        raise ValueError("no nonempty references to score")
    return [p[0] for p in pairs], [p[1] for p in pairs], len(refs) - len(pairs)


def script_aware_wer(refs: list[str], hyps: list[str]) -> dict:
    """WER that does not punish writing a word in the 'other' script.

    1. Fold spelling variants in both texts (nukta dropped, chandrabindu -> anusvara).
    2. Align reference and hypothesis words as for normal WER.
    3. A substituted pair counts as correct if the two words are in different scripts
       and sound alike (normalize.sounds_alike), e.g. reference 'फॉन्ट', hypothesis 'font'.

    Every forgiven pair is returned, so the metric can be audited.
    """
    _check_pairs(refs, hyps)
    fold = lambda t: " ".join(fold_spelling(w) for w in t.split())
    refs, hyps = [fold(r) for r in refs], [fold(h) for h in hyps]
    if not any(refs):
        raise ValueError("no nonempty references after spelling normalization")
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
    _check_pairs(references, hypotheses)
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
    _check_pairs(references, hypotheses)
    punct, words = _read_mapping(punct_mapping), _read_mapping(word_mapping)
    refs = [" ".join(r.lower().split()) for r in references]
    hyps = [" ".join(punct.get(t, t) for t in h.lower().split()) for h in hypotheses]
    refs, hyps, skipped = _drop_empty_refs(refs, hyps)
    t_hyps = [" ".join(words.get(t, t) for t in h.split()) for h in hyps]
    return {"official_wer": 100 * jiwer.wer(refs, hyps),
            "official_t_wer": 100 * jiwer.wer(refs, t_hyps),
            "skipped_empty_refs": skipped}


# ------------------------------------------------------------- running models
#
#   python -m hinglish_whisper.evaluate --model openai/whisper-small \
#       --sets mucs_test mucs_blind coshe --languages hi none --out results/baseline.json


class AudioFeatures(Dataset):
    """Manifest rows -> (log-Mel features, row index). Computed in DataLoader workers."""

    def __init__(self, rows: list[dict], feature_extractor, sample_rate: int = 16000):
        self.rows, self.fe, self.sr = rows, feature_extractor, sample_rate

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        audio = load_audio(self.rows[i]["audio"], self.sr)
        feats = self.fe(audio, sampling_rate=self.sr, return_tensors="pt").input_features[0]
        return feats, i


# Transformers adaptation of Whisper temperature fallback. Retry repetitive output
# (compression ratio above 1.35 on token bytes) or low-confidence output
# (mean log-probability below -1) at the next temperature.
FALLBACK = {"temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), "top_k": 50, "top_p": 1.0,
            "compression_ratio_threshold": 1.35, "logprob_threshold": -1.0}
PREFIX_TOKENS = 4  # <|startoftranscript|><|xx|><|transcribe|><|notimestamps|>


def transcribe(model, processor, rows: list[dict], language: str | None, batch_size: int,
               num_workers: int = 2, decoding: str = "fallback", seed: int = 0,
               progress_seconds: float = 60) -> dict:
    """Decode every row. language='hi' forces Hindi; None lets Whisper detect it per clip.

    decoding='greedy': temperature 0 only. decoding='fallback': greedy, then FALLBACK's
    re-decoding at higher temperatures for repetitive or unconfident outputs; sampling is
    seeded, so a run is repeatable on the same hardware and batch size.

    Output length is capped by the generation config's max_length = 448, the decoder's
    full capacity (prefix tokens included). Outputs that reach the cap are counted.

    Check progress at batch boundaries. Estimate time left from audio duration
    because the long clips come first.

    Clips are processed longest first: transcripts of similar length end up in the same
    batch (less padding in the decoder), and an out-of-memory error shows up immediately.
    """
    device, dtype = model.device, model.dtype
    order = sorted(range(len(rows)), key=lambda i: -rows[i]["duration"])
    loader = DataLoader(AudioFeatures([rows[i] for i in order], processor.feature_extractor),
                        batch_size=batch_size, num_workers=num_workers)
    hyps, detected = [None] * len(rows), [None] * len(rows)
    extra = FALLBACK if decoding == "fallback" else {}
    cap = model.generation_config.max_length - PREFIX_TOKENS
    eos = model.generation_config.eos_token_id
    hit_cap = 0
    torch.manual_seed(seed)
    id_to_lang = {v: k.strip("<|>") for k, v in model.generation_config.lang_to_id.items()}
    print("  Starting the longest clips first. Next update after the first batch.", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    audio_total = sum(r["duration"] for r in rows)
    done_clips, done_audio, last_print = 0, 0.0, None
    for feats, idx in loader:
        feats = feats.to(device, dtype)
        with torch.inference_mode():
            if language is None:
                lang_ids = model.detect_language(input_features=feats).tolist()
                langs = [id_to_lang[t] for t in lang_ids]
            else:
                langs = [language] * len(idx)
            out = model.generate(input_features=feats, language=langs, task="transcribe",
                                 num_beams=1, do_sample=False, **extra)
        hit_cap += int(((out != eos).sum(dim=1) >= cap).sum())
        texts = processor.tokenizer.batch_decode(out, skip_special_tokens=True)
        for j, text, lang in zip(idx.tolist(), texts, langs, strict=True):
            hyps[order[j]] = text.strip()
            detected[order[j]] = lang
        done_clips += len(idx)
        done_audio += sum(rows[order[j]]["duration"] for j in idx.tolist())
        now = time.perf_counter()
        if last_print is None or now - last_print >= progress_seconds or done_clips == len(rows):
            last_print, elapsed = now, now - start
            left = elapsed * (audio_total - done_audio) / done_audio
            print(f"  {done_clips}/{len(rows)} clips, {elapsed / 60:.1f} min elapsed, "
                  f"about {left / 60:.0f} min left", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return {"hyps": hyps, "languages": detected, "seconds": seconds,
            "rtf": seconds / audio_total, "hit_length_cap": hit_cap}


def script_mix(texts: list[str]) -> dict:
    """Which scripts the model wrote in: % of words per script, % of utterances that switch."""
    words = Counter(word_script(w) for t in texts for w in normalize(t).split())
    total = sum(words.values()) or 1
    return {"word_script_pct": {k: round(100 * v / total, 2) for k, v in words.most_common()},
            "utterances_switching_pct": round(100 * sum(utterance_switches(normalize(t)) > 0 for t in texts)
                                              / max(1, len(texts)), 2)}


def environment() -> dict:
    packages = ("transformers", "numpy", "scipy", "matplotlib", "pyarrow", "soundfile", "soxr", "jiwer")
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            **{name: version(name) for name in packages},
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.machine()}


def code_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def save_report(path: Path, report: dict) -> None:
    """Only replace the last good report once the new JSON can be read back."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # A rename must stay on one filesystem. Drive is a separate mount on Colab.
    scratch = Path(tempfile.gettempdir())
    if scratch.stat().st_dev != path.parent.stat().st_dev:
        scratch = path.parent
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        pending = Path(directory) / path.name
        pending.write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
        if json.loads(pending.read_text(encoding="utf-8")) != report:
            raise ValueError("saved report failed verification")
        pending.replace(path)


def load_report(path: Path, settings: dict, resume: bool) -> dict:
    if resume and path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
        changed = [key for key, value in settings.items() if key not in report or report[key] != value]
        if changed:
            raise ValueError(f"{path} has different or missing settings ({', '.join(changed)}). "
                             "Use the original settings or a new output file.")
        return report
    return {**settings, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "results": {}, "predictions": {}, "detected_by_id": {}, "manifests": {}}


def summary_table(results: dict) -> str:
    lines = ["| test set | language | WER | CER | script-aware WER | official WER / T-WER | hit cap | RTF |",
             "|---|---|---|---|---|---|---|---|"]
    for name, modes in results.items():
        for mode, m in modes.items():
            off = m.get("official")
            off_s = f"{off['official_wer']:.2f} / {off['official_t_wer']:.2f}" if off else "-"
            lines.append(f"| {name} | {mode} | {m['wer']:.2f} | {m['cer']:.2f} | "
                         f"{m['script_aware_wer']:.2f} | {off_s} | {m.get('hit_length_cap', '-')} | {m['rtf']:.4f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    from huggingface_hub import hf_hub_download
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    parser = config_arg_parser("Evaluate a Whisper model on prepared test sets")
    parser.add_argument("--model", required=True, help="hub id or local folder")
    parser.add_argument("--sets", nargs="+", default=["mucs_test", "mucs_blind", "coshe"])
    parser.add_argument("--languages", nargs="+", default=["hi", "none"], help="'hi' and/or 'none' (auto-detect)")
    parser.add_argument("--decoding", choices=["fallback", "greedy"], default="fallback",
                        help="'fallback' (Transformers temperature fallback) or plain greedy")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None, help="only for quick checks; never for reported numbers")
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true",
                        help="keep finished (set, language) runs already in --out and do only the rest")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    processed = Path(cfg["paths"]["processed_dir"])

    cuda = torch.cuda.is_available()
    # Load the tokenizer and weights from the same Hub snapshot, even if main moves.
    revision = None
    if not Path(args.model).is_dir():
        revision = Path(hf_hub_download(args.model, "config.json")).parent.name
    processor = WhisperProcessor.from_pretrained(args.model, revision=revision)
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, revision=revision,
        dtype=torch.float16 if cuda else torch.float32).to("cuda" if cuda else "cpu").eval()
    # A fine-tuned model saves language='hindi' in its generation config; clear it so
    # that 'none' really means auto-detect. Every call below passes the language explicitly.
    model.generation_config.language = None
    model.generation_config.forced_decoder_ids = None

    out_path = Path(args.out)
    decoding = {"strategy": args.decoding, "task": "transcribe", "num_beams": 1,
                "seed": cfg["seed"], "max_length": model.generation_config.max_length,
                "batch_size": args.batch_size, "num_workers": args.num_workers, "dtype": str(model.dtype)}
    if args.decoding == "fallback":
        decoding.update(FALLBACK, temperature=list(FALLBACK["temperature"]))
    settings = {"model": args.model, "model_revision": revision, "code_commit": code_commit(),
                "environment": environment(), "decoding": decoding, "max_samples": args.max_samples}
    report = load_report(out_path, settings, args.resume)

    for name in args.sets:
        manifest = processed / name / "manifest.jsonl"
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if report["manifests"].setdefault(name, digest) != digest:
            raise ValueError(f"{manifest} changed since the previous run")
        rows = read_manifest(manifest)
        if args.max_samples:
            rows = rows[: args.max_samples]
        refs = [r["text"] for r in rows]
        ids = [r["id"] for r in rows]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"{manifest} is empty or contains duplicate clip IDs")
        report["results"].setdefault(name, {})
        report["predictions"].setdefault(name, {})
        for lang in args.languages:
            if lang in report["results"][name]:
                if report["predictions"][name][lang].keys() != set(ids):
                    raise ValueError(f"incomplete predictions for {name}, language={lang}")
                if lang == "none" and report["detected_by_id"][name].keys() != set(ids):
                    raise ValueError(f"incomplete language detections for {name}")
                print(f"{name}, language={lang}: already done, skipping")
                continue
            print(f"{name}: {len(rows)} clips, language={lang}", flush=True)
            run = transcribe(model, processor, rows, None if lang == "none" else lang,
                             args.batch_size, num_workers=args.num_workers,
                             decoding=args.decoding, seed=cfg["seed"])
            m = score(refs, run["hyps"])
            m["forgiven_pairs"] = m["forgiven_pairs"][:50]  # the full list is reproducible from predictions
            if name == "mucs_blind":
                m["official"] = mucs_official(refs, run["hyps"], processed / name / "punct.mapping.txt",
                                              processed / name / "hin2engwords.txt")
            if lang == "none":
                m["detected_languages"] = dict(Counter(run["languages"]).most_common())
                report["detected_by_id"][name] = dict(zip(ids, run["languages"], strict=True))
            m["hyp_script_mix"] = script_mix(run["hyps"])
            m["hit_length_cap"] = run["hit_length_cap"]
            m["seconds"], m["rtf"] = round(run["seconds"], 2), run["rtf"]
            report["results"][name][lang] = m
            report["predictions"][name][lang] = dict(zip(ids, run["hyps"], strict=True))
            save_report(out_path, report)
            print(f"  WER {m['wer']:.2f}  CER {m['cer']:.2f}  script-aware WER {m['script_aware_wer']:.2f}"
                  f"  hit length cap {m['hit_length_cap']}  ({m['seconds']:.0f} s)", flush=True)
    print("\n" + summary_table(report["results"]))
    print(f"\nsaved {args.out}")
    return report


if __name__ == "__main__":
    main(sys.argv[1:])
