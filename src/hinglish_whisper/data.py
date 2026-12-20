"""Download and prepare the datasets.

Every prepared split ends up in the same simple format:

    data/processed/<split>/clips/<utt_id>.wav    16 kHz, mono, 16-bit PCM
    data/processed/<split>/manifest.jsonl        one JSON object per clip:
        {"id", "audio", "text", "duration", "recording", "speaker"}

MUCS 2021 (OpenSLR 104) ships in Kaldi format: whole lecture recordings plus
  text      <utt_id> <transcript words...>
  segments  <utt_id> <recording_id> <start_sec> <end_sec>
so we cut each utterance out of its recording using the segments file.

Commands:
  python -m hinglish_whisper.data download-mucs --split test
  python -m hinglish_whisper.data prepare-mucs  --split test     # also: blind, then train
  python -m hinglish_whisper.data prepare-coshe
"""

from __future__ import annotations

import io
import json
import random
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from .config import config_arg_parser, load_config
from .normalize import normalize

# --------------------------------------------------------------------------- audio


def to_mono_16k(audio: np.ndarray, sr: int, target_sr: int = 16000) -> np.ndarray:
    """Convert audio to mono float32 at `target_sr`.

    soundfile returns shape (samples,) for mono and (samples, channels) for
    multi-channel audio. We average the channels, then resample with soxr
    (a high-quality resampler that low-pass filters first, so no aliasing).
    """
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        audio = soxr.resample(audio, sr, target_sr).astype(np.float32)
    return audio


def load_audio(path: str | Path, target_sr: int = 16000) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return to_mono_16k(audio, sr, target_sr)


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr, subtype="PCM_16")


# ------------------------------------------------------------------- Kaldi files


def read_kaldi_text(path: Path) -> dict[str, str]:
    """`text` file: '<utt_id> word word ...' -> {utt_id: 'word word ...'}."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if parts:
            out[parts[0]] = parts[1] if len(parts) > 1 else ""
    return out


def read_kaldi_segments(path: Path) -> dict[str, tuple[str, float, float]]:
    """`segments` file: '<utt_id> <rec_id> <start> <end>' -> {utt_id: (rec_id, start, end)}."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 4:
            out[parts[0]] = (parts[1], float(parts[2]), float(parts[3]))
    return out


def read_kaldi_map(path: Path) -> dict[str, str]:
    """Two-column Kaldi files such as utt2spk: '<key> <value>'."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            out[parts[0]] = parts[1].strip()
    return out


def find_one(root: Path, name: str) -> Path | None:
    hits = sorted(root.rglob(name))
    if len(hits) > 1:
        raise RuntimeError(f"expected one '{name}' under {root}, found {hits}")
    return hits[0] if hits else None


def build_utterances(root: Path, min_dur: float, max_dur: float) -> tuple[list[dict], dict]:
    """Join text + segments (+ utt2spk if present) into a list of utterances and filter them.

    Returns (utterances, stats). `stats` counts what was dropped and why, so the
    data report can show it.
    """
    root = Path(root)
    text_path, seg_path = find_one(root, "text"), find_one(root, "segments")
    if text_path is None or seg_path is None:
        raise FileNotFoundError(f"no Kaldi 'text' and 'segments' files under {root}")
    texts = read_kaldi_text(text_path)
    segments = read_kaldi_segments(seg_path)
    spk_path = find_one(root, "utt2spk")
    utt2spk = read_kaldi_map(spk_path) if spk_path else {}
    wavs = {p.stem: p for p in root.rglob("*.wav")}

    stats = defaultdict(int)
    stats["in_text_file"] = len(texts)
    utts = []
    for utt_id, text in texts.items():
        if utt_id not in segments:
            stats["dropped_no_segment"] += 1
            continue
        rec, start, end = segments[utt_id]
        if rec not in wavs:
            stats["dropped_no_audio"] += 1
            continue
        duration = round(end - start, 3)
        if not text.strip():
            stats["dropped_empty_text"] += 1
            continue
        if duration < min_dur:
            stats["dropped_too_short"] += 1
            continue
        if duration > max_dur:
            stats["dropped_too_long"] += 1
            continue
        utts.append({
            "id": utt_id, "text": text.strip(), "duration": duration,
            "recording": rec, "speaker": utt2spk.get(utt_id),
            "start": start, "end": end, "wav": str(wavs[rec]),
        })
    stats["kept"] = len(utts)
    return utts, dict(stats)


# ----------------------------------------------------------------- subsetting


def select_by_recording(utts: list[dict], hours: float | None, seed: int,
                        exclude: set[str] = frozenset()) -> list[dict]:
    """Pick whole recordings at random until `hours` of audio is reached.

    We split by recording (one lecture), not by utterance: utterances from the
    same lecture share speaker, room and topic, so mixing them across train and
    validation would make validation look better than it really is.
    """
    by_rec = defaultdict(list)
    for u in utts:
        if u["recording"] not in exclude:
            by_rec[u["recording"]].append(u)
    recs = sorted(by_rec)
    random.Random(seed).shuffle(recs)
    chosen, total = [], 0.0
    for rec in recs:
        if hours is not None and total >= hours * 3600:
            break
        chosen.extend(by_rec[rec])
        total += sum(u["duration"] for u in by_rec[rec])
    return chosen


# --------------------------------------------------------------- manifests


def write_manifest(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cut_clips(utts: list[dict], out_dir: Path, sr: int) -> list[dict]:
    """Cut each utterance out of its recording and save it as its own 16 kHz mono wav.

    Recordings are loaded one at a time (each is a few minutes long), so memory
    stays small even for the 90-hour training set.
    """
    out_dir = Path(out_dir)
    by_rec = defaultdict(list)
    for u in utts:
        by_rec[u["wav"]].append(u)
    rows = []
    for i, (wav, group) in enumerate(sorted(by_rec.items()), 1):
        audio = load_audio(wav, sr)
        for u in group:
            a, b = int(round(u["start"] * sr)), int(round(u["end"] * sr))
            clip = audio[a:b]
            clip_path = out_dir / "clips" / f"{u['id']}.wav"
            write_wav(clip_path, clip, sr)
            rows.append({"id": u["id"], "audio": str(clip_path), "text": u["text"],
                         "duration": round(len(clip) / sr, 3),
                         "recording": u["recording"], "speaker": u["speaker"]})
        if i % 20 == 0 or i == len(by_rec):
            print(f"  cut {i}/{len(by_rec)} recordings", flush=True)
    rows.sort(key=lambda r: r["id"])
    return rows


# ------------------------------------------------------------- downloading


def download(url: str, dest: Path) -> Path:
    """Download `url` to `dest`, resuming a partial file if one exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = dest.stat().st_size if dest.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    try:
        response = urllib.request.urlopen(req)
    except urllib.error.HTTPError as exc:
        # A range starting exactly at EOF is unsatisfiable for a complete archive.
        if done and exc.code == 416 and exc.headers.get("Content-Range") == f"bytes */{done}":
            exc.close()
            return dest
        raise
    with response as resp:
        if done and resp.status != 206:  # server ignored the Range header: start over
            done = 0
        total = int(resp.headers.get("Content-Length", 0)) + done
        mode = "ab" if done else "wb"
        with open(dest, mode) as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if done % (100 << 20) < (1 << 20):
                    print(f"  {done / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
    return dest


def extract(archive: Path, dest: Path, skip: str | None = None) -> None:
    """Extract a tar archive. Members whose path contains `skip` are left out."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if not (skip and skip in m.name)]
        tar.extractall(dest, members=members, filter="data")  # 'data' filter refuses unsafe paths


# --------------------------------------------------------------- commands


def mucs_raw_dir(cfg: dict, split: str) -> Path:
    return Path(cfg["paths"]["raw_dir"]) / "mucs" / split


def cmd_download_mucs(cfg: dict, split: str) -> None:
    url = cfg["data"]["mucs"][f"url_{split}"]
    archive = Path(cfg["paths"]["raw_dir"]) / Path(url).name
    print(f"downloading {url}")
    download(url, archive)
    print(f"extracting to {mucs_raw_dir(cfg, split)}")
    # the blind-test package also holds the Bengali-English blind test, which we do not need
    extract(archive, mucs_raw_dir(cfg, split), skip="/bengali" if split == "blind" else None)


def remove_test_overlap(utts: list[dict], processed: Path) -> tuple[list[dict], dict]:
    """Drop training utterances whose normalised transcript equals a test sentence.

    The MUCS paper reports that 33.9% of the official Hindi-English test sentences
    also occur in train. Training on them would let the model memorise test
    sentences and inflate the in-domain score. Both test sets must be prepared first.
    """
    stats = {}
    for name in ("mucs_test", "mucs_blind"):
        manifest = processed / name / "manifest.jsonl"
        if not manifest.exists():
            raise FileNotFoundError(f"prepare {name} before train, so overlaps can be removed: {manifest}")
        test_texts = {normalize(r["text"]) for r in read_manifest(manifest)}
        before = len(utts)
        utts = [u for u in utts if normalize(u["text"]) not in test_texts]
        stats[f"dropped_same_text_as_{name}"] = before - len(utts)
    stats["kept_after_overlap_removal"] = len(utts)
    return utts, stats


def cmd_prepare_mucs(cfg: dict, split: str) -> None:
    d, seed = cfg["data"], cfg["seed"]
    processed = Path(cfg["paths"]["processed_dir"])
    raw = mucs_raw_dir(cfg, split)
    if split == "blind":
        raw = raw / "subtask2_blindtest_wReadme" / "hindi"
    utts, stats = build_utterances(raw, d["min_duration"], d["max_duration"])
    if split == "train":
        utts, overlap = remove_test_overlap(utts, processed)
        stats.update(overlap)
    print(f"MUCS {split}: {stats}")
    if split in ("test", "blind"):
        plan = {f"mucs_{split}": utts}
    else:
        val = select_by_recording(utts, d["val_hours"], seed)
        val_recs = {u["recording"] for u in val}
        train = select_by_recording(utts, d["train_hours"], seed + 1, exclude=val_recs)
        plan = {"mucs_val": val, "mucs_train": train}
    for name, subset in plan.items():
        out = processed / name
        if out.exists():
            shutil.rmtree(out)
        print(f"writing {name}: {len(subset)} clips, {sum(u['duration'] for u in subset) / 3600:.2f} h")
        rows = cut_clips(subset, out, d["sample_rate"])
        write_manifest(rows, out / "manifest.jsonl")
        (out / "filter_stats.json").write_text(json.dumps(stats, indent=2))
    if split == "blind":
        # keep the official scoring files (T-WER word mapping, spoken-punctuation mapping) with the data
        inference = mucs_raw_dir(cfg, "blind") / "subtask2_blindtest_wReadme" / "inference"
        for f in ("hin2engwords.txt", "punct.mapping.txt"):
            shutil.copy(inference / f, processed / "mucs_blind" / f)


def cmd_prepare_coshe(cfg: dict) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    c, sr = cfg["data"]["coshe"], cfg["data"]["sample_rate"]
    path = hf_hub_download(c["repo_id"], c["filename"], repo_type="dataset", revision=c["revision"])
    table = pq.read_table(path)
    out = Path(cfg["paths"]["processed_dir"]) / "coshe"
    if out.exists():
        shutil.rmtree(out)
    rows = []
    for i, rec in enumerate(table.to_pylist()):
        audio, orig_sr = sf.read(io.BytesIO(rec["audio"]["bytes"]), dtype="float32")
        audio = to_mono_16k(audio, orig_sr, sr)
        utt_id = f"coshe_{i:04d}"
        clip_path = out / "clips" / f"{utt_id}.wav"
        write_wav(clip_path, audio, sr)
        rows.append({"id": utt_id, "audio": str(clip_path), "text": rec["transcription"].strip(),
                     "duration": round(len(audio) / sr, 3), "recording": None, "speaker": None})
    write_manifest(rows, out / "manifest.jsonl")
    print(f"CoSHE-500: {len(rows)} clips, {sum(r['duration'] for r in rows) / 3600:.2f} h")


def main(argv: list[str] | None = None) -> None:
    parser = config_arg_parser("Download and prepare datasets")
    parser.add_argument("command", choices=["download-mucs", "prepare-mucs", "prepare-coshe"])
    parser.add_argument("--split", choices=["train", "test", "blind"], default="test")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    if args.command == "download-mucs":
        cmd_download_mucs(cfg, args.split)
    elif args.command == "prepare-mucs":
        cmd_prepare_mucs(cfg, args.split)
    else:
        cmd_prepare_coshe(cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
