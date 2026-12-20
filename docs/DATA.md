# Data sources and licences

Checked on 2026-12-20. Statistics for the prepared splits are in [results/data_report.md](../results/data_report.md).

## Training: MUCS 2021 Hindi-English (sub-task 2)

- **Source:** [OpenSLR 104](https://openslr.org/104/), linked from the challenge's own
  [data page](https://navana-tech.github.io/MUCS2021/data.html).
- **Licence:** CC BY-SA 4.0 (stated on both pages). Research and educational use are allowed.
  Because of ShareAlike, models and data derived from it are released under CC BY-SA 4.0 too.
- **Content:** computer-science spoken tutorials, 16 kHz, 16-bit. 89.86 h train, 5.18 h test (official figures).
- **Format:** Kaldi style. The wav files are whole lectures; `transcripts/segments` gives
  `<utt_id> <recording_id> <start> <end>` and `transcripts/text` gives the transcript.
  `data.py` cuts each utterance out of its lecture.
- **Things we noticed in the test transcripts:**
  - English words appear in both scripts: `impress`, `document` in Latin, but `ऑफिस`, `स्लाइड`, `फॉन्ट` in Devanagari.
  - Segment times are whole seconds (0.0, 8.0, 21.0), so clip edges are coarse.
  - Punctuation inside numbers is dropped: LibreOffice "3.3.4" is written `334`.
  - There is one speaker id per recording (30 of each in the test set).
  - 4 of the 3,136 test utterances are longer than 30 s and are dropped (Whisper hears at most 30 s),
    so our MUCS test results are on **3,132** utterances.

## Out-of-domain test: CoSHE-500

- **Source:** [Trelis/CoSHE-500](https://huggingface.co/datasets/Trelis/CoSHE-500), a 500-clip subset of
  `soketlabs/CoSHE-Eval`, pinned to revision `3da116ba`.
- **Licence:** CC-BY-NC-4.0 (attribution, non-commercial). Evaluation only; **never trained on**.
- **Content:** conversational Hinglish, clips of up to 30 s. Transcripts are verbatim, mixed script.
  Some clips are entirely English, and some Hindi words are romanised (`toh`, `maa`).

## Rejected fallback: addyo07/noisy-hinglish-asr

Not used, for three reasons found in its own README and SOURCES.md:

1. Its Hinglish audio comes from the MUCS train partition, so it adds no new speech.
2. It is labelled Apache-2.0, which conflicts with the CC BY-SA 4.0 licence of that MUCS audio.
3. Its "golden" evaluation set includes 100 clips from CoSHE-500, our held-out test set.

An unofficial pre-segmented mirror, `dianavdavidson/MUCS-Hinglish`, also exists. We use the official
OpenSLR archives instead, because the mirror's processing is undocumented and it states the wrong licence (CC-BY-4.0).
