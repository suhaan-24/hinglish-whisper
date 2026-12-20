# Data sources and licences

Checked on 2026-12-20. Statistics for the prepared splits are in [results/data_report.md](../results/data_report.md).

## Training: MUCS 2021 Hindi-English (sub-task 2)

- **Source:** [OpenSLR 104](https://openslr.org/104/), linked from the challenge's own
  [data page](https://navana-tech.github.io/MUCS2021/data.html).
- **Licence:** CC BY-SA 4.0 (stated on both pages). Research and educational use are allowed.
  We plan to release the fine-tuned model under CC BY-SA 4.0. The licence's
  [ShareAlike terms](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en#s3b)
  apply when sharing adapted material.
- **Content:** computer-science spoken tutorials, 16 kHz, 16-bit. 89.86 h train, 5.18 h test (official figures).
- **Format:** Kaldi style. The wav files are whole lectures; `transcripts/segments` gives
  `<utt_id> <recording_id> <start> <end>` and `transcripts/text` gives the transcript.
  `data.py` cuts each utterance out of its lecture.
- **Things we noticed in the test transcripts:**
  - English words appear in both scripts: `impress`, `document` in Latin, but `ऑफिस`, `स्लाइड`, `फॉन्ट` in Devanagari.
  - Segment times are whole seconds (0.0, 8.0, 21.0), so clip edges are coarse: only 22 of the
    3,136 test segments (and 24 of the 4,034 blind-test segments) have a fractional boundary.
    A clip can therefore hold the start of the next sentence. Example: `656852_dNHXkqqVPqWYhzis_0019`
    (120–124 s) is transcribed `एक नया gedit text editor window खुलेगा`, but with timestamps on, Whisper
    also hears speech at 2–4 s, which is the start of utterance `_0020` (`सभी menus के साथ …`).
    Such leaked words count as insertions for every system alike; they are part of the benchmark.
  - Punctuation inside numbers is dropped: LibreOffice "3.3.4" is written `334`.
  - There is one speaker id per recording (30 of each in the test set).
  - 4 of the 3,136 test utterances are longer than 30 s and are dropped (Whisper hears at most 30 s),
    so our MUCS test results are on **3,132** utterances.

## Second in-domain test: MUCS 2021 blind test (Hindi-English)

- **Source:** `subtask2_blindtest_wReadme.tar.gz` on [OpenSLR 104](https://openslr.org/104/), same licence (CC BY-SA 4.0).
  Only the Hindi-English part is extracted; the Bengali-English part is skipped.
- **Why we use it:** the MUCS paper (arXiv 2104.00235, §2.2) reports that **33.9%** of the official
  Hindi-English test sentences also occur in train, against **2.1%** for the blind test. The blind-test
  transcripts were also hand-corrected: aligned to the speech, English written only in Latin script,
  and punctuation that is not spoken removed. Symbols that *are* spoken stay as tokens, e.g. "contact @ spoken tutorial . org".
- **Prepared:** 4,025 of 4,034 utterances, 6.22 h, 35 recordings. 8 have empty references and 1 is over 30 s.
- **Scoring files** shipped with it, copied to `data/processed/mucs_blind/`:
  `hin2engwords.txt` (official T-WER mapping, 1,315 pairs) and `punct.mapping.txt`
  (spoken punctuation such as "dot" → "."). `evaluate.mucs_official()` re-implements the official
  `compute_wer.py`, and gives the same numbers as the original script (see METRICS.md).

## Train/test overlap removal

Before the training subset is chosen, `data.py` drops every training utterance whose `normalize()`d
transcript equals a sentence in the MUCS test or blind test, and records the counts in
`data/processed/mucs_train/filter_stats.json`. This needs the two test sets to be prepared first.
The counts will be reported once the training data has been prepared on Colab.

## Out-of-domain test: CoSHE-500

- **Source:** [Trelis/CoSHE-500](https://huggingface.co/datasets/Trelis/CoSHE-500), a 500-clip subset of
  `soketlabs/CoSHE-Eval`, pinned to revision `3da116ba`.
- **Licence:** CC-BY-NC-4.0 (attribution, non-commercial). Evaluation only; **never trained on**.
- **Content:** conversational Hinglish, clips of up to 30 s. Transcripts are verbatim, mixed script.
  Some clips are entirely English, and some Hindi words are romanised (`toh`, `maa`).

## Rejected fallback: addyo07/noisy-hinglish-asr

The [dataset card](https://huggingface.co/datasets/addyo07/noisy-hinglish-asr)
lists MUCS training speech in its Hinglish benchmark and labels the repository
Apache-2.0. We use the original MUCS distribution to keep the source, split
and licence clear.

An unofficial pre-segmented mirror, `dianavdavidson/MUCS-Hinglish`, also exists. We use the official
OpenSLR archives instead, because the mirror's processing is undocumented and it states the wrong licence (CC-BY-4.0).
