# Text normalisation and metrics

Code: [normalize.py](../src/hinglish_whisper/normalize.py), [evaluate.py](../src/hinglish_whisper/evaluate.py).
Tests: [test_normalize.py](../tests/test_normalize.py), [test_evaluate.py](../tests/test_evaluate.py).

## Why normalisation matters

WER compares words as exact strings. "Jacket," and "jacket" are different strings, so without
normalisation a model is punished for punctuation and capitals that nobody can hear. The same function
must be applied to **every** system and to the references; otherwise the comparison is unfair.
`evaluate.score()` therefore applies `normalize()` itself, and training uses `score()` for validation too.

## What the transcripts look like (inspected before choosing the rules)

| Issue | Examples |
|---|---|
| Same sentence, two scripts (MUCS) | "ऑपरेटिंग सिस्टम … लिबरऑफिस वर्जन 334" vs "operating system … libreoffice suite version 334" |
| Nukta used inconsistently (both datasets) | सिर्फ़ / सिर्फ, नज़र / नजर |
| Chandrabindu vs anusvara (both) | जहाँ / जहां, हाँ / हां |
| Code symbols (MUCS) | "ctrl + alt + t", "contact @spokentutorial org" |
| Numbers | "334" for version 3.3.4 (MUCS); CoSHE mixes "दस साल" with "2014" |
| Apostrophes deleted (CoSHE) | "youre", "hes", "dont" |

## `normalize()`: the five rules

1. Unicode **NFC**, and **lowercase** (only Latin has case).
2. **Devanagari digits** ०-९ become 0-9. Numbers stay as digits; digits are never turned into words or words into digits.
3. Punctuation **between two digits** is deleted: 3.3.4 → 334, 2,000 → 2000.
4. **Apostrophes** are deleted: you're → youre.
5. Every other **punctuation mark or symbol** (Unicode categories P and S, including the danda ।) becomes a space; spaces are collapsed.

Matras, nukta and chandrabindu are parts of letters, not punctuation, so `normalize()` keeps them.
This follows the CoSHE card's recommendation. Whisper's own English text normaliser strips Devanagari
matras, which inflates Hindi WER, so we do not use it.

A note on NFC: `क़` (U+0958) is a Unicode *composition exclusion*, so NFC turns it **into** क + nukta
(two code points). Both spellings end up identical, which is what we want.

## The metrics

| Metric | What it measures |
|---|---|
| **WER** | (substitutions + deletions + insertions) / reference words, summed over the whole test set (corpus WER). |
| **CER** | The same on characters. Less sensitive to word-boundary and spelling differences. |
| **Script-aware WER** | WER that does not punish writing a correctly heard word in the "other" script. |
| **Official MUCS WER / T-WER** | The challenge's own scorer, blind test only, for comparison with the MUCS 2021 leaderboard. |

We skip and count empty references after normalisation. The official scorer
checks only for empty raw references. For example,
one prepared blind reference is just `@`. That leaves 4,024 clips for our
metrics and 4,025 for official scoring in the local CPU check below.
Missing predictions raise an error. A model that emits no text for a clip
must supply an empty string, which counts as deletions.

## Why plain WER is unfair to code-switched speech

Suppose the reference says `फॉन्ट को bold करें` and the model writes `font को बोल्ड करें`. The model heard
every word correctly, yet plain WER gives **50%**, because two words are in the other script. This is
not a model error: MUCS writes the same English words both ways (`फॉन्ट` and `font` both occur in its
transcripts), so no system can know which script the annotator happened to use. The MUCS 2021 paper
(arXiv 2104.00235, section 2.2) raises exactly this problem and introduces a transliterated WER (T-WER).

## Script-aware WER: how it works

1. **Fold spelling variants** in both texts: drop the nukta (नज़र → नजर), and write chandrabindu as anusvara (जहाँ → जहां).
2. **Align** the words as for normal WER.
3. For each **substituted pair** in *different scripts*, check whether the two words **sound alike**. If so, count it as correct.
   Only this last step requires different scripts. Step 1 can already make two
   spellings in the same script identical.

**Sound key.** Each word gets a rough pronunciation key:

- **Devanagari** is romanised with Hindi's inherent vowel. The final 'a' is dropped (बटन → batan),
  and so is a medial 'a' in a vowel-consonant-_-consonant-vowel context (इनफार्मेशन → inpharmeshan).
  An anusvara before p/b/m becomes 'm'.
- **English** spellings are rewritten towards sound: -tion → shan, -ture → chur, soft c/g,
  silent final e, silent gh/wr/kn, qu → kw. Words with no vowels are acronyms and are spelled out (dvd → di vi di).
- **Then, for both:** ph → f, c → k, z → j, w → v, 'h' is dropped, every run of vowels becomes `V`,
  and doubled letters merge. So `button` and `बटन` both become `bVtVn`.

Vowels are kept as **positions** (`V`), so short words like `in` (`Vn`) do not match `आने` (`VnV`).
Keys must match exactly, or (for words with at least 3 consonants) be one edit apart.
Every forgiven pair is returned by `score()`, so the metric can be audited.

We chose this rule-based key over a transliteration model because it is deterministic, has no extra
dependencies, and every rule can be explained. The official AI4Bharat transliterator needs `fairseq`,
which does not install on our stack.

### How well the sound key works (measured, not assumed)

Ground truth comes from `hin2engwords.txt` in the MUCS blind-test package: 1,315 English ↔ Devanagari
pairs made with Google transliteration plus manual correction. After normalisation all of them are
one-word pairs. The CPU evaluation uses seed 0 to split the pairs and sample negatives.
**The rules were tuned only on the dev half**, then frozen, and
run once on the test half (`python scripts/eval_sound_key.py --split test`, saved in
`results/sound_key_eval.json`):

| | dev (tuning) | **test (held out)** |
|---|---|---|
| pairs | 657 | 658 |
| recall, exact key only | 77.5% | 73.6% |
| recall, `sounds_alike` (exact or 1 edit) | 93.8% | **92.6%** |
| false matches against random English words | 0.18% of 13,140 | **0.10% of 13,160** |

Some of the "false" matches are really singular/plural pairs (`attachment` / `अटैचमेंट्स`, `functions` / `फंक्शन`).
These scores measure the standalone matching rule before spelling folding.
Random word pairs can be much easier to distinguish than actual ASR confusions.

### Checking against the official scorer

`python scripts/check_metrics_on_blind.py` builds synthetic hypotheses from all
4,025 prepared blind references. This deterministic check ran on the local Mac
(arm64 CPU) without random sampling.
Every English word in the official mapping is rewritten in Devanagari, '.' is spoken as 'dot', and
every 7th word is deleted. So the only real errors are the deletions (`results/metric_check_blind.json`):

| Metric | Value |
|---|---|
| plain WER | 34.99 |
| official MUCS WER | 34.38 |
| official MUCS T-WER (uses the exact mapping, so it forgives every rewritten word) | 10.60 |
| **our script-aware WER** (sound key only, no mapping) | **15.44** |

Our key forgave 86% of the cross-script substitutions, closing most of the gap between plain WER and
the official T-WER without using the mapping file.

On the 4,034 raw references (including eight empty ones), our `mucs_official()` and the challenge's own `compute_wer.py` both give
**34.39 / 10.60**. The prepared manifest gives 34.38 because it drops one utterance longer than 30 s.

### Known limitations of the sound key

- **English 's' pronounced as z** is missed: `user` / `यूजर`, `shoes` / `शूज़`. This is kept as a
  strict `xfail` test. It was not fixed, because the key had already been frozen for the held-out evaluation.
- **Acronyms that contain vowels**: `dna` / `डीएनए`, `id` / `आईडी`, `url` / `यूआरएल`, `ok` / `ओके`.
- **English spelling exceptions**: `get` (hard g), `sign` (silent g).
- Short words that sound the same are **forgiven** when they are aligned against each other
  (`to` / `तो`, `key` / `के`). These are real homophones, so this is arguably correct.
- It works only on **one-to-one** substitutions. If one script splits a word that the other writes as
  one (`libreoffice` vs `लिबर ऑफिस`), it is not forgiven.
- The initial alignment minimises ordinary word edits after folding. A different
  alignment might expose more matching cross-script pairs.

**Plain WER stays the headline metric.** Script-aware WER estimates how spelling
and script choices affect the score. A forgiven substitution can still be a recognition error.

## Decoding: why the baseline uses temperature fallback

The first Colab run used whisper-small on a T4, fp16, **plain greedy
decoding**, batch 16. It covered the [prepared splits](../results/data_report.md)
(3,132 MUCS test, 4,025 blind and 500 CoSHE clips). Greedy decoding used no
sampling. The original report is stored on Google Drive as `baseline_greedy.json`.

| test set | language | WER | CER | script-aware WER | official WER / T-WER |
|---|---|---|---|---|---|
| mucs_test | hi | 363.49 | 287.23 | 356.67 | - |
| mucs_test | none | 335.48 | 264.29 | 329.11 | - |
| mucs_blind | hi | 290.79 | 234.41 | 279.56 | 289.68 / 287.07 |
| mucs_blind | none | 266.37 | 212.65 | 255.46 | 265.79 / 263.25 |
| coshe | hi | 124.03 | 83.61 | 120.98 | - |
| coshe | none | 66.60 | 44.65 | 65.04 | - |

A WER above 100% means the number of edits exceeds the number of reference words.
The predictions show why: on many clips greedy decoding falls into a loop and repeats one word
until the 448-token limit (`अगर आप आप आप आप …` for the 2-second clip `snippets डिलीट करना`).
The extra repetitions add insertions.

The earlier laptop diagnostic used whisper-small (CPU, fp32) on 48 MUCS test
clips shuffled with seed 0 and `language="hi"`. The decoding seed and batch size
were not recorded in the repository.

| decoding | WER | CER | insertions (488 reference words) | outputs that ran to the 448-token limit |
|---|---|---|---|---|
| greedy | 507.79 | 369.39 | 2,094 | 23 of 48 |
| greedy + temperature fallback | 105.33 | 80.19 | 157 | 0 |

The same loops happen one clip at a time, so batching is not the cause.

We use Transformers **temperature fallback**, adapted from
[OpenAI's transcription code](https://github.com/openai/whisper/blob/main/whisper/transcribe.py).
Whisper decodes greedily first. A token-byte compression ratio above 1.35
or a mean log probability below −1 triggers a retry at temperatures 0.2,
0.4, 0.6, 0.8 and 1.0 in turn. OpenAI's implementation measures compression
on decoded text. Our evaluator uses top-k sampling with k = 50, top-p = 1
and no separate silence threshold. The seed comes from the config.

We will compare Whisper checkpoints with the same decoding settings.
`--decoding greedy` selects the earlier strategy. The `hit cap` column counts
final outputs with 444 generated tokens after excluding the four prefix tokens
and ignoring EOS padding. RTF divides elapsed wall time by audio duration.
Timing includes loading clips, feature extraction, optional language detection,
generation and text decoding. It excludes model loading and scoring.

Fallback is not a cure. On the clip above, it replaced the loop with a short wrong output
(`• HIGHLITE MAYORCE • SAUIT …`). That costs fewer errors than a loop, but the model still did not
understand the audio. Fine-tuning is meant to fix that part.
