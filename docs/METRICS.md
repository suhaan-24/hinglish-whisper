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

Utterances whose reference is empty after normalisation are skipped and counted, as the official
MUCS scorer does.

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
   Same-script pairs are never forgiven.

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
one-word pairs; we split them 50/50 with a fixed seed. **The rules were tuned only on the dev half**, then frozen, and
run once on the test half (`python scripts/eval_sound_key.py --split test`, saved in
`results/sound_key_eval.json`):

| | dev (tuning) | **test (held out)** |
|---|---|---|
| pairs | 657 | 658 |
| recall, exact key only | 77.5% | 73.6% |
| recall, `sounds_alike` (exact or 1 edit) | 93.8% | **92.6%** |
| false matches against random English words | 0.18% of 13,140 | **0.10% of 13,160** |

Some of the "false" matches are really singular/plural pairs (`attachment` / `अटैचमेंट्स`, `functions` / `फंक्शन`).

### Checking against the official scorer

`python scripts/check_metrics_on_blind.py` builds synthetic hypotheses from the blind-test references.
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

On the raw reference file, our `mucs_official()` and the challenge's own `compute_wer.py` both give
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

For these reasons, **plain WER stays the headline metric**. Script-aware WER is reported next to it to
show how much of the error is only a choice of script.

## Decoding: why the baseline uses temperature fallback

The first baseline run on the Colab T4 (whisper-small, fp16, **plain greedy decoding**, batch 16)
gave WERs that no transcript can earn honestly:

| test set | language | WER | CER | script-aware WER | official WER / T-WER |
|---|---|---|---|---|---|
| mucs_test | hi | 363.49 | 287.23 | 356.67 | - |
| mucs_test | none | 335.48 | 264.29 | 329.11 | - |
| mucs_blind | hi | 290.79 | 234.41 | 279.56 | 289.68 / 287.07 |
| mucs_blind | none | 266.37 | 212.65 | 255.46 | 265.79 / 263.25 |
| coshe | hi | 124.03 | 83.61 | 120.98 | - |
| coshe | none | 66.60 | 44.65 | 65.04 | - |

A WER above 100% means the outputs hold more wrong words than the references hold words.
The predictions show why: on many clips greedy decoding falls into a loop and repeats one word
until the 448-token limit (`अगर आप आप आप आप …` for the 2-second clip `snippets डिलीट करना`).
Every repeated word is an insertion.

Checked on the laptop (CPU, fp32, so not an fp16 problem) on 48 MUCS test clips (shuffled with seed 0), `language="hi"`:

| decoding | WER | CER | insertions (488 reference words) | outputs that ran to the 448-token limit |
|---|---|---|---|---|
| greedy | 507.79 | 369.39 | 2,094 | 23 of 48 |
| greedy + temperature fallback | 105.33 | 80.19 | 157 | 0 |

The same loops happen one clip at a time, so batching is not the cause.

**Temperature fallback** is how OpenAI's own `transcribe()` decodes (Whisper paper, section 4.5):
decode greedily; if the output is too repetitive (compression ratio above 1.35 in transformers'
token units) or too unconfident (mean log-probability below -1), throw it away and decode again
with sampling at temperature 0.2, then 0.4, … up to 1.0. A loop compresses extremely well, so it is
caught and re-decoded. Sampling is seeded (config `seed`), so a run can be repeated.

Every system in this project (baseline, fine-tuned, LoRA) is decoded the same way, so the comparison
stays fair. The `hit cap` column in results counts outputs that still ran to the limit. The greedy
run is kept as `baseline_greedy.json`; `--decoding greedy` reproduces it.

Fallback is not a cure. On the clip above, it replaced the loop with a short wrong output
(`• HIGHLITE MAYORCE • SAUIT …`). That costs fewer errors than a loop, but the model still did not
understand the audio. Fine-tuning is meant to fix that part.
