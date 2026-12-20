# Audio basics for speech recognition

These notes follow one real clip from the MUCS 2021 test set (`388577_LPGZ2Jo8uBX4sx76_0007`, 7.0 s):

> default रूप से gedit text editor में untitled document 1 named टैब होता है

The [executed notebook](../notebooks/01_audio_basics.ipynb) records the measurements
on a local Mac (arm64 CPU). The example uses the fixed clip above and the peak scan
uses the entire prepared MUCS test set. Neither calculation uses random sampling.
You can re-run it with `python scripts/build_audio_notebook.py`.

---

## 1. What a digital audio file is

A microphone turns air-pressure changes into a voltage. An analogue-to-digital converter measures
that voltage at regular intervals. Each measurement is one **sample**. Our clip is a list of
112,000 numbers between -1 and 1.

- **Sample rate**: how many samples are taken per second. Whisper and MUCS use **16,000 Hz**, so 7 s = 112,000 samples.
- **Bit depth**: how precisely each sample is stored. MUCS uses 16-bit integers, which allow 65,536 levels.
  We convert them to float32 in [-1, 1].
- **Channels**: mono has one stream, stereo has two. Speech models use mono, so `data.py` averages the channels.

![waveform](../results/plots/audio_waveform.png)

The strongest autocorrelation peak in the notebook's pitch search corresponds to
**4.44 ms** per cycle, or about **225 Hz**. One sample reaches the positive PCM16
limit, 32,767. Dividing by 32,768 gives an amplitude just below 1.0.

Of 3,132 test clips, **341** have at least three samples at either PCM16 limit
(−32,768 or 32,767). **391** meet the looser threshold of three samples with
absolute amplitude at least 0.999. These peaks suggest possible clipping.
Confirming it would require examining the waveform around the peaks.

## 2. Nyquist: why 16 kHz is enough, and why resampling needs care

A sampled signal can only represent frequencies up to **half its sample rate**. This is the
**Nyquist frequency**: 8 kHz for 16 kHz audio. Most of what makes speech intelligible lies
below 8 kHz. Telephone audio stops near 3.4 kHz and is still understandable.

A frequency above Nyquist does not vanish. It **aliases**: it folds back and appears as a false
lower frequency. The notebook shows this with a 5 kHz tone:

| Method of converting 16 kHz to 8 kHz | Result |
|---|---|
| Keep every second sample (no filter) | a peak at **3000 Hz**, a sound that was never there (8000 - 5000) |
| soxr (low-pass filter, then resample) | RMS 3.4e-08 vs 0.71: the tone is removed, not folded |

That is why `data.py` resamples with soxr and never by slicing arrays.

## 3. The STFT: what frequencies are present, and when

The **Fourier transform** expresses a signal as a sum of sine waves and tells you how much of each
frequency it contains. Speech changes every few milliseconds, so one transform of the whole clip would
blur everything together. The **short-time Fourier transform (STFT)** works on short pieces instead:

1. Take a **window** of `n_fft = 400` samples (25 ms). A 25 ms window is short enough that speech
   is roughly stable inside it, and long enough to resolve pitch harmonics.
2. Multiply it by a **Hann window**, a bell curve that fades the edges to zero. Cutting the
   signal abruptly would add fake high frequencies.
3. Take the FFT. 400 real samples give 400/2 + 1 = **201 frequency bins**, spaced 16000/400 = **40 Hz** apart.
4. Slide forward by the **hop** of 160 samples (10 ms), so windows overlap by 15 ms, and repeat.
   That gives **100 frames per second**: the 7 s clip becomes 701 frames.

The squared magnitude of each FFT is the **power spectrum**. Stacking them gives the **spectrogram**:

![spectrogram](../results/plots/audio_spectrogram.png)

Time runs left to right and frequency runs bottom to top; brightness shows power in dB. The
horizontal stripes in voiced sounds are **harmonics**, multiples of the ~225 Hz pitch. The broad
bright bands are **formants**, vocal-tract resonances that distinguish vowels. The noisy
high-frequency bursts are fricatives such as "s". The dark gap at 5.3-6.3 s is a pause.

**The window/hop trade-off.** A longer window gives finer frequency resolution (more bins, closer
together) but blurs fast changes in time. A shorter window gives the opposite. 25 ms / 10 ms is
the long-standing standard for speech.

## 4. The Mel scale: frequencies as we hear them

Hearing is roughly linear below ~1 kHz and logarithmic above it. A step from 100 to 200 Hz is
obvious; a step from 7,100 to 7,200 Hz is barely noticeable. The **Mel scale** models this. Whisper
uses the Slaney version: linear up to 1 kHz, logarithmic above.

A **Mel filterbank** is a set of overlapping triangular filters, narrow at low frequencies and wide
at high frequencies. Each filter adds up the power in its band. Whisper uses **80 filters**
between 0 and 8 kHz, turning 201 linear bins into 80 channels that spend more resolution where hearing
(and speech information) is densest.

![mel filters](../results/plots/audio_mel_filters.png)

## 5. Log compression

Speech power spans a huge range: a whisper and a shout differ by a factor of millions in power.
Taking the **logarithm**:

- matches perception, because loudness is heard roughly logarithmically (decibels are a log scale),
- turns that range into numbers of similar size, which neural networks handle much better,
- turns a constant volume change (multiplying by a gain) into a constant offset (adding a number).

Whisper takes log10 of the Mel power. It then clamps every value to at most 8 below the maximum
(an 80 dB range), so that silence cannot produce huge negative numbers. Finally it rescales with
`(x + 4) / 4` so the values sit roughly in [-1, 1].

## 6. Whisper's input, and why it is always 30 seconds

Putting it all together, Whisper's front end:

1. pads with zeros (silence) or trims the audio to exactly **30 s** = 480,000 samples,
2. computes STFT power (n_fft 400, hop 160), giving 3001 frames, and drops the last one to get **3000**,
3. applies the 80 Mel filters to get **80 x 3000**,
4. applies log10, clamps to an 80 dB range, and rescales.

The notebook rebuilds these steps by hand in numpy and matches Hugging Face's
`WhisperFeatureExtractor` to within **8.7e-06**.

![whisper log-mel](../results/plots/audio_whisper_logmel.png)

**Why a fixed 30 s?**

- Whisper was trained on 30 s chunks of audio and transcript.
- The encoder starts with two 1-D convolutions; the second has stride 2, so the 3000 frames become
  **1500 positions**. The encoder's position embeddings have exactly 1500 entries
  (`max_source_positions = 1500`). A fixed length means every input fits.
- Every example in a batch has the same shape, so no attention masks are needed in the encoder.

**What that costs us:**

- Short clips waste compute. Our 7 s clip fills only 23% of the window; the rest is padding the
  encoder still processes. The median MUCS clip is 5 s.
- Audio longer than 30 s must be split up. This is why `data.py` drops training clips over 30 s, and
  why 4 MUCS test clips are excluded.
- The decoder has only 448 token positions, so very long transcripts are dropped as well (`features.py`).

## 7. MFCCs vs log-Mel

**MFCCs** (Mel-frequency cepstral coefficients) go one step further. They apply a **discrete cosine
transform (DCT)** across the Mel channels of each frame and keep the first ~13 coefficients.

- The DCT **decorrelates** neighbouring Mel channels, which overlap and so move together.
- Keeping only the low coefficients keeps the smooth **spectral envelope** (the vocal-tract shape,
  i.e. which sound is being made) and drops fine detail such as pitch harmonics.

![mfcc vs log-mel](../results/plots/audio_mfcc_vs_logmel.png)

This compression suited older systems. GMM-HMM recognisers modelled features with diagonal-covariance
Gaussians, which assume uncorrelated dimensions, and were cheaper with 13 numbers than with 80.
**Neural networks learn their own transforms**, so throwing information away up front only limits
them. That is why Whisper and most modern ASR systems use log-Mel features directly. Some, like
wav2vec 2.0, go further still and learn their features from the raw waveform with a CNN.

## Summary of Whisper's front-end numbers

| Quantity | Value | Why |
|---|---|---|
| sample rate | 16 kHz | Nyquist 8 kHz covers speech |
| window (n_fft) | 400 samples = 25 ms | speech is roughly stable over 25 ms |
| hop | 160 samples = 10 ms | 100 frames per second |
| frequency bins | 201, 40 Hz apart | n_fft / 2 + 1 |
| Mel channels | 80, 0-8 kHz | perceptual spacing, compact |
| log | log10, 80 dB range, (x + 4) / 4 | dynamic range and perception |
| input length | 30 s = 3000 frames | fixed training chunk; 1500 encoder positions after stride 2 |
