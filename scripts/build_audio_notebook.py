"""Build notebooks/01_audio_basics.ipynb from the cells below, then execute it.

    python scripts/build_audio_notebook.py

Keeping the notebook as plain Python here makes it easy to review in git diffs.
The executed notebook (with real outputs) is what gets committed.
"""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

CELLS = [
("md", """# Audio fundamentals for speech recognition

One real code-switched clip from the MUCS 2021 test set, followed from raw samples to the exact
80 x 3000 log-Mel matrix Whisper reads. Run from the repo root or from `notebooks/` after
`python -m hinglish_whisper.data prepare-mucs --split test`.

The notes behind each step are in [docs/AUDIO_BASICS.md](../docs/AUDIO_BASICS.md)."""),

("code", """from pathlib import Path
import json
import numpy as np
import soundfile as sf
import soxr
import matplotlib.pyplot as plt
from transformers import WhisperFeatureExtractor

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PLOTS = ROOT / "results" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

CLIP_ID = "388577_LPGZ2Jo8uBX4sx76_0007"
rows = [json.loads(l) for l in open(ROOT / "data/processed/mucs_test/manifest.jsonl", encoding="utf-8")]
row = next(r for r in rows if r["id"] == CLIP_ID)
audio, sr = sf.read(ROOT / row["audio"], dtype="float32")

print("transcript :", row["text"])
print("sample rate:", sr, "samples per second")
print("samples    :", len(audio), "->", len(audio) / sr, "seconds")
print("dtype      :", audio.dtype, " range:", audio.min().round(3), "to", audio.max().round(3))"""),

("md", """## 1. The waveform

A waveform is a list of numbers: the air-pressure reading at each sampling instant, scaled to
[-1, 1]. At 16 kHz there are 16,000 numbers per second. Zooming into 40 ms shows the repeating
pattern of a voiced sound: the vocal folds open and close about 100-250 times per second, and
that period is the pitch."""),

("code", """t = np.arange(len(audio)) / sr
fig, axes = plt.subplots(2, 1, figsize=(11, 5))
axes[0].plot(t, audio, lw=0.4)
axes[0].set(title=f"Waveform of clip {CLIP_ID}", xlabel="time (s)", ylabel="amplitude")
start = int(np.argmax(np.abs(audio)))  # zoom in around the loudest sample
seg = slice(start - int(0.02 * sr), start + int(0.02 * sr))
axes[1].plot(t[seg] * 1000, audio[seg], marker=".", ms=3, lw=0.8)
axes[1].set(title="Zoom: 40 ms around the loudest point (each dot is one sample)", xlabel="time (ms)", ylabel="amplitude")
fig.tight_layout(); fig.savefig(PLOTS / "audio_waveform.png", dpi=110); plt.show()"""),

("code", """# Estimate pitch from the strongest autocorrelation peak between 80 and 400 Hz.
voiced = audio[seg].astype(np.float64)
ac = np.correlate(voiced, voiced, mode="full")[len(voiced) - 1:]
lo, hi = sr // 400, sr // 80
lag = lo + np.argmax(ac[lo:hi + 1])
print(f"period {1000 * lag / sr:.2f} ms, pitch {sr / lag:.0f} Hz")

def peak_counts(path):
    x, _ = sf.read(path, dtype="int16")
    exact = np.count_nonzero((x == -32768) | (x == 32767))
    near = np.count_nonzero(np.abs(x.astype(np.float64)) / 32768 >= 0.999)
    return exact, near

print("Example clip, exact and near full scale", peak_counts(ROOT / row["audio"]))
print("Example absolute peak", np.max(np.abs(audio)))
counts = np.array([peak_counts(ROOT / r["audio"]) for r in rows])
print("MUCS test clips", len(rows))
print("Clips with at least three such samples, exact and near", (counts >= 3).sum(axis=0))"""),

("md", """## 2. Sample rate and the Nyquist limit

A sampled signal can only represent frequencies below **half** the sample rate (the Nyquist
frequency). At 16 kHz that is 8 kHz, which covers the important speech information
(telephone audio keeps only up to ~3.4 kHz and is still understandable).

A frequency above Nyquist does not disappear; it **aliases**, folding back and showing up as a
false lower frequency. Below, a 5 kHz tone is taken down to 8 kHz (Nyquist = 4 kHz) two ways:
naively keeping every second sample, and with soxr, which low-pass filters first. This is why
`data.py` resamples with soxr and not by slicing."""),

("code", """def peak_hz(x, rate):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / rate)[np.argmax(spec)]

tone = np.sin(2 * np.pi * 5000 * np.arange(sr) / sr).astype(np.float32)  # 1 s of 5 kHz at 16 kHz
naive = tone[::2]                          # 8 kHz, no filter
proper = soxr.resample(tone, sr, 8000)     # 8 kHz, low-pass filtered first
print(f"original at 16 kHz : peak at {peak_hz(tone, sr):.0f} Hz")
print(f"naive to 8 kHz     : peak at {peak_hz(naive, 8000):.0f} Hz   <- alias: 8000 - 5000 = 3000")
mid = proper[400:-400]  # skip the first/last 50 ms: the abrupt start of the tone causes a short edge transient
print(f"soxr to 8 kHz      : RMS {np.sqrt((mid ** 2).mean()):.1e} vs original RMS {np.sqrt((tone ** 2).mean()):.2f}"
      "  <- the tone was filtered out, not folded")"""),

("md", """## 3. The STFT: from samples to a spectrogram

Speech changes every few milliseconds, so we analyse it in short overlapping **frames**:

1. Cut a window of `n_fft = 400` samples (25 ms), the frame length Whisper uses.
2. Multiply it by a Hann window, which fades the edges to zero so the cut does not create fake frequencies.
3. Take the FFT. A real signal of 400 samples gives 400/2 + 1 = **201 frequency bins**, spaced 16000/400 = **40 Hz** apart.
4. Move forward by `hop_length = 160` samples (10 ms) and repeat. That gives **100 frames per second**.

The squared magnitude of each FFT is the power spectrum; stacking them over time gives the spectrogram.
Below this is done by hand with numpy, so nothing is hidden."""),

("code", """N_FFT, HOP = 400, 160
window = np.hanning(N_FFT + 1)[:-1]  # 'periodic' Hann window, the version used for STFTs

def stft_power(x):
    x = np.pad(x, N_FFT // 2, mode="reflect")  # centre frames on their timestamps
    n_frames = 1 + (len(x) - N_FFT) // HOP
    frames = np.stack([x[i * HOP : i * HOP + N_FFT] * window for i in range(n_frames)])
    return (np.abs(np.fft.rfft(frames, axis=1)) ** 2).T  # (freq bins, frames)

power = stft_power(audio)
print("spectrogram shape:", power.shape, "= (frequency bins, frames)")
print("frequency resolution:", sr / N_FFT, "Hz per bin;  time resolution:", 1000 * HOP / sr, "ms per frame")

fig, ax = plt.subplots(figsize=(11, 4))
im = ax.imshow(10 * np.log10(power + 1e-10), origin="lower", aspect="auto",
               extent=[0, len(audio) / sr, 0, sr / 2], cmap="magma", vmin=-60)
ax.set(title="Linear-frequency spectrogram (power in dB)", xlabel="time (s)", ylabel="frequency (Hz)")
fig.colorbar(im, ax=ax, label="dB"); fig.tight_layout(); fig.savefig(PLOTS / "audio_spectrogram.png", dpi=110); plt.show()"""),

("md", """## 4. The Mel scale

Hearing is roughly linear in pitch below ~1 kHz and logarithmic above it: 100 -> 200 Hz sounds like
a big step, 7100 -> 7200 Hz is barely noticeable. The Mel scale models this
(Slaney version, used by Whisper: linear up to 1 kHz, logarithmic above).

A **Mel filterbank** is a set of triangular filters, narrow at low frequencies and wide at high ones.
Each filter adds up the power in its band, turning 201 linear bins into 80 perceptually spaced
channels. Below are Whisper's own 80 filters, taken from the feature extractor."""),

("code", """fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
mel_filters = fe.mel_filters  # (201 frequency bins, 80 Mel channels)
print("Whisper Mel filterbank:", mel_filters.shape)

freqs = np.fft.rfftfreq(N_FFT, 1 / sr)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
hz = np.linspace(1, 8000, 400)  # start at 1 Hz to avoid log(0)
slaney = np.where(hz < 1000, 3 * hz / 200, 15 + 27 * np.log(hz / 1000) / np.log(6.4))
axes[0].plot(hz, slaney)
axes[0].set(title="Slaney Mel scale", xlabel="frequency (Hz)", ylabel="Mel")
for k in range(0, 80, 3):
    axes[1].plot(freqs, mel_filters[:, k], lw=0.8)
axes[1].set(title="Every 3rd of Whisper's 80 Mel filters", xlabel="frequency (Hz)", ylabel="weight")
fig.tight_layout(); fig.savefig(PLOTS / "audio_mel_filters.png", dpi=110); plt.show()"""),

("md", """## 5. Whisper's log-Mel spectrogram, rebuilt by hand

Whisper's input is computed as:

1. Pad or trim the audio to exactly **30 s** (480,000 samples). Shorter clips are padded with zeros (silence).
2. STFT power with n_fft = 400 and hop = 160 -> 3001 frames; the last frame is dropped -> **3000 frames**.
3. Apply the 80 Mel filters -> 80 x 3000.
4. **log10**, because loudness perception is roughly logarithmic and it compresses a huge dynamic range.
5. Clamp everything to at most 8 below the maximum (an 80 dB range), so near-silence cannot produce huge negative values.
6. Rescale with (x + 4) / 4 so values sit roughly in [-1, 1], which suits the network.

The cell below does this by hand and compares it with Hugging Face's `WhisperFeatureExtractor`."""),

("code", """def whisper_log_mel(x):
    x = np.pad(x, (0, 30 * sr - len(x)))[: 30 * sr]          # 1. pad / trim to 30 s
    p = stft_power(x)[:, :-1]                               # 2. 201 x 3000
    mel = mel_filters.T @ p                                 # 3. 80 x 3000
    log_mel = np.log10(np.maximum(mel, 1e-10))              # 4. log compression
    log_mel = np.maximum(log_mel, log_mel.max() - 8.0)      # 5. clamp to an 80 dB range
    return (log_mel + 4.0) / 4.0                            # 6. rescale

mine = whisper_log_mel(audio)
theirs = fe(audio, sampling_rate=sr, return_tensors="np").input_features[0]
print("shapes:", mine.shape, theirs.shape)
print("max absolute difference:", float(np.abs(mine - theirs).max()))
assert np.allclose(mine, theirs, atol=1e-4), "hand-built log-Mel does not match Whisper's"

fig, ax = plt.subplots(figsize=(11, 3.8))
im = ax.imshow(theirs, origin="lower", aspect="auto", extent=[0, 30, 0, 80], cmap="magma")
ax.axvline(len(audio) / sr, color="cyan", ls="--", lw=1)
ax.text(len(audio) / sr + 0.3, 70, "end of speech: the rest is zero padding", color="cyan")
ax.set(title="Whisper input: 80-channel log-Mel, always 30 s (3000 frames)", xlabel="time (s)", ylabel="Mel channel")
fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(PLOTS / "audio_whisper_logmel.png", dpi=110); plt.show()
print(f"speech fills {len(audio) / sr:.1f} s of the 30 s window ({100 * len(audio) / (30 * sr):.0f}%)")"""),

("md", """## 6. MFCCs vs log-Mel

MFCCs take the log-Mel spectrum one step further: a **discrete cosine transform (DCT)** over the
Mel channels of each frame, keeping the first ~13 coefficients. The DCT decorrelates the
channels and keeps the smooth spectral envelope (the vocal tract shape) while discarding fine
detail such as pitch harmonics.

That compression mattered for older models (GMM-HMMs needed decorrelated, low-dimensional
features). Neural networks like Whisper learn their own transforms, so they use the richer
log-Mel directly; throwing information away up front only hurts them."""),

("code", """import scipy.fft
natural_log_mel = np.log(np.maximum(mel_filters.T @ power, 1e-10))
mfcc = scipy.fft.dct(natural_log_mel, type=2, axis=0, norm="ortho")[:13]
print("log-Mel per frame:", natural_log_mel.shape[0], "numbers;  MFCC per frame:", mfcc.shape[0])

fig, axes = plt.subplots(2, 1, figsize=(11, 5.5))
axes[0].imshow(natural_log_mel, origin="lower", aspect="auto", cmap="magma", extent=[0, len(audio) / sr, 0, 80])
axes[0].set(title="log-Mel (80 channels)", ylabel="Mel channel")
axes[1].imshow(mfcc, origin="lower", aspect="auto", cmap="coolwarm", extent=[0, len(audio) / sr, 0, 13])
axes[1].set(title="MFCC (first 13 DCT coefficients of the same frames)", xlabel="time (s)", ylabel="coefficient")
fig.tight_layout(); fig.savefig(PLOTS / "audio_mfcc_vs_logmel.png", dpi=110); plt.show()"""),
]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src)
                for kind, src in CELLS]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(root / "notebooks")}}).execute()
    out = root / "notebooks" / "01_audio_basics.ipynb"
    nbformat.write(nb, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
