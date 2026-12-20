"""Turn manifest rows into what Whisper eats: log-Mel features in, token ids out.

Features are computed on the fly, not stored: one 30 s log-Mel input is
80 x 3000 float32 = ~0.9 MB, so 15,000 clips would need ~14 GB of disk.
Computing them in the data loader costs a little CPU instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from .data import load_audio


class WhisperManifestDataset(Dataset):
    """A torch Dataset over manifest rows.

    Each item is {"input_features": (80, 3000) tensor, "labels": list of token ids}.
    Rows whose tokenised transcript is longer than `max_label_tokens` are dropped
    at construction, because Whisper's decoder only has 448 positions.
    """

    def __init__(self, rows: list[dict], processor, sample_rate: int = 16000,
                 max_label_tokens: int = 448):
        self.processor = processor
        self.sample_rate = sample_rate
        tok = processor.tokenizer
        kept, self.dropped_long_labels = [], 0
        for r in rows:
            ids = tok(r["text"]).input_ids
            if len(ids) > max_label_tokens:
                self.dropped_long_labels += 1
                continue
            kept.append({**r, "label_ids": ids})
        self.rows = kept

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        audio = load_audio(row["audio"], self.sample_rate)
        # The feature extractor pads or trims to 30 s and returns an 80-channel log-Mel spectrogram.
        feats = self.processor.feature_extractor(
            audio, sampling_rate=self.sample_rate, return_tensors="pt").input_features[0]
        return {"input_features": feats, "labels": row["label_ids"]}


@dataclass
class WhisperCollator:
    """Batch items together.

    - input_features are already all 80 x 3000, so they just stack.
    - labels have different lengths: pad them, then replace padding with -100,
      the value PyTorch's cross-entropy loss ignores.
    - The tokenizer puts <|startoftranscript|> at the front of every label. The
      model adds that token itself when it builds the decoder input (it shifts
      labels one step right), so we remove it here to avoid predicting it twice.
    """

    processor: object
    decoder_start_token_id: int

    def __call__(self, items: list[dict]) -> dict:
        feats = torch.stack([it["input_features"] for it in items])
        padded = self.processor.tokenizer.pad(
            {"input_ids": [it["labels"] for it in items]}, return_tensors="pt")
        labels = padded["input_ids"].masked_fill(padded["attention_mask"].ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]
        return {"input_features": feats, "labels": labels}
