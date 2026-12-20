import pytest
import torch
from transformers import WhisperProcessor

from hinglish_whisper.data import read_manifest
from hinglish_whisper.features import WhisperCollator, WhisperManifestDataset


@pytest.fixture(scope="module")
def processor():
    return WhisperProcessor.from_pretrained("openai/whisper-tiny", language="hindi", task="transcribe")


def test_dataset_item_shapes(processor, tiny_manifest):
    ds = WhisperManifestDataset(read_manifest(tiny_manifest), processor)
    item = ds[0]
    assert item["input_features"].shape == (80, 3000)  # 80 Mel channels x 30 s / 10 ms hop
    toks = processor.tokenizer.convert_ids_to_tokens(item["labels"])
    assert toks[:4] == ["<|startoftranscript|>", "<|hi|>", "<|transcribe|>", "<|notimestamps|>"]
    assert toks[-1] == "<|endoftext|>"


def test_long_labels_are_dropped(processor, tiny_manifest):
    rows = read_manifest(tiny_manifest)
    ds = WhisperManifestDataset(rows, processor, max_label_tokens=12)
    assert ds.dropped_long_labels > 0
    assert all(len(r["label_ids"]) <= 12 for r in ds.rows)


def test_collator_pads_with_minus_100_and_strips_start(processor, tiny_manifest):
    ds = WhisperManifestDataset(read_manifest(tiny_manifest), processor)
    sot = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    batch = WhisperCollator(processor, sot)([ds[0], ds[1]])  # texts of different lengths
    assert batch["input_features"].shape == (2, 80, 3000)
    labels = batch["labels"]
    assert (labels[:, 0] != sot).all()
    lens = [len(ds.rows[i]["label_ids"]) - 1 for i in (0, 1)]
    short = lens.index(min(lens))
    assert (labels[short, min(lens):] == -100).all()
    assert (labels[short, :min(lens)] != -100).all()
    assert labels.dtype == torch.long
