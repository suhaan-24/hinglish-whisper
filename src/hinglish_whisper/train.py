"""Fine-tune Whisper with Hugging Face's Seq2SeqTrainer.

    python -m hinglish_whisper.train --config configs/default.yaml
    python -m hinglish_whisper.train --config configs/smoke.yaml      # CPU, a few steps

Running the same command again resumes from the newest checkpoint in
paths.output_dir; Colab disconnects, so this matters.
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import jiwer
import numpy as np
import torch
from transformers import (GenerationConfig, Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperConfig,
                          WhisperForConditionalGeneration, WhisperProcessor)
from transformers.trainer_utils import get_last_checkpoint

from .config import config_arg_parser, load_config
from .data import read_manifest
from .features import WhisperCollator, WhisperManifestDataset
from .normalize import basic_clean


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(cfg: dict):
    m = cfg["model"]
    processor = WhisperProcessor.from_pretrained(
        m.get("processor_name", m["name"]), language=m["language"], task=m["task"])
    if m.get("tiny_random"):
        # Only for CI: a randomly initialised, very small Whisper with the real
        # tokenizer, so the whole pipeline runs in seconds without downloading weights.
        config = WhisperConfig(vocab_size=len(processor.tokenizer), d_model=64,
                               encoder_layers=1, decoder_layers=1,
                               encoder_attention_heads=2, decoder_attention_heads=2,
                               encoder_ffn_dim=128, decoder_ffn_dim=128,
                               decoder_start_token_id=processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>"),
                               pad_token_id=processor.tokenizer.pad_token_id,
                               eos_token_id=processor.tokenizer.eos_token_id,
                               bos_token_id=processor.tokenizer.bos_token_id)
        model = WhisperForConditionalGeneration(config)
        # Reuse the real generation config: it holds Whisper's language/task token tables.
        model.generation_config = GenerationConfig.from_pretrained(m.get("processor_name", m["name"]))
    else:
        model = WhisperForConditionalGeneration.from_pretrained(m["name"])
    # Tell generate() which language and task tokens to start every transcript with.
    model.generation_config.language = m["language"]
    model.generation_config.task = m["task"]
    model.generation_config.forced_decoder_ids = None
    return processor, model


def load_splits(cfg: dict) -> tuple[list[dict], list[dict]]:
    d = cfg["data"]
    train_rows = read_manifest(d["train_manifest"])
    val_rows = read_manifest(d["val_manifest"])
    n_train, n_val = d.get("max_train_samples"), d.get("max_eval_samples")
    if d["train_manifest"] == d["val_manifest"]:
        # Smoke test only: both point at one file, so take validation rows from
        # after the training rows and the two never overlap.
        rng = random.Random(cfg["seed"])
        rows = train_rows[:]
        rng.shuffle(rows)
        n_train = n_train or len(rows) // 2
        return rows[:n_train], rows[n_train:n_train + (n_val or len(rows))]
    if n_train:
        random.Random(cfg["seed"]).shuffle(train_rows)
        train_rows = train_rows[:n_train]
    if n_val:
        val_rows = val_rows[:n_val]
    return train_rows, val_rows


def make_compute_metrics(processor):
    tok = processor.tokenizer

    def compute_metrics(pred) -> dict:
        pred_ids = np.where(pred.predictions != -100, pred.predictions, tok.pad_token_id)
        label_ids = np.where(pred.label_ids != -100, pred.label_ids, tok.pad_token_id)
        hyps = [basic_clean(t) for t in tok.batch_decode(pred_ids, skip_special_tokens=True)]
        refs = [basic_clean(t) for t in tok.batch_decode(label_ids, skip_special_tokens=True)]
        pairs = [(r, h) for r, h in zip(refs, hyps) if r]  # WER is undefined for empty references
        refs, hyps = [p[0] for p in pairs], [p[1] for p in pairs]
        return {"wer": 100 * jiwer.wer(refs, hyps), "cer": 100 * jiwer.cer(refs, hyps)}

    return compute_metrics


def main(argv: list[str] | None = None) -> dict:
    args = config_arg_parser("Fine-tune Whisper").parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    set_seed(cfg["seed"])
    t, out_dir = cfg["train"], Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    processor, model = build_model(cfg)
    train_rows, val_rows = load_splits(cfg)
    sr, max_tok = cfg["data"]["sample_rate"], cfg["model"]["max_label_tokens"]
    train_ds = WhisperManifestDataset(train_rows, processor, sr, max_tok)
    val_ds = WhisperManifestDataset(val_rows, processor, sr, max_tok)
    print(f"train: {len(train_ds)} clips (dropped {train_ds.dropped_long_labels} with labels > {max_tok} tokens)")
    print(f"val:   {len(val_ds)} clips (dropped {val_ds.dropped_long_labels})")

    if t["gradient_checkpointing"]:
        model.config.use_cache = False  # the KV cache is useless during training and clashes with checkpointing

    os.environ["TENSORBOARD_LOGGING_DIR"] = str(out_dir / "runs")
    targs = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        seed=cfg["seed"],
        learning_rate=float(t["learning_rate"]),
        warmup_steps=t["warmup_steps"],
        max_steps=t["max_steps"],
        lr_scheduler_type="linear",
        per_device_train_batch_size=t["per_device_train_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        fp16=t["fp16"],
        activation_checkpointing=t["gradient_checkpointing"],  # a.k.a. gradient checkpointing
        eval_strategy="steps",
        eval_steps=t["eval_steps"],
        save_strategy="steps",
        save_steps=t["save_steps"],
        save_total_limit=t["save_total_limit"],
        logging_steps=t["logging_steps"],
        predict_with_generate=True,
        generation_max_length=t["generation_max_length"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        report_to=["tensorboard"],
        remove_unused_columns=False,  # our dataset already returns exactly the model inputs
        label_names=["labels"],
        dataloader_num_workers=t["dataloader_num_workers"],
        use_cpu=t["use_cpu"],
    )
    trainer = Seq2SeqTrainer(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=WhisperCollator(processor, model.config.decoder_start_token_id),
        processing_class=processor, compute_metrics=make_compute_metrics(processor),
    )

    last = get_last_checkpoint(str(out_dir))
    if last:
        print(f"resuming from {last}")
    result = trainer.train(resume_from_checkpoint=last)

    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))
    (out_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    summary = {"global_step": trainer.state.global_step, "train_loss": result.training_loss,
               "best_checkpoint": trainer.state.best_model_checkpoint,
               "best_wer": trainer.state.best_metric, "resumed_from": last}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main(sys.argv[1:])
