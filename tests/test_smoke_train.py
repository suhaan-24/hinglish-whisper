"""CPU smoke test of the full training loop, including resuming from a checkpoint.

Uses a tiny randomly initialised Whisper (only the tokenizer is downloaded), so it
checks the plumbing, not the learning.
"""

from pathlib import Path

from hinglish_whisper import train


def run(tiny_manifest, out_dir, max_steps):
    return train.main([
        "--config", "configs/smoke.yaml",
        "--set", f"data.train_manifest={tiny_manifest}",
        "--set", f"data.val_manifest={tiny_manifest}",
        "--set", "data.max_train_samples=8",
        "--set", "data.max_eval_samples=4",
        "--set", "model.tiny_random=true",
        "--set", f"paths.output_dir={out_dir}",
        "--set", f"train.max_steps={max_steps}",
        "--set", "train.generation_max_length=16",
    ])


def test_train_then_resume(tiny_manifest, tmp_path):
    out = tmp_path / "run"
    first = run(tiny_manifest, out, max_steps=2)
    assert first["global_step"] == 2 and first["resumed_from"] is None
    assert (out / "checkpoint-2").is_dir()
    assert first["best_wer"] is not None  # validation ran and produced a WER

    second = run(tiny_manifest, out, max_steps=4)
    assert Path(second["resumed_from"]).name == "checkpoint-2"
    assert second["global_step"] == 4
    assert (out / "final" / "config.json").exists()
    assert list((out / "runs").iterdir())  # TensorBoard event files were written
