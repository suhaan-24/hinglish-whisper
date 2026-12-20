"""Build notebooks/train_colab.ipynb (run on a free Colab T4; not executed here).

    python scripts/build_colab_notebook.py

Keeping the notebook as plain Python here makes it easy to review in git diffs.
"""

from pathlib import Path

import nbformat

REPO_URL = "https://github.com/suhaan-24/hinglish-whisper.git"

CELLS = [
("md", """# hinglish-whisper on Colab

Runs on a free **T4 GPU**: *Runtime → Change runtime type → T4 GPU*.

Everything that should survive a disconnect (prepared data, results, and in phase 4 the
checkpoints) is kept in Google Drive under `MyDrive/hinglish-whisper/`. Re-running the notebook
after a disconnect picks up where it stopped."""),

("code", """import subprocess
import sys

def run(*args):
    # Stream child output through the notebook and stop the cell on failure.
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, args)

import torch

if not torch.cuda.is_available():
    raise RuntimeError(
        "PyTorch cannot access a GPU. In Colab, choose Runtime → Change runtime type "
        "→ T4 GPU → Save, then reconnect and rerun this cell. "
        "If a GPU is unavailable, wait for one before starting the baseline."
    )
print("GPU:", torch.cuda.get_device_name(0))"""),

("md", """## 1. Google Drive and the code"""),

("code", """from google.colab import drive
from pathlib import Path

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/hinglish-whisper")
(DRIVE / "results").mkdir(parents=True, exist_ok=True)
print("Drive folder:", DRIVE)"""),

("code", f"""import os
REPO = Path("/content/hinglish-whisper")
if REPO.exists():
    run("git", "-C", REPO, "pull", "--ff-only")
else:
    run("git", "clone", "{REPO_URL}", REPO)
os.chdir(REPO)
run("git", "log", "--oneline", "-1")"""),

("md", """Install the pinned packages, **except** the ones Colab already ships with a CUDA build or
that other Colab tools depend on (torch, numpy, scipy, matplotlib, pyarrow). Reinstalling those
would be slow and can break the runtime. Their Colab versions are printed below and saved in every
results file."""),

("code", """skip = {"torch", "numpy", "scipy", "matplotlib", "pyarrow", "nbformat", "nbclient", "ipykernel", "pytest"}
packages = [line for line in Path("requirements.txt").read_text().splitlines()
            if "==" in line and line.split("==")[0] not in skip]
run(sys.executable, "-m", "pip", "install", "-q", *packages)
run(sys.executable, "-m", "pip", "install", "-q", "-e", ".")

sys.path.insert(0, str(REPO / "src"))
from hinglish_whisper.evaluate import environment

print(environment())"""),

("md", """## 2. Test data

Three test sets, prepared exactly as on the laptop (16 kHz mono clips plus `manifest.jsonl`):

| set | what | size |
|---|---|---|
| `mucs_test` | MUCS 2021 Hindi-English official test (in-domain) | 3,132 clips, 5.1 h |
| `mucs_blind` | MUCS 2021 blind test, hand-corrected transcripts (in-domain) | 4,025 clips, 6.2 h |
| `coshe` | CoSHE-500, conversational Hinglish (out-of-domain, never trained on) | 500 clips, 3.5 h |

The first run downloads and prepares them (~2 GB download), then saves one tar file to Drive.
Later runs just unpack that file. One tar file is used because Drive is very slow at writing
thousands of small files."""),

("code", """import json

SETS = ["mucs_test", "mucs_blind", "coshe"]
EVAL_CACHE = DRIVE / "processed_eval.tar"
committed = json.loads(Path("results/data_report.json").read_text())["stats"]

def check_data():
    for name in SETS:
        folder = Path("data/processed") / name
        rows = [json.loads(line) for line in (folder / "manifest.jsonl").read_text().splitlines()]
        hours = round(sum(r["duration"] for r in rows) / 3600, 3)
        print(name, len(rows), "clips,", hours, "h")
        if len(rows) != committed[name]["utterances"] or hours != committed[name]["hours"]:
            raise ValueError(f"{name} differs from the laptop data report")
        if any(not Path(r["audio"]).is_file() for r in rows):
            raise FileNotFoundError(f"Missing audio in {folder}")

if EVAL_CACHE.exists():
    run("tar", "-xf", EVAL_CACHE)
    check_data()
    print("Restored test sets from Drive")
else:
    for split in ["test", "blind"]:
        run(sys.executable, "-m", "hinglish_whisper.data", "download-mucs", "--split", split)
        run(sys.executable, "-m", "hinglish_whisper.data", "prepare-mucs", "--split", split)
    run(sys.executable, "-m", "hinglish_whisper.data", "prepare-coshe")
    check_data()
    pending = EVAL_CACHE.with_suffix(".tar.partial")
    run("tar", "-cf", pending, *[f"data/processed/{s}" for s in SETS])
    run("tar", "--compare", "--file", pending)
    pending.replace(EVAL_CACHE)
    print("Verified and saved test sets to Drive")"""),

("md", """## 3. Baseline: pretrained whisper-small, no fine-tuning

Each test set is transcribed twice:

- **`hi`**: the decoder is forced to start with the `<|hi|>` language token, so Whisper transcribes as Hindi.
- **`none`**: Whisper first predicts the language of each clip itself, then transcribes in that language.
  Code-switched speech is neither pure Hindi nor pure English, so this shows what Whisper "thinks"
  Hinglish is. Detected languages are saved per clip.

We use Transformers temperature fallback. If greedy output repeats or has low
confidence, Whisper retries at higher temperatures. See docs/METRICS.md for the
original greedy experiment. The hit cap column counts final outputs at the length limit.

The evaluator uses fp16 and batches of 16. It reports progress after the first batch,
then at the first batch boundary after each minute and at completion. The longest clips
come first. A single batch can take longer than a minute.

After a disconnect, rerun the notebook with the same code, data and settings.
Each completed test set and language pair is saved to Drive. An interrupted pair
starts again. Older reports without the new metadata are kept separately."""),

("code", """import json
BASELINE = DRIVE / "results" / "baseline.json"
if BASELINE.exists():
    previous = json.loads(BASELINE.read_text(encoding="utf-8"))
    if "manifests" not in previous:
        strategy = previous["decoding"]["strategy"]
        backup = BASELINE.with_name(f"baseline_{strategy}.json")
        if backup.exists():
            raise FileExistsError(f"Preserve both reports before continuing. {backup} already exists.")
        BASELINE.rename(backup)
        print("Kept earlier run at", backup)

run(sys.executable, "-u", "-m", "hinglish_whisper.evaluate", "--model", "openai/whisper-small",
    "--sets", *SETS, "--languages", "hi", "none", "--decoding", "fallback",
    "--batch-size", "16", "--out", BASELINE, "--resume")

done = json.loads(BASELINE.read_text(encoding="utf-8"))["results"]
missing = [(s, l) for s in SETS for l in ["hi", "none"] if l not in done.get(s, {})]
if missing:
    raise RuntimeError(f"Evaluation stopped before finishing {missing}. Scroll up for the reason; "
                       "re-running this cell continues where it stopped.")"""),

("md", """Copy the table, detected languages and script mix from the next cell into the chat.
Attach the full JSON so the predictions can be checked and saved with the results.
The full file with every prediction is in Drive at `MyDrive/hinglish-whisper/results/baseline.json`."""),

("code", """import json
from hinglish_whisper.evaluate import summary_table
report = json.loads(BASELINE.read_text(encoding="utf-8"))
print(report["environment"])
print(report["decoding"])
print(summary_table(report["results"]))
for name, modes in report["results"].items():
    print(name, "| detected languages with no forced language:", modes["none"]["detected_languages"])
    for mode, metrics in modes.items():
        print(name, mode, "| output scripts", metrics["hyp_script_mix"])"""),
]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src)
                for kind, src in CELLS]
    nb.metadata.update({
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    })
    out = root / "notebooks" / "train_colab.ipynb"
    nbformat.write(nb, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
