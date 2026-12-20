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

("code", """!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"""),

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
    !git -C {{REPO}} pull --ff-only
else:
    !git clone {REPO_URL} {{REPO}}
os.chdir(REPO)
!git log --oneline -1"""),

("md", """Install the pinned packages, **except** the ones Colab already ships with a CUDA build or
that other Colab tools depend on (torch, numpy, scipy, matplotlib, pyarrow). Reinstalling those
would be slow and can break the runtime. Their Colab versions are printed below and saved in every
results file."""),

("code", """!grep -vE '^(#|$|torch==|numpy==|scipy==|matplotlib==|pyarrow==|nbformat==|nbclient==|ipykernel==|pytest==)' requirements.txt > /tmp/requirements-colab.txt
!pip install -q -r /tmp/requirements-colab.txt
!pip install -q -e .

import sys
sys.path.insert(0, str(REPO / "src"))  # the editable install is only seen by this kernel after a restart
import numpy, torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__, "| numpy", numpy.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - switch the runtime to T4 GPU")"""),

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

("code", """EVAL_CACHE = DRIVE / "processed_eval.tar"
if EVAL_CACHE.exists():
    !tar -xf {EVAL_CACHE}
    print("restored test sets from Drive")
else:
    !python -m hinglish_whisper.data download-mucs --split test
    !python -m hinglish_whisper.data prepare-mucs --split test
    !python -m hinglish_whisper.data download-mucs --split blind
    !python -m hinglish_whisper.data prepare-mucs --split blind
    !python -m hinglish_whisper.data prepare-coshe
    !tar -cf {EVAL_CACHE} data/processed/mucs_test data/processed/mucs_blind data/processed/coshe
    !rm -rf data/raw   # the archives are no longer needed
    print("prepared test sets and saved them to Drive")"""),

("md", """Check that Colab prepared **exactly** the same data as the laptop: the clip counts and hours
must equal the committed `results/data_report.json`."""),

("code", """import json
committed = json.loads(Path("results/data_report.json").read_text())["stats"]
for name in ["mucs_test", "mucs_blind", "coshe"]:
    rows = [json.loads(l) for l in open(f"data/processed/{name}/manifest.jsonl", encoding="utf-8")]
    hours = round(sum(r["duration"] for r in rows) / 3600, 3)
    ok = len(rows) == committed[name]["utterances"] and hours == committed[name]["hours"]
    print(f"{name:11s} {len(rows):5d} clips {hours:6.3f} h  {'OK' if ok else 'MISMATCH with the laptop data report'}")
    assert ok"""),

("md", """## 3. Baseline: pretrained whisper-small, no fine-tuning

Each test set is transcribed twice:

- **`hi`**: the decoder is forced to start with the `<|hi|>` language token, so Whisper transcribes as Hindi.
- **`none`**: Whisper first predicts the language of each clip itself, then transcribes in that language.
  Code-switched speech is neither pure Hindi nor pure English, so this shows what Whisper "thinks"
  Hinglish is. Detected languages are saved per clip.

Decoding is OpenAI's recipe: greedy first, and any output that is too repetitive or too
unconfident is decoded again at a higher temperature (seeded). Plain greedy decoding made
whisper-small loop on one word until the 448-token limit on about half of the MUCS clips
(WER above 300%); that run is kept as `baseline_greedy.json` and explained in docs/METRICS.md.
The `hit cap` column counts outputs that still ran to the limit.

fp16, batch 16. Results are written to Drive after every (test set, language) run,
so after a disconnect just re-run this cell: `--resume` skips the finished runs.
It prints a progress line after the first batch (about a minute) and then every minute.
**Do not press Stop while progress lines keep appearing**; the whole cell takes one to two hours.
Expect one to two hours in total: re-decoding the looping clips takes time."""),

("code", """import json
BASELINE = DRIVE / "results" / "baseline.json"
# The first baseline run used plain greedy decoding; keep it under its own name.
if BASELINE.exists() and json.loads(BASELINE.read_text(encoding="utf-8"))["decoding"]["strategy"] == "greedy":
    BASELINE.rename(BASELINE.with_name("baseline_greedy.json"))
    print("moved the greedy run to baseline_greedy.json")
!python -m hinglish_whisper.evaluate --model openai/whisper-small \\
    --sets mucs_test mucs_blind coshe --languages hi none \\
    --batch-size 16 --out {BASELINE} --resume

# A failed or interrupted command above does not stop "Run all", so check here.
done = json.loads(BASELINE.read_text(encoding="utf-8"))["results"] if BASELINE.exists() else {}
missing = [(s, l) for s in ["mucs_test", "mucs_blind", "coshe"] for l in ["hi", "none"] if l not in done.get(s, {})]
if missing:
    raise RuntimeError(f"Evaluation stopped before finishing {missing}. Scroll up for the reason; "
                       "re-running this cell continues where it stopped.")"""),

("md", """When it finishes, copy the **summary table** printed above back into the chat.
The full file with every prediction is in Drive at `MyDrive/hinglish-whisper/results/baseline.json`."""),

("code", """import json
from hinglish_whisper.evaluate import summary_table
report = json.loads(BASELINE.read_text(encoding="utf-8"))
print(report["environment"])
print(summary_table(report["results"]))
for name, modes in report["results"].items():
    print(name, "| detected languages with no forced language:", modes.get("none", {}).get("detected_languages"))"""),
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
