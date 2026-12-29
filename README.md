# pic-triage

Two-pass local image triage and vision-model benchmarking scripts powered by [Ollama](https://ollama.com/). Scans image folders read-only, classifies photos into review buckets, and writes resumable JSONL logs and Markdown reports.

## Scripts

- **`pic-triage.py`** — Runs a two-pass triage over an image directory using local Ollama vision models (fast Pass 1 pre-filter, detailed Pass 2 scoring and bucketing). Resumable via `pass1.jsonl` and `pass2.jsonl`, and writes categorized Markdown reports to `--out`.
- **`pic-bench.py`** — Samples images across subfolders and benchmarks all installed Ollama vision models (or an explicit `--models` list) on speed and output quality.

## Requirements

- Python 3.10+
- [Pillow](https://python-pillow.org/) (`pip install pillow`)
- A running local Ollama server (`http://127.0.0.1:11434`) with at least one vision model pulled

## Usage

Triage an image folder (read-only on the source folder):

```bash
python3 pic-triage.py /path/to/photos --out ./triage-out --batch 100
```

Run a small test pass:

```bash
python3 pic-triage.py /path/to/photos --out ./triage-out --limit 10
```

Benchmark installed Ollama vision models on a random sample of 5 images:

```bash
python3 pic-bench.py /path/to/photos --limit 5 --seed 42
```

Model names (`PASS1_MODEL`, `PASS2_MODEL`) and `OLLAMA_URL` can be adjusted at the top of `pic-triage.py` to match the models installed on your machine.

## Status

Working CLI utilities for local photo sorting and vision model comparison.
