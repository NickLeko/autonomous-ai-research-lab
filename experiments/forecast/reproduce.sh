#!/bin/bash
# Run from an unpacked archive, with the pinned checkpoint or download a local copy.
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
scratch="${1:-../forecast-rerun}"
mkdir -p "$scratch"
scratch="$(cd "$scratch" && pwd)"
if [[ -n "$(ls -A "$scratch")" ]]; then echo 'Choose an empty directory'; exit 1; fi
export VECLIB_MAXIMUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 UV_CACHE_DIR="$scratch/cache"
shasum -a 256 -c lock.sha256
shasum -a 256 -c second-lock.sha256
if [[ -n "${PYTHON_EXE:-}" ]]; then py="$PYTHON_EXE"; else
  uv venv --python 3.12 "$scratch/venv"
  py="$scratch/venv/bin/python"
  uv pip install --python "$py" -r requirements.txt
fi
if [[ -n "${MODEL_DIR:-}" ]]; then model="$MODEL_DIR"; else
  model="$scratch/model"
  mkdir -p "$model"
  while read -r sha f; do
    curl -fsSL --max-time 240 --retry 2 "https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/resolve/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3/$f" -o "$model/$f"
  done < model.sha256
fi
(cd "$model" && shasum -a 256 -c "$root/model.sha256")
a="$scratch/results"
b="$scratch/exchange"
"$py" design.py "$a/data"
"$py" exchange.py prepare "$b"
for f in cal short long; do
  cmp "results/data/$f.jsonl" "$a/data/$f.jsonl"
  cmp "exchange/$f.jsonl" "$b/$f.jsonl"
done
"$py" measure.py forecast "$model" "$a"
"$py" score.py freeze "$a"
"$py" measure.py test "$model" "$a"
"$py" score.py analyze "$a"
"$py" precision.py "$model" "$a"
"$py" verify.py "$a"
"$py" exchange.py cal "$model" "$b"
"$py" exchange.py test "$model" "$b"
"$py" factorial.py "$b"
"$py" audit.py "$b"
for f in results/forecast.csv results/statistics.csv results/metrics.csv exchange/metrics.csv exchange/contrasts.csv; do
  if cmp "$f" "$scratch/$f"; then echo "$f identical"; else echo "Compare $f for numerical drift"; fi
done
