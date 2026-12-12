#!/bin/bash
# From an unpacked study, place all new files in an empty scratch directory.
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
workdir="${1:-$root/../rerun}"
mkdir -p "$workdir"
workdir="$(cd "$workdir" && pwd)"
if [[ -n "$(ls -A "$workdir")" ]]; then echo "Choose an empty rerun directory"; exit 1; fi
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=2 HF_HUB_OFFLINE=1 UV_CACHE_DIR="$workdir/cache"
python3 verify.py
uv venv --python 3.12 "$workdir/venv"
py="$workdir/venv/bin/python"
uv pip install --python "$py" -r requirements.txt
mkdir -p "$workdir"/{model,features,results,replication,generated}
cp data.py confirm_data.py "$workdir/generated/"
"$py" "$workdir/generated/data.py"
"$py" "$workdir/generated/confirm_data.py"
for part in dev rep test stress fresh confirm challenge; do cmp "$part.jsonl" "$workdir/generated/$part.jsonl"; done
(
cd "$workdir/model"
while read -r hash file; do
  curl -fsSL --retry 2 --max-time 240 "https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/resolve/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3/$file" -o "$file"
done < "$root/model.sha256"
shasum -a 256 -c "$root/model.sha256"
)
for part in dev rep test stress fresh confirm challenge; do
  "$py" extract.py "$workdir/model" "$part.jsonl" "$workdir/features/$part.npz"
done
"$py" experiment.py "$workdir/features" "$workdir/results"
"$py" experiment.py "$workdir/features" "$workdir/replication" --confirm
for phase in results replication; do
  "$py" analyze.py "$workdir/$phase"
  if cmp "$phase/predictions.csv" "$workdir/$phase/predictions.csv"; then
    echo "$phase predictions identical"
  else echo "Numerical differences detected. Inspect metrics.csv and individual streams."; fi
done
"$py" diagnose.py "$workdir/features" "$workdir/replication"
"$py" development.py "$workdir/features" "$workdir/results/development.csv"
"$py" local.py "$workdir/model" "$workdir/replication" --benchmark
