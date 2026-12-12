#!/bin/bash
# New scratch directory only. Set DATA_DIR, QWEN_DIR, SMOL_DIR and PYTHON_EXE for offline use.
set -euo pipefail
: "${1:?supply a new scratch directory}"
[[ ${AUTHORIZED_DATA:-0} == 1 ]] || { echo "Review docs/rights.md before enabling restricted sources"; exit 2; }
if [[ -z ${DATA_DIR:-} && ( ${YELP_PARQUET:-} != /* || ! -f ${YELP_PARQUET:-} ) ]]; then
  echo "Supply DATA_DIR or an absolute YELP_PARQUET path to an authorized local copy" >&2
  exit 2
fi
mkdir "$1"
run=$(cd "$1" && pwd)
cd "$(dirname "$0")"
here=$PWD
for file in lock.txt lock2.txt; do grep -vE '/manifest.json$|^.*  results/forecast.csv$' "$file" | shasum -a 256 -c -; done
export HF_HUB_OFFLINE=1 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 UV_CACHE_DIR="$run/uv" HF_HOME="$run/hf"
unset PYTHONOPTIMIZE
if [[ -z ${PYTHON_EXE:-} ]]; then
  uv venv --python 3.12 "$run/venv"
  PYTHON_EXE="$run/venv/bin/python"
  uv pip install --python "$PYTHON_EXE" -r requirements.txt
fi
py=$PYTHON_EXE
prep=${DATA_PYTHON:-$py}
raw="$run/raw"
one="$run/results"
two="$run/replication"
mkdir "$raw" "$one" "$two"
fetch() { curl --proto '=https' --proto-redir '=https' --retry 2 -fsSL --max-time 300 "$1" -o "$2"; }
if [[ -n ${DATA_DIR:-} ]]; then
  for t in sst2 rte news yelp; do cp "$DATA_DIR/$t.parquet" "$raw/"; done
else
  hub=https://huggingface.co/datasets
  for t in sst2 rte; do
    fetch "$hub/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/$t/validation-00000-of-00001.parquet" "$raw/$t.parquet"
  done
  fetch "$hub/fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/test-00000-of-00001.parquet" "$raw/news.parquet"
  cp "$YELP_PARQUET" "$raw/yelp.parquet"
fi
model_files() {
  mkdir "$run/$1"
  while read -r digest file; do
    fetch "https://huggingface.co/mlx-community/$2/resolve/$3/$file" "$run/$1/$file"
  done < "$1.sha256"
}
if [[ -z ${QWEN_DIR:-} ]]; then
  model_files qwen Qwen2.5-0.5B-Instruct-4bit a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3
fi
if [[ -z ${SMOL_DIR:-} ]]; then
  model_files smol SmolLM2-360M-Instruct-6bit 642affd1f9e387d1b56c745894afc83795aebe1d
fi
q=${QWEN_DIR:-$run/qwen}
s=${SMOL_DIR:-$run/smol}
"$prep" design.py "$raw" "$raw/data"
cp "$raw/data/manifest.json" "$one/"
"$prep" followup.py prepare "$raw" "$raw/second" "$two"
for lock in lock.txt lock2.txt; do grep '/manifest.json$' "$lock" | (cd "$run" && shasum -a 256 -c -); done
(cd "$raw/data" && shasum -a 256 -c "$here/inputs.sha256")
(cd "$raw/second" && shasum -a 256 -c "$here/second-inputs.sha256")
if [[ ${PREP_ONLY:-0} == 1 ]]; then exit 0; fi
"$py" infer.py cal "$raw/data" "$one" "$q" "$s"
"$py" forecast.py "$one"
grep '  results/forecast.csv$' lock2.txt | (cd "$run" && shasum -a 256 -c -)
"$py" infer.py test "$raw/data" "$one" "$q" "$s"
"$py" analyze.py "$one"
"$py" followup.py cal "$raw/second" "$two" "$q" "$s"
"$py" followup.py test "$raw/second" "$two" "$q" "$s"
"$py" compare.py "$one" "$two"
"$py" -c 'import json,sys,hashlib,pathlib
base=pathlib.Path(sys.argv[1])
for name,h in json.load(open("rerun.json"))["exact_matches"].items():
    if hashlib.sha256((base/name).read_bytes()).hexdigest()!=h: print("Drift:",name)
print("Inspect any drift before interpreting results.")' "$run"
echo "Finished in $run"
