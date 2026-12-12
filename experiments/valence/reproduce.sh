#!/bin/bash
# Direct all writes to a fresh scratch directory.
set -euo pipefail
: "${1:?supply a new directory for temporary research inputs and output}"
mkdir "$1"
run=$(cd "$1" && pwd)
cd "$(dirname "$0")"
export UV_CACHE_DIR="$run/uv" HF_HOME="$run/hf" HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
unset PYTHONOPTIMIZE
shasum -a 256 -c lock.sha256
grep '  review_check.py$' phase1.sha256 | shasum -a 256 -c -
if [[ -z ${PYTHON_EXE:-} ]]; then
  uv venv --python 3.12 "$run/venv"
  PYTHON_EXE="$run/venv/bin/python"
  uv pip install --python "$PYTHON_EXE" -r requirements.txt
fi
py=$PYTHON_EXE
w="$run/private"
if [[ -n ${SOURCES_DIR:-} ]]; then
 mkdir "$w"
 "$py" -c 'import sys,json,pathlib; from design import files; (pathlib.Path(sys.argv[2])/"paths.json").write_text(json.dumps({k:str(v) for k,v in files(pathlib.Path(sys.argv[1])).items()}))' "$SOURCES_DIR" "$w"
else
 "$py" fetch.py "$w"
fi
"${DATA_PYTHON:-$py}" design.py "$w"
(cd "$w" && shasum -a 256 -c "$OLDPWD/inputs.sha256")
if [[ ${PREP_ONLY:-0} == 1 ]]; then exit 0; fi
"$py" score.py "$w"
"$py" analyze.py "$w" "$run/tables"
"$py" contrasts.py "$w" "$run/tables"
"$py" audit_extra.py "$w" "$run/tables"
"$py" verify.py "$w" "$run/tables"
here=$PWD
(cd "$run" && shasum -a 256 -c "$here/comparison.sha256")
