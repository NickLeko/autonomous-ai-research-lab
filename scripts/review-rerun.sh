#!/bin/bash
# Optional, private rerun of challenge inference after the original pipelines.
set -euo pipefail
: "${1:?new directory}" "${2:?native run}" "${3:?valence run}" "${4:?python venv}"
root=$(cd "$(dirname "$0")/.." && pwd)
native=$(cd "$2" && pwd)
valence=$(cd "$3/private" && pwd)
envdir=$(cd "$4" && pwd)
py="$envdir/bin/python"
mkdir "$1"
run=$(cd "$1" && pwd)
export HF_HOME="$run/hf" HF_HUB_OFFLINE=1 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$run/work/native"
mkdir "$run/outputs"
for reviewer in independent_review final_independent_review; do
  dest="$run/outputs/$reviewer"
  mkdir -p "$dest/results"
  cp -R "$root/reviews/$reviewer/scripts" "$root/reviews/$reviewer/logs" "$dest/"
  cp "$root/reviews/$reviewer"/PROTOCOL*.md "$dest/"
done
cp "$root/reviews/independent_review/sources.sha256" "$run/outputs/independent_review/"
cd "$run/outputs"
ln -s "$native" native
ln -s "$valence" ../work/valence
ln -s "$native/raw/sst2.parquet" ../work/native/sst2.parquet
ln -s "${SMOL_DIR:-$native/smol}" ../work/native/smol
ln -s "${QWEN_DIR:-$native/qwen}" ../work/model
cd independent_review
ln -s "$envdir" .venv
mkdir scores
if [[ -n ${REVIEW_CACHE:-} ]]; then
  ln -s "$REVIEW_CACHE" external
else
  mkdir -p external/{smol_bf16,qwen_bf16,imdb}
  bash scripts/fetch.sh
fi
(cd external && shasum -a 256 -c "$run/outputs/independent_review/sources.sha256")
"$py" -I scripts/prep.py
head -8 logs/protocol.sha256 | shasum -a 256 -c -
cd ../final_independent_review
"$py" -I scripts/prep_v3.py
head -8 logs/protocol.sha256 | sed 's/recompute_valence.py/recompute_valence_locked.py/' | shasum -a 256 -c -
[[ ${PREP_ONLY:-0} != 1 ]] || exit 0
cd ../independent_review
bash scripts/run_stage.sh rep cal,test ""
bash scripts/run_stage.sh new cal,dev _caldev
for model in smol6 smol32 qwen4 qwen32; do
  cp "scores/${model}_new_caldev.jsonl" "scores/${model}_new.jsonl"
done
"$py" -I scripts/c1_equivalence.py
"$py" -I scripts/challenge_analyze.py rep
"$py" -I scripts/challenge_analyze.py new-dev
bash scripts/run_stage.sh new final _final
for model in smol6 smol32 qwen4 qwen32; do
  cat "scores/${model}_new_caldev.jsonl" "scores/${model}_new_final.jsonl" > "scores/${model}_new.jsonl"
done
"$py" -I scripts/challenge_analyze.py new-final
"$py" -I scripts/verdicts.py
cd ../final_independent_review
"$py" -I scripts/forecast_check.py "$valence"
"$py" -I scripts/recompute_valence.py "$valence"
mv results/recompute_valence.json results/original.json
for version in v1 v2 v3; do
  d=private_$version
  layout=after
  if [[ $version == v2 ]]; then layout=before; fi
  if [[ $version == v3 ]]; then inputs=$d; else
    mkdir "$d"
    inputs=$valence
    cp "$valence/labels.json" "$d/"
  fi
  for m in smol q15; do
    model=$("$py" -I -c 'import json,sys,pathlib; w=pathlib.Path(sys.argv[1]); print((w/json.load(open(w/"paths.json"))[sys.argv[2]]).resolve())' "$valence" "$m")
    for stage in cal test; do
      "$py" -I scripts/score_folder.py "$model" "$inputs/$stage.json" "$d/${m}_$stage.jsonl" "$layout"
    done
  done
  "$py" -I scripts/recompute_valence.py "$d" "" smol,q15
  mv results/recompute_valence.json results/recompute_$version.json
done
"$py" -I "$root/scripts/check_reviews.py" private_v{1,2,3}
(cd "$run/outputs" && shasum -a 256 -c "$root/reviews/comparison.sha256")
