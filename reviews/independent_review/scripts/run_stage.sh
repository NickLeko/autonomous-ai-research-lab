#!/bin/bash
# usage: run_stage.sh <data:rep|new> <splits> <suffix>
set -euo pipefail
cd "$(dirname "$0")/.."
P=pos,neg,neg2,neg3,irr1,irr2,label
for spec in "smol6 ../../work/native/smol 0" "smol32 external/smol_bf16 1" "qwen4 ../../work/model 0" "qwen32 external/qwen_bf16 1"; do
  read -r c d f <<< "$spec"
  .venv/bin/python -I scripts/infer_indep.py "$d" "$f" data/$1_items.jsonl scores/${c}_$1$3.jsonl "$2" $P
done
