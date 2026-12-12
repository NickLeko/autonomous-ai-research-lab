#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../external"
f(){ curl --proto '=https' --proto-redir '=https' -fsSL --retry 2 --max-time 900 "$1" -o "$2"; }
H=https://huggingface.co
for x in config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json generation_config.json; do
  f "$H/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/$x" smol_bf16/$x; done
for x in config.json model.safetensors tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json; do
  f "$H/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/$x" qwen_bf16/$x; done
f "$H/datasets/stanfordnlp/imdb/resolve/main/plain_text/test-00000-of-00001.parquet" imdb/test.parquet
shasum -a 256 smol_bf16/* qwen_bf16/* imdb/* > checksums.sha256
echo done
