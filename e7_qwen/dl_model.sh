#!/bin/zsh
# Downloads mlx-community/Qwen3-8B-4bit at the pinned revision into ./model (about 4.6 GB, resumable).
# The weights are NOT part of this repository.
REV=545dc4251c05440727734bcd94334791f6ab0192
BASE=https://huggingface.co/mlx-community/Qwen3-8B-4bit/resolve/$REV
mkdir -p "$(dirname "$0")/model" "$(dirname "$0")/logs"; cd "$(dirname "$0")/model"
for f in README.md added_tokens.json config.json merges.txt model.safetensors.index.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
  [ -s "$f" ] || curl -sL --retry 3 -o "$f" "$BASE/$f"
done
for i in $(seq 1 200); do
  curl -sL -C - --retry 3 --connect-timeout 30 --speed-limit 20000 --speed-time 60 -o model.safetensors "$BASE/model.safetensors" && break
  sleep 5
done
ls -la model.safetensors
echo "expected SHA-256: f2d29621aab300336ad645567ff38c42aac755513006ef4e8a579cf7ef5256d8 ; check with: shasum -a 256 model.safetensors"
