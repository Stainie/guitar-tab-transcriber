#!/usr/bin/env bash
# The repository is public: no media, datasets, weights or private notes in git. Also runs locally, from the root.
set -uo pipefail
max_kb=1024
bad=0
fail() { echo "::error file=$1::$1: $2"; bad=1; }

while IFS= read -r -d '' f; do
  [[ -L $f || ! -f $f ]] && continue
  case ${f,,} in
    data/*/.gitkeep) ;;
    data/*) fail "$f" "data/ holds only .gitkeep files" ;;
    datasets/* | models/* | runs/* | docs/private/*) fail "$f" "this folder never goes into git" ;;
    *.mp4 | *.mov | *.avi | *.mkv | *.webm | *.m4v | *.wav | *.mp3 | *.flac | *.ogg | *.m4a | *.aac)
      fail "$f" "audio or video" ;;
    *.h5 | *.pb | *.pt | *.pth | *.ckpt | *.onnx | *.tflite | *.safetensors | *.pkl | *.npy | *.npz | *.parquet | *.tfrecord)
      fail "$f" "weights or data" ;;
    .env | */.env | .env.* | */.env.*) fail "$f" "environment file: keys are in 1Password only" ;;
  esac
  kb=$(($(stat -c %s -- "$f") / 1024))
  ((kb > max_kb)) && fail "$f" "$kb KB, the limit is $max_kb KB"
done < <(git ls-files -z)

((bad)) || echo "No media, datasets, weights or large files in git."
exit "$bad"
