#!/bin/sh
# Run from the repository root. Accepts a local UTF-8 text corpus, no network.
set -eu
corpus=${1:-/usr/share/common-licenses/GPL-3}
root=$(mktemp -d)
trap 'rm -f "$root/checkpoint.bin"; rmdir "$root"' EXIT
out=build/tiny-lm
mkdir -p "$out"
run() { python3 -m EXPERIMENTS.prototypes.tiny_lm_smoke "$@"; }

run train "$corpus" "$out/dense.bin" > "$out/train.json"
run pack "$out/dense.bin" "$out/packed.bin" > "$out/pack.json"
run pack "$out/dense.bin" "$out/no-anchor.bin" --rank 0 > "$out/no-anchor.json"
run pack "$out/dense.bin" "$out/no-fwht.bin" --no-rotation > "$out/no-fwht.json"
run pack "$out/dense.bin" "$out/planes-only.bin" --rank 0 --no-rotation > "$out/planes-only.json"
run pack-int4 "$out/dense.bin" "$out/int4.bin" > "$out/int4.json"
run compare "$corpus" "$out/dense.bin" "$out/packed.bin" "$out/no-anchor.bin" \
    "$out/no-fwht.bin" "$out/planes-only.bin" "$out/int4.bin" > "$out/compare.json"
run generate "$out/dense.bin" 'the license ' > "$out/dense-generation.json"
# Exercise a fresh process given just the packed file, with no corpus, model
# conversion, or dense checkpoint filename passed to it.
cp "$out/packed.bin" "$root/checkpoint.bin"
repo=$PWD
(cd "$root" && PYTHONPATH="$repo" run generate checkpoint.bin 'the license ') > "$out/packed-generation.json"
printf 'Results and checkpoints: %s\n' "$out"
