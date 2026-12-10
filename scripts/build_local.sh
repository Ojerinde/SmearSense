#!/usr/bin/env bash
# Build every source locally into data/built with hard links (same disk as data/unpacked).
cd "$(dirname "$0")/.."
for k in "$@"; do
  .venv/Scripts/python -m smearsense.build "$k" --work data --mode link || echo "BUILD FAILED $k"
done
