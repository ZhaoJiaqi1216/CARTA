#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
for ds in hera imagespc 3dita; do
  (while :; do
    if envs/bench/bin/python -u scripts/prepare_points.py "$ds"; then exit 0; else rc=$?; fi
    if [ "$rc" != 75 ]; then exit "$rc"; fi
    sleep 45
  done) >"logs/prepare-$ds.log" 2>&1 &
done
wait
