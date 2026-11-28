#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
while :; do
 envs/bench/bin/python scripts/report.py
 if ! tmux has-session -t =carta-benchmarks 2>/dev/null; then break; fi
 sleep 45
done
