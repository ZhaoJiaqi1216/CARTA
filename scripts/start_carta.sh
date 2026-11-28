#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p carta/logs
ensure_session() {
    if ! tmux has-session -t "=$1" 2>/dev/null; then
        tmux new-session -d -s "$1" -c "$PWD" "$2"
    fi
}
ensure_session carta-method-queue 'env OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=3 flock -n carta/method_queue.lock envs/bench/bin/python -u scripts/run_carta_queue.py >>carta/logs/queue.log 2>&1'
ensure_session carta-method-report 'envs/bench/bin/python -u scripts/report_carta.py --watch >>carta/logs/report.log 2>&1'
ensure_session carta-method-tb 'envs/bench/bin/python -m tensorboard.main --logdir=carta/runs --host=127.0.0.1 --port=16061 >>carta/logs/tensorboard.log 2>&1'
