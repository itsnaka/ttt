#!/usr/bin/env bash
# Run training on the DGX Spark over Tailscale.
#
#   scripts/spark.sh setup              # copy code, create venv with CUDA torch
#   scripts/spark.sh train first --iters 300
#   scripts/spark.sh status             # last lines of every run's output
#   scripts/spark.sh pull               # copy runs/ back here (checkpoints, logs, metrics)
#   scripts/spark.sh stop first
#   scripts/spark.sh gallery first      # play sample games with each saved checkpoint (for the game catalog)
#   scripts/spark.sh progress first     # gallery + pull, build runs/first/progress.html and games.html, open it
#   scripts/spark.sh watch first [min]  # pull and rebuild every [min] minutes (default 5); the page reloads itself
#
# Uses the spark SSH alias. SPARK_HOST and SPARK_USER can override the target.
# Training keeps running on the Spark after you disconnect.
set -euo pipefail

HOST="${SPARK_HOST:-spark}"
TARGET="${SPARK_USER:+$SPARK_USER@}$HOST"
REMOTE_DIR="ttt"
HERE="$(cd "$(dirname "$0")/.." && pwd)"

sync_code() {
  rsync -az --delete \
    --exclude '.venv' --exclude 'logs/' --exclude 'runs/' --exclude '__pycache__' --exclude '*.pyc' \
    "$HERE/" "$TARGET:$REMOTE_DIR/"
}

gallery() {  # quietly play any missing catalog games for run $1 on the Spark (3 workers, leaves room for training)
  sync_code
  ssh "$TARGET" "cd ~/$REMOTE_DIR && .venv/bin/python -m ttt.rl.gallery runs/$1 --workers 3" | tail -n 1
}

cmd="${1:-}"; shift || true
case "$cmd" in
  setup)
    sync_code
    ssh "$TARGET" bash -s <<'EOF'
set -e
cd ~/ttt
if [ ! -d .venv ]; then python3 -m venv .venv; fi
.venv/bin/pip install -q --upgrade pip numpy
if ! .venv/bin/python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  # DGX Spark: aarch64 + CUDA 13 wheels
  .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cu130
fi
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
.venv/bin/python -m unittest -q 2>&1 | tail -2
nproc
EOF
    ;;
  train)
    run="${1:?usage: train <run-name> [train args]}"; shift
    sync_code
    printf -v train_args ' %q' "$run" "$@"
    ssh "$TARGET" "bash -s --$train_args" <<'EOF'
set -e
cd ~/ttt
run="$1"; shift
if [ ! -x .venv/bin/python ]; then
  echo 'Run scripts/spark.sh setup first.' >&2
  exit 1
fi
mkdir -p runs
nohup .venv/bin/python -u -m ttt.rl.train --run "$run" "$@" > "runs/$run.out" 2>&1 < /dev/null &
echo "started $run, pid $!"
EOF
    ;;
  status)
    ssh "$TARGET" "cd ~/$REMOTE_DIR && for f in runs/*.out; do echo \"== \$f\"; tail -n 4 \"\$f\"; done; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader"
    ;;
  gallery)
    gallery "${1:?usage: gallery <run-name>}"
    ;;
  progress)
    run="${1:?usage: progress <run-name>}"
    gallery "$run"
    mkdir -p "$HERE/runs"
    rsync -az "$TARGET:$REMOTE_DIR/runs/" "$HERE/runs/"
    (cd "$HERE" && python3 -m ttt.progress "runs/$run" --open)
    ;;
  watch)
    run="${1:?usage: watch <run-name> [minutes]}"; mins="${2:-5}"
    mkdir -p "$HERE/runs"
    open_flag="--open"
    while :; do
      gallery "$run" || echo "gallery failed"
      rsync -az "$TARGET:$REMOTE_DIR/runs/" "$HERE/runs/" || echo "pull failed; trying again in $mins min"
      (cd "$HERE" && python3 -m ttt.progress "runs/$run" --refresh $((mins * 60)) $open_flag)
      open_flag=""
      sleep $((mins * 60))
    done
    ;;
  pull)
    mkdir -p "$HERE/runs"
    rsync -az "$TARGET:$REMOTE_DIR/runs/" "$HERE/runs/"
    echo "pulled into $HERE/runs"
    ;;
  stop)
    run="${1:?usage: stop <run-name>}"
    ssh "$TARGET" "pkill -f -- 'ttt.rl.train --run $run' && echo stopped $run || echo 'not running'"
    ;;
  *)
    sed -n '2,12p' "$0"; exit 1 ;;
esac
