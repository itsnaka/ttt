#!/bin/bash
# Train on this Mac without running it out of memory.
#
#   scripts/mac_train.sh <run> [iters] [games-per-iter] [workers]
#
# Runs ttt.rl.train (resuming from runs/<run>/latest.pt if it exists) and checks
# memory every 10 s. If free memory drops below MIN_FREE % or macOS reports
# critical memory pressure, it stops training, waits for memory to recover, and
# resumes from the last finished iteration with half as many games per iteration
# (never below 8). Each iteration is saved, so a stop loses at most one.
# Log: runs/<run>.out    Guard log: runs/<run>.guard.log
set -u
cd "$(dirname "$0")/.."
RUN="${1:?usage: scripts/mac_train.sh <run> [iters] [games-per-iter] [workers]}"
ITERS="${2:-400}"
GAMES="${3:-28}"
WORKERS="${4:-4}"
MIN_FREE="${MIN_FREE:-12}"      # % of memory free, as memory_pressure reports it
RESUME_FREE="${RESUME_FREE:-30}"
mkdir -p runs
LOG="runs/$RUN.guard.log"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

free_pct() { memory_pressure 2>/dev/null | awk -F': ' '/free percentage/ {gsub("%","",$2); print $2+0}'; }
critical() { [ "$(sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null || echo 1)" -ge 4 ]; }
last_iter() { tail -n 1 "runs/$RUN/metrics.csv" 2>/dev/null | cut -d, -f1; }

stop_tree() {  # freeze the parent first so its worker pool can't respawn workers
    local pid=$1
    kill -STOP "$pid" 2>/dev/null
    for c in $(pgrep -P "$pid"); do stop_tree "$c"; done
    kill -KILL "$pid" 2>/dev/null
}

trap 'say "guard stopped by user"; [ -n "${TRAIN:-}" ] && stop_tree "$TRAIN"; exit 0' INT TERM

while :; do
    done_iters=$(last_iter)
    if [[ "$done_iters" =~ ^[0-9]+$ ]] && [ "$done_iters" -ge "$ITERS" ]; then
        say "finished: $done_iters iterations"; exit 0
    fi
    say "starting: games/iter=$GAMES workers=$WORKERS (last finished iter: ${done_iters:-none})"
    caffeinate -i python3 -u -m ttt.rl.train --run "$RUN" --iters "$ITERS" --games-per-iter "$GAMES" \
        --workers "$WORKERS" --resume >> "runs/$RUN.out" 2>&1 < /dev/null &
    TRAIN=$!
    tripped=0
    while kill -0 "$TRAIN" 2>/dev/null; do
        sleep 10
        f=$(free_pct)
        if critical || { [ -n "$f" ] && [ "$f" -lt "$MIN_FREE" ]; }; then
            say "LOW MEMORY (free ${f:-?}%): stopping training"
            stop_tree "$TRAIN"; wait "$TRAIN" 2>/dev/null
            tripped=1; break
        fi
    done
    if [ "$tripped" = 0 ]; then
        wait "$TRAIN"; code=$?
        done_iters=$(last_iter)
        if [[ "$done_iters" =~ ^[0-9]+$ ]] && [ "$done_iters" -ge "$ITERS" ]; then
            say "finished: $done_iters iterations"; exit 0
        fi
        say "training exited (code $code) before finishing; see runs/$RUN.out"; exit 1
    fi
    GAMES=$(( GAMES / 2 < 8 ? 8 : GAMES / 2 ))
    say "waiting for free memory >= $RESUME_FREE%"
    until [ "$(free_pct)" -ge "$RESUME_FREE" ] 2>/dev/null; do sleep 30; done
done
