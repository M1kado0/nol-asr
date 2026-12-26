#!/bin/sh
# Tune, then train the six pilot models. Safe to start again: finished work is skipped.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=src
mkdir -p runs
echo $$ > runs/pilot.pid  # stop only this process group
echo "Logging to runs/pilot.log"
exec >> runs/pilot.log 2>&1

say() {
    echo "$(date '+%F %T') $1"
    if command -v notify-send > /dev/null; then notify-send -u critical nol-asr "$1"; fi
}

for stage in start tune check train; do
    [ "$stage" = start ] && [ -f start.json ] && continue
    [ "$stage" = tune ] && [ -f pilot.json ] && continue
    for attempt in 1 2 3 4 5; do
        echo "$(date '+%F %T') $stage, attempt $attempt"
        .venv/bin/python -m nol_asr.pilot "$stage"
        code=$?
        [ $code = 0 ] && break
        # Code 3 means a stuck model. Training it longer does not help.
        if [ $code = 3 ] || [ "$attempt" = 5 ]; then
            say "Training stopped at stage '$stage'. See runs/pilot.log"
            exit 1
        fi
        sleep 60
    done
    [ "$stage" = check ] && say "All six models are learning. Full training goes on."
done
say "All six models are trained."
