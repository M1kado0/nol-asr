#!/bin/sh
# Tune, then train the six pilot models. Safe to start again: finished work is skipped.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=src
mkdir -p runs
echo $$ > runs/pilot.pid  # stop only this process group
for stage in start tune train; do
    [ "$stage" = start ] && [ -f start.json ] && continue
    [ "$stage" = tune ] && [ -f pilot.json ] && continue
    for attempt in 1 2 3 4 5; do
        echo "$(date '+%F %T') $stage, attempt $attempt"
        .venv/bin/python -m nol_asr.pilot "$stage" && break
        [ "$attempt" = 5 ] && echo "$stage failed" && exit 1
        sleep 60
    done
done
echo "$(date '+%F %T') all six models are trained"
