#!/usr/bin/env bash
# Runs the v3 screen: 12 arms x 9 development folds, each job twice (results/, then results_repeat/), 3 at a time.
# A job whose result file exists is skipped, so the same command resumes. One log per job in logs/.
#   start in tmux:  tmux new -d -s v3screen ./run_v3.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1  # experiments/v3/
export PY=${PY:-python}
mkdir -p logs results results_repeat
ARMS="conv_lstm64 conv_gru64 raw_lstm17 raw_gru17 conv_lstm17 conv_gru17 raw_lstm64 raw_gru64 raw_lstm6 raw_gru7 conv_lstm64_last raw_lstm64_last"
for out in results results_repeat; do
    for a in $ARMS; do for t in 1 2 3 4 5 6 7 8 9; do echo "$out $a $t"; done; done | xargs -P 3 -L 1 bash -c '
        [ -e "$0/${1}_s${2}_r0.json" ] && exit 0
        if "$PY" -B -u code/screen_v3.py --arm "$1" --fold "$2:0" --out "$0" > "logs/${0}_${1}_s${2}.txt" 2>&1; then echo "$(date +%H:%M) ok   $0 $1 s$2"
        else echo "$(date +%H:%M) FAILED $0 $1 s$2"; fi'
done
"$PY" -B code/analyze_v3.py > logs/analysis.txt 2>&1
date -Iseconds > results/DONE
