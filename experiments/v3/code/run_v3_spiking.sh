#!/usr/bin/env bash
# Runs the spiking LSTM and spiking GRU arms of v3 after the LSTM / GRU screen (tmux session v3screen) has ended.
# Front-end arms: every job twice (results/, results_repeat/). Raw-EEG arms: once (256 steps make them slow), then a
# second run of 3 folds each for the run-to-run noise. 3 jobs at a time; finished jobs are skipped.
#   start in tmux:  tmux new -d -s v3spiking ./run_v3_spiking.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1  # experiments/v3/
export PY=${PY:-python}
mkdir -p logs results results_repeat
while tmux has-session -t "=v3screen" 2>/dev/null; do sleep 30; done
{
    for a in conv_slstm64 conv_sgru64 conv_slstm17 conv_sgru17; do for t in 1 2 3 4 5 6 7 8 9; do echo "results $a $t"; done; done
    for a in conv_slstm64 conv_sgru64 conv_slstm17 conv_sgru17; do for t in 1 2 3 4 5 6 7 8 9; do echo "results_repeat $a $t"; done; done
    for a in raw_slstm17 raw_sgru17 raw_slstm64 raw_sgru64; do for t in 1 2 3 4 5 6 7 8 9; do echo "results $a $t"; done; done
    for a in raw_slstm17 raw_sgru17 raw_slstm64 raw_sgru64; do for t in 1 2 3; do echo "results_repeat $a $t"; done; done
} | xargs -P 3 -L 1 bash -c '
    [ -e "$0/${1}_s${2}_r0.json" ] && exit 0
    if "$PY" -B -u code/screen_v3_spiking.py --arm "$1" --fold "$2:0" --out "$0" > "logs/${0}_${1}_s${2}.txt" 2>&1; then echo "$(date +%H:%M) ok   $0 $1 s$2"
    else echo "$(date +%H:%M) FAILED $0 $1 s$2"; fi'
"$PY" -B code/analyze_v3.py > logs/analysis.txt 2>&1
date -Iseconds > results/DONE_SPIKING
