#!/usr/bin/env bash
# Full run of the eight 64-unit arms of v3 (PROTOCOL_full_run.md): 9 targets x 10 repeats = 90 folds per arm,
# session 1 only. Every job writes its audit record (code/full_run.py). 3 jobs at a time; finished jobs are skipped, so the
# same command resumes after a stop. Order: LSTM and GRU first (about 1 minute per job), then the spiking arms behind
# the front end, then the spiking arms on raw EEG (the slow ones).
#   start in tmux:  tmux new -d -s v3full ./run_v3_full.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1  # experiments/v3/
export PY=${PY:-python}
mkdir -p logs results_full
[ -e results_full/MANIFEST.json ] || "$PY" -B code/full_run.py prepare
for a in conv_lstm64 conv_gru64 raw_lstm64 raw_gru64 conv_slstm64 conv_sgru64 raw_slstm64 raw_sgru64; do
    for r in 0 1 2 3 4 5 6 7 8 9; do for t in 1 2 3 4 5 6 7 8 9; do echo "$a $t $r"; done; done
done | xargs -P 3 -L 1 bash -c '
    [ -e "results_full/${0}_s${1}_r${2}.json" ] && exit 0
    if "$PY" -B -u code/full_run.py run --arm "$0" --fold "$1:$2" > "logs/full_${0}_s${1}_r${2}.txt" 2>&1; then echo "$(date "+%d %H:%M") ok   $0 s$1 r$2"
    else echo "$(date "+%d %H:%M") FAILED $0 s$1 r$2"; fi'
"$PY" -B code/full_run.py finalize
"$PY" -B code/analyze_full.py > logs/full_analysis.txt 2>&1
date -Iseconds > results_full/DONE
