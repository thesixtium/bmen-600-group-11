#!/usr/bin/env bash
# v2.2b full run (PROTOCOL.md): 2 arms x 9 targets x 10 repeats = 180 jobs, session 1 only, 3 at a time.
# Finished jobs are skipped, so the same command resumes. Ends with the repeat check, SHA256SUMS and the analysis.
#   start in tmux:  tmux new -d -s v22bfull code/run_full.sh
# Everything this script prints is also in logs/run_full.txt. It ends with results/DONE (exit 0) only when all 180
# records exist and every closing step worked; otherwise with results/INCOMPLETE (exit 1) that says what is missing.
# This file is one of the hashed code files of the run: do not edit it while the run is going.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1  # experiments/v2.2b-full/
# PY: the Python of an environment with the packages of results/PACKAGES.txt.
export PY=${PY:-python}
mkdir -p logs results
exec > >(tee -a logs/run_full.txt) 2>&1
echo "=== run_full.sh started $(date -Iseconds)"
rm -f results/DONE results/INCOMPLETE

# Gate: the split audit of all 90 folds must pass and the training code must be committed.
# "prepare" writes MANIFEST.json only then.
if [ ! -e results/MANIFEST.json ]; then
    "$PY" -B code/full_run_frozen.py prepare > logs/prepare.txt 2>&1 || { echo "prepare failed (logs/prepare.txt): no job started"; tail -2 logs/prepare.txt; exit 1; }
fi

for a in frozen_rsnn64 frozen_rnn64; do
    for r in 0 1 2 3 4 5 6 7 8 9; do for t in 1 2 3 4 5 6 7 8 9; do echo "$a $t $r"; done; done
done | xargs -P 3 -L 1 bash -c '
    [ -e "results/${0}_s${1}_r${2}.json" ] && exit 0
    if "$PY" -B -u code/full_run_frozen.py run --arm "$0" --fold "$1:$2" > "logs/full_${0}_s${1}_r${2}.txt" 2>&1; then echo "$(date "+%d %H:%M") ok   $0 s$1 r$2"
    else echo "$(date "+%d %H:%M") FAILED $0 s$1 r$2"; fi'

problems=""
# Check of PROTOCOL.md section 6: one job per arm a second time (target 5, repeat 5, fixed in advance).
# The analysis compares its predictions and history with the first run.
for a in frozen_rsnn64 frozen_rnn64; do
    "$PY" -B -u code/full_run_frozen.py run --arm "$a" --fold 5:5 --out results/repeat_check > "logs/repeat_${a}_s5_r5.txt" 2>&1 \
        || problems="$problems; second run of $a failed"
done
n=$(find results -maxdepth 1 -name "frozen_*_s*_r*.json" | wc -l)
[ "$n" -eq 180 ] || problems="$problems; $n of 180 job records"
"$PY" -B code/full_run_frozen.py finalize || problems="$problems; finalize failed"
"$PY" -B code/analyze_frozen.py > logs/analysis.txt 2>&1 || problems="$problems; analysis failed (logs/analysis.txt)"
failed_checks=$(grep -c ",False$" results/analysis/checks.csv 2>/dev/null || true)
if [ -z "$problems" ]; then
    echo "$(date -Iseconds) all 180 jobs done; checks that did not pass: ${failed_checks:-unknown} (results/analysis/RESULTS.md)" | tee results/DONE
else
    echo "$(date -Iseconds) NOT complete$problems" | tee results/INCOMPLETE
    exit 1
fi
