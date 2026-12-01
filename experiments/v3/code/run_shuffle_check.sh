#!/usr/bin/env bash
# Label-shuffle check of PROTOCOL_full_run.md section 6: one non-spiking and one spiking arm, folds 1, 3 and 9 of
# repeat 0, trained on permuted training labels. Output in results_check/ (never in results_full/).
cd "$(dirname "$0")/.." || exit 1  # experiments/v3/
PY=${PY:-python}
mkdir -p logs
for j in "raw_gru64 1" "raw_gru64 3" "raw_gru64 9" "conv_slstm64 1" "conv_slstm64 3" "conv_slstm64 9"; do
    set -- $j
    "$PY" -B -u code/full_run.py run --arm "$1" --fold "$2:0" --shuffle-labels --out results_check > "logs/shuffle_$1_s$2.txt" 2>&1 &
done
wait
"$PY" -B - <<'EOF'
import glob, json
for f in sorted(glob.glob("results_check/*_r0.json")):
    d = json.load(open(f))
    print(f"{d['arm']:13s} s{d['target']}  labels shuffled {d['training_labels_shuffled']}  20 % split: kept {d['ft_ft_val']:.3f}, "
          f"last epoch {d['ft_ft_val_last_epoch']:.3f}  (threshold 0.362)")
EOF
