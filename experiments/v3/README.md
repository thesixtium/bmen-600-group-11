# v3: LSTM, GRU and their spiking forms (session 1 only)

> Gated recurrent layers (long short-term memory, LSTM, and gated recurrent unit, GRU) and spiking forms of them, on raw EEG and behind EEGNet's first block. A 9-fold screen of 20 arms, then a full run of the eight 64-unit arms on all 90 folds with a complete record per job. Every number is a session-1 validation accuracy (58 trials of the target's session 1 per fold). The target's session 2, the test session of the research plan, was never loaded.

## 0. Status

| Item | State |
|---|---|
| 9-fold screen (20 arms) | Done. `SCREEN_README.md`, `results/`, `results_repeat/` |
| Full run (8 arms x 90 folds = 720 jobs) | Done, 0 failed. `results_full/` |
| Protocol of the full run | `PROTOCOL_full_run.md`, fixed before the start. Section 8 lists two changes made after the start and one correction of the analysis after the run |
| Analysis | `results_full/analysis/RESULTS_full_run.md` and its CSV files |
| Correction of 30 November 2026 | The analysis was corrected after the run: five exact p-values and five Holm values changed, all in comparisons that are not significant before or after (for example 0.098 to 0.125 and 0.734 to 0.758); the counts of folds above chance rose by 2 to 6 per arm; and one label-shuffle value at exactly 21 of 58 is now counted as above chance. No conclusion changed and nothing was retrained. See the note under the comparison table in section 1 and `PROTOCOL_full_run.md` sections 6.1 and 8 |
| Plan status | `[DEVIATION: LSTM, GRU and their spiking forms are not in the submitted research plan. Exploratory]` |
| Open | `[TBD: second run of one job per arm, protocol section 6]`. `[TBD: the RSNN on the same 90 folds]`. EEGNet has a score on these folds since the v2.2b full run (`../v2.2b-full/`): 0.631 |

## 1. Results of the full run

Session-1 validation accuracy, mean ± SD over 9 subjects (each subject = mean of its 10 repeats). Kept model = the fine-tuning epoch with the lowest validation loss (selected on the same 58 trials, so optimistic). Last-epoch model = epoch 100, no selection.

| Arm | Model | Trainable parameters | Kept model | Last-epoch model | Cohen's kappa (kept) | Before fine-tuning (288 trials) |
|---|---|---|---|---|---|---|
| `raw_lstm64` | LSTM, raw EEG | 22,788 | 0.474 ± 0.140 | 0.429 ± 0.131 | 0.300 | 0.309 |
| `raw_gru64` | GRU, raw EEG | 17,156 | 0.489 ± 0.144 | 0.460 ± 0.144 | 0.319 | 0.330 |
| `conv_lstm64` | LSTM, front end | 19,532 | 0.550 ± 0.169 | 0.517 ± 0.163 | 0.400 | 0.374 |
| `conv_gru64` | GRU, front end | 14,796 | 0.532 ± 0.186 | 0.498 ± 0.172 | 0.376 | 0.387 |
| `raw_slstm64` | Spiking LSTM, raw EEG | 22,789 | 0.503 ± 0.166 | 0.500 ± 0.167 | 0.338 | 0.345 |
| `raw_sgru64` | Spiking GRU, raw EEG | 17,157 | 0.506 ± 0.152 | 0.476 ± 0.147 | 0.342 | 0.338 |
| `conv_slstm64` | Spiking LSTM, front end | 19,533 | 0.505 ± 0.165 | 0.484 ± 0.169 | 0.340 | 0.380 |
| `conv_sgru64` | Spiking GRU, front end | 14,797 | 0.531 ± 0.179 | 0.496 ± 0.169 | 0.374 | 0.379 |

Planned comparisons: exact two-sided Wilcoxon signed-rank test on the 9 subject differences, Holm correction over 6.

| Question | First − second | Outcome | Mean difference | Subjects higher: first / second | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| spiking form of the LSTM on raw EEG | `raw_slstm64` − `raw_lstm64` | accuracy kept | +0.029 | 6 / 3 | 0.125 | 0.39064 |
| spiking form of the LSTM on raw EEG | `raw_slstm64` − `raw_lstm64` | accuracy last epoch | +0.071 | 8 / 1 | 0.01172 | 0.0586 |
| spiking form of the GRU on raw EEG | `raw_sgru64` − `raw_gru64` | accuracy kept | +0.017 | 6 / 3 | 0.25 | 0.5 |
| spiking form of the GRU on raw EEG | `raw_sgru64` − `raw_gru64` | accuracy last epoch | +0.016 | 6 / 3 | 0.35938 | 0.71876 |
| spiking form of the LSTM behind the front end | `conv_slstm64` − `conv_lstm64` | accuracy kept | -0.046 | 0 / 7 | 0.01562 | 0.0781 |
| spiking form of the LSTM behind the front end | `conv_slstm64` − `conv_lstm64` | accuracy last epoch | -0.033 | 3 / 6 | 0.17188 | 0.68752 |
| spiking form of the GRU behind the front end | `conv_sgru64` − `conv_gru64` | accuracy kept | -0.002 | 4 / 5 | 0.75781 | 0.75781 |
| spiking form of the GRU behind the front end | `conv_sgru64` − `conv_gru64` | accuracy last epoch | -0.002 | 4 / 5 | 0.75781 | 0.75781 |
| front end for the LSTM | `conv_lstm64` − `raw_lstm64` | accuracy kept | +0.076 | 9 / 0 | 0.00391 | 0.02346 |
| front end for the LSTM | `conv_lstm64` − `raw_lstm64` | accuracy last epoch | +0.088 | 9 / 0 | 0.00391 | 0.02346 |
| front end for the GRU | `conv_gru64` − `raw_gru64` | accuracy kept | +0.043 | 6 / 3 | 0.09766 | 0.39064 |
| front end for the GRU | `conv_gru64` − `raw_gru64` | accuracy last epoch | +0.038 | 5 / 4 | 0.17188 | 0.68752 |

Correction of 30 November 2026: five exact p-values and five Holm values of this table changed after its first version, all in comparisons that are not significant before or after. Kept model: spiking LSTM on raw EEG 0.09766 to 0.125; spiking GRU behind the front end 0.73438 to 0.75781 (exact and Holm). Last-epoch model: spiking LSTM behind the front end 0.20312 to 0.17188 (Holm 0.81248 to 0.68752); spiking GRU behind the front end 0.82031 to 0.75781 (exact and Holm); front end for the GRU 0.20312 to 0.17188 (Holm 0.81248 to 0.68752); spiking GRU on raw EEG, Holm only, 0.81248 to 0.71876. The first analysis had two faults. It took differences of floating-point means, in which two subjects with the same number of correct trials can differ in the last digit. And it used `scipy.stats.wilcoxon(method="exact")`, whose null distribution assumes that no two differences are equal; 7 of the 12 comparisons have equal differences. `code/analyze_full.py` now uses the counts of correct trials and compares the statistic with all sign assignments, which is exact also with ties. It also counts a fold as above chance from 21 of 58 correct trials (`results_full/analysis/per_subject.csv`). No training was repeated, no job record changed, and no mean, median, confidence interval or conclusion changed. Details: `PROTOCOL_full_run.md` sections 6.1 and 8. `logs/full_analysis.txt` is the log of the first analysis and keeps the old values.

Significant after correction: front end for the LSTM (accuracy kept); front end for the LSTM (accuracy last epoch). With 9 subjects the smallest possible Holm-corrected p-value is 0.023. A non-significant result is not evidence of no difference. The full table with medians and bootstrap 95 % confidence intervals is in `results_full/analysis/`.

## 2. Folder layout

| Path | Content |
|---|---|
| `code/screen_v3.py` | LSTM and GRU arms (`GatedNet`), shared training and evaluation loop |
| `code/screen_v3_spiking.py` | Spiking LSTM and spiking GRU arms (`SpikingGatedNet`) |
| `code/full_run.py` | One job of the full run with its complete record; `prepare` and `finalize` steps |
| `code/analyze_full.py`, `code/analyze_v3.py` | Analysis of the full run and of the screen |
| `code/run_v3_full.sh`, `run_v3.sh`, `run_v3_spiking.sh`, `run_shuffle_check.sh` | Job queues (3 jobs at a time, resumable) |
| `results_full/<arm>_s<T>_r<R>.json` | One record per job: settings, fold definition with trial indices, environment, code and data hashes, times, kept epochs, accuracy, kappa, macro-F1 and confusion matrices, firing statistics of spiking arms |
| `results_full/histories/*.csv.gz` | Per epoch and phase: learning rate, training and validation loss and accuracy, largest gradient norm before clipping, share of clipped steps, seconds. Row `epoch = -1` is before any update |
| `results_full/predictions/*.json` | Labels and logits of the 58 validation trials (kept and last-epoch model) and of the 288 target trials before fine-tuning |
| `results_full/weights/*.pt` | Kept weights after pretraining and after fine-tuning (about 170 KB each). Hash in the record |
| `results_full/MANIFEST.json`, `PACKAGES.txt`, `SHA256SUMS` | Run manifest, full package list, checksums of every result file |
| `results/`, `results_repeat/` | The 9-fold screen (two identical runs of each job). Records and histories, no weights |
| `logs/` | One log per job. Local folder paths are replaced by `<workspace>` |
| `PROVENANCE.md`, `code_diffs.txt` | How the files here relate to the code that ran |

## 3. Load a trained model

```python
import json, sys, torch
sys.path.insert(0, "experiments/v3/code")          # from the repository root
import screen_v3 as G, screen_v3_spiking as SP

rec = json.load(open("experiments/v3/results_full/conv_lstm64_s1_r0.json"))
arm = rec["arm"]
if arm in SP.ARMS:
    model = SP.SpikingGatedNet(*SP.ARMS[arm])
else:
    model = G.GatedNet(*G.ARMS[arm])
state = torch.load("experiments/v3/results_full/" + rec["files"]["weights"], map_location="cpu", weights_only=True)
model.load_state_dict(state["finetuned"])          # "pretrained" holds the kept pretraining weights
model.eval()                                       # input: (batch, 22, 256) EEG in microvolts, session 1 of the target
```

The input standardization statistics are stored inside the weights (buffers), so no extra file is needed. The fold of each job (pretraining subjects, the 80 % and 20 % trial indices of the target's session 1) is in the record under `fold`.

## 4. Reproduce and verify

| Step | Command (from `experiments/v3/`) |
|---|---|
| Check that no result file changed | `cd results_full && sha256sum -c SHA256SUMS` |
| Recompute every table and test from the records | `python code/analyze_full.py` (reads records only, no GPU) |
| Recompute a metric from the saved predictions | load `results_full/predictions/<job>.json`, take the argmax of the logits, compare with the labels |
| Rerun one job | build the data cache once with `python ../v1.5/code/screen_common.py`, then `python code/full_run.py run --arm conv_lstm64 --fold 1:0 --out results_rerun`. Training is deterministic: the record must match the published one |
| Rerun everything | `PY=python code/run_v3_full.sh` (about 60 GPU hours on one laptop GPU) |

Environment of the run: Python 3.12.14, PyTorch 2.4.0+cu121, CUDA 12.1, cuDNN 90100, snnTorch 1.0.0, GPU NVIDIA GeForce RTX 4060 Laptop GPU; deterministic algorithms on. Package list: `results_full/PACKAGES.txt`.

## 5. Run record

Run from 27 November 2026, 16:30, to 30 November 2026, 17:59 (local time). Three jobs ran at a time on one GPU. Three jobs of `raw_slstm64` were paused for about 16.7 hours on 28 to 29 November, so their total time includes the pause; their time per epoch does not.

| Arm | Jobs | Median minutes per job | Median kept epoch, pretraining / fine-tuning |
|---|---|---|---|
| `raw_lstm64` | 90 | 1.83 | 15.0 / 45.0 |
| `raw_gru64` | 90 | 1.71 | 24.5 / 29.5 |
| `conv_lstm64` | 90 | 2.31 | 30.5 / 82.5 |
| `conv_gru64` | 90 | 2.24 | 24.5 / 68.5 |
| `raw_slstm64` | 90 | 44.42 | 126.5 / 98.0 |
| `raw_sgru64` | 90 | 37.76 | 36.0 / 34.0 |
| `conv_slstm64` | 90 | 13.74 | 38.0 / 90.5 |
| `conv_sgru64` | 90 | 11.01 | 24.0 / 75.5 |

## 6. Limits

| Limit | Detail |
|---|---|
| Not a test result | Session-1 validation accuracy only. Session 2 was never loaded |
| Selection | The kept model is selected on the scoring trials. A label-shuffle check reached 0.414 with the kept model and 0.155 with the last-epoch model of the same job (`PROTOCOL_full_run.md` section 6.1). Both outcomes are reported |
| Small sample | 9 subjects from one dataset and one laboratory |
| No RSNN on these 90 folds; EEGNet only from a later run | The RSNN has no score on these folds: its comparison is from the 9-fold screens only (`../v2.x/`, `SCREEN_README.md`). EEGNet was not part of this run. The v2.2b full run (`../v2.2b-full/`) later scored the saved EEGNet models of the v1 run on the same 58 validation trials of every fold: 0.631, against 0.474 to 0.550 for the eight arms here (kept model). This is a description; no test between the two runs was planned |
| Spiking forms are hybrids | Gates and recurrence use the analog membrane potential. Only the output of the layer is spikes |
