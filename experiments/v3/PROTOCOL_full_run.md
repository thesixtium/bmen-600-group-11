# Protocol of the v3 full run (fixed before the run)

> This file fixes what the full run of the eight 64-unit arms claims, how it is analysed and what every job saves. It was written before any of the 90-fold results existed. A change after the start is added in section 8 with its date and reason, and is not made silently. Its hash is stored in `results_full/MANIFEST.json`.

## 0. Status

| Item | State | Your open action |
|---|---|---|
| Code | `full_run.py`, `run_v3_full.sh` | None |
| Check before the start | One job (`conv_lstm64`, target 1, repeat 0) reproduces the screen result exactly: accuracy 0.7414, kept epochs 15 and 100 | None |
| Run | Not started | Give the start signal |
| Plan status | `[DEVIATION: the models are not in the submitted research plan. Exploratory]` | Agree with the group before the result is used in the report |

## 1. Claim and scope

| Item | Fixed value |
|---|---|
| Question | On session-1 data of BCI Competition IV 2a, do gated recurrent layers (LSTM, GRU) and their spiking forms reach a higher 4-class accuracy than each other, with and without a convolutional front end? |
| What is NOT claimed | Accuracy on a new session. Session 2 (the test session of the research plan) is not loaded by any script of this run. No result of this run is a test result |
| Population | 9 subjects of one public dataset, one laboratory. A small-sample estimate |
| Unit of analysis | The subject. The 10 repeats of a subject are averaged first, which gives 9 paired values per arm |
| Folds | 9 target subjects × 10 repeats = 90 per arm. Fold seed = 2026 + 100 × target + repeat, as in the group pipeline |
| Split per fold | Pretraining on session 1 of 5 other subjects, 3 others for validation. Fine-tuning on 80 % of the target's session 1 (stratified). The other 20 % (58 trials) is the validation split |

## 2. Arms

| Arm | Front end | Unit | Spiking | Trainable parameters |
|---|---|---|---|---|
| `raw_lstm64`, `raw_gru64` | None: 22 standardized channels, 256 steps | LSTM, GRU, 64 units | No | 22,788 and 17,156 |
| `conv_lstm64`, `conv_gru64` | EEGNet block 1: 8 values, 64 steps | LSTM, GRU, 64 units | No | 19,532 and 14,796 |
| `raw_slstm64`, `raw_sgru64` | None | Spiking LSTM, spiking GRU, 64 units | Output spikes, learned threshold | 22,789 and 17,157 |
| `conv_slstm64`, `conv_sgru64` | EEGNet block 1 | Spiking LSTM, spiking GRU, 64 units | Output spikes, learned threshold | 19,533 and 14,797 |

Model code: `screen_v3.py` and `screen_v3_spiking.py`, unchanged from the screen. Training: 500 pretraining and 100 fine-tuning epochs, Adam, learning rate 0.001, batch 64, dropout 0.25 and 0.5, gradient clipping at norm 1.0, cross-entropy loss. No setting is tuned in this run.

## 3. Outcomes

| Outcome | Definition | Role |
|---|---|---|
| Accuracy of the kept model on the 20 % split | Kept model = the fine-tuning epoch with the lowest validation loss | Primary. Optimistic: the same 58 trials select the epoch and give the score |
| Accuracy of the last-epoch model on the 20 % split | Epoch 100, no selection | Secondary. Free of the selection bias. Reported beside the primary value |
| Cohen's kappa, macro-F1, confusion matrix | From the saved predictions | Secondary |
| Accuracy before fine-tuning on the target's 288 trials | Kept pretraining model. The target is unseen at that point | Secondary: transfer across subjects |
| Chance level | Binomial threshold for 58 trials at p = 0.25, alpha 0.05: 21 of 58 = 0.362 per fold | Reference |

## 4. Planned comparisons and tests

| # | Comparison (9 paired subject values) | Question |
|---|---|---|
| 1 | `raw_slstm64` − `raw_lstm64` | Does the spiking form change the LSTM on raw EEG? |
| 2 | `raw_sgru64` − `raw_gru64` | The same for the GRU |
| 3 | `conv_slstm64` − `conv_lstm64` | The same behind the front end |
| 4 | `conv_sgru64` − `conv_gru64` | The same behind the front end |
| 5 | `conv_lstm64` − `raw_lstm64` | Does the front end help the LSTM? |
| 6 | `conv_gru64` − `raw_gru64` | Does the front end help the GRU? |

| Item | Fixed value |
|---|---|
| Test | Exact two-sided Wilcoxon signed-rank test on the 9 subject differences, for the primary outcome |
| Correction | Holm over the 6 comparisons |
| Effect size | Mean and median paired difference, number of subjects with a higher value, bootstrap 95 % confidence interval of the median difference over subjects (10,000 resamples, seed 2026) |
| Smallest possible p-value | 0.0039 for 9 subjects, so 0.023 after Holm over 6 tests. A non-significant result is not evidence of no difference |
| Not tested | Comparisons with the RSNN and with EEGNet: no session-1 score of those models exists for repeats 1 to 9. They are shown for repeat 0 only, as description |
| Spread | Mean ± standard deviation over the 10 repeats per subject, and over the 9 subjects |

## 5. What every job saves, and why

| Saved | File | Why |
|---|---|---|
| All settings of the model and the training | `<job>.json` | The run can be repeated from the record |
| Fold definition: seed, pretraining and validation subjects, the 80 % and 20 % trial indices, trials and class counts per split | `<job>.json` | Shows that no trial is in two splits and that the target is not in pretraining |
| Git commit, list of uncommitted code files, SHA-256 of every code file and of the data cache | `<job>.json` | Ties each number to the exact code and data |
| Software and hardware: Python, PyTorch, NumPy, SciPy, scikit-learn, snnTorch, MOABB, CUDA, cuDNN, GPU, driver, deterministic flags | `<job>.json`; full package list once in `MANIFEST.json` | Results depend on versions |
| Start and end time, seconds per phase and per epoch, peak GPU memory | `<job>.json`, history | Cost of each model. Shows when a job ran |
| Per epoch: learning rate, training and validation loss and accuracy, largest gradient norm before clipping, share of clipped steps. A row before any update | `histories/<job>.csv.gz` | The curve is the evidence for underfitting, overfitting or a collapse |
| Kept epoch per phase, largest loss, non-finite flag | `<job>.json` | A collapsed run must not look like a weak model |
| Labels and logits of the 58 validation trials for the kept and the last-epoch model, and of the 288 target trials before fine-tuning | `predictions/<job>.json` | Every metric and test can be recomputed without the model |
| Accuracy, kappa, macro-F1, confusion matrix for each of these | `<job>.json` | Reported values |
| Kept weights after pretraining and after fine-tuning, with their SHA-256 | `weights/<job>.pt` (not in git, about 170 KB per job) | The model can be scored again, for example on session 2 after the group agrees, without training |
| Spiking arms: firing statistics before training and after fine-tuning, gradient norms before training, learned threshold | `<job>.json` | A silent or saturated layer is a silent failure |
| Console output | `logs/full_<job>.txt` | Warnings that no field records |
| A failed job: the error and the traceback | `failed/<job>.json` | Failed runs are reported, not hidden |
| SHA-256 of every result file, written at the end | `SHA256SUMS` | A later change of a result file is detectable |

| Not saved | Why not |
|---|---|
| Weights of every epoch, optimizer state | About 100 MB per job. Not needed to check a reported number. The run is deterministic and can be repeated |
| Activations, spike trains, per-epoch predictions | Large, and recomputable from the kept weights |
| Copies of the EEG data | Public dataset. The cache hash identifies the exact preprocessed data |

Expected size: about 40 MB in git for 720 jobs (records, histories, predictions) and about 125 MB of weights outside git.

## 6. Checks

| When | Check | Pass means |
|---|---|---|
| Before the start (done) | Reproduction of a screen result by the new script | Identical accuracy and kept epochs |
| Before the start | Label-shuffle test on 3 folds of one non-spiking and one spiking arm | Accuracy on the 20 % split at or below 0.362 |
| In every job | Split assertions: 288 target trials, 80 % and 20 % disjoint, target not among pretraining or validation subjects | The job stops if one fails |
| After the run | Every arm has 90 result files, none in `failed/`. Repeat 0 equals the screen. One job per arm is run a second time | Identical result |
| After the run | Largest loss and kept epochs per arm. Firing statistics of the spiking arms | Reported in the summary, whatever they are |

### 6.1 Outcome of the label-shuffle check (27 November 2026, before the start)

Six jobs trained on permuted training labels (`run_shuffle_check.sh`, records in `results_check/`, not in git).

| Arm | Target | Kept model, 20 % split | Last-epoch model, 20 % split |
|---|---|---|---|
| `raw_gru64` | 1 | 0.362 | 0.310 |
| `raw_gru64` | 3 | 0.241 | 0.190 |
| `raw_gru64` | 9 | 0.241 | 0.241 |
| `conv_slstm64` | 1 | 0.345 | 0.345 |
| `conv_slstm64` | 3 | **0.414** | 0.155 |
| `conv_slstm64` | 9 | 0.241 | 0.259 |

| Reading | Detail |
|---|---|
| Against the stated pass rule | 5 of 6 kept-model values are at or below 0.362. One is above (0.414, 24 of 58 trials). The rule as written is not met for that job |
| Last-epoch model | All 6 values are at or below 0.362 (mean 0.250, the chance level) |
| Correction of 30 November 2026 | 21 of 58 correct trials (0.362) is itself above chance: P(X >= 21) = 0.038, P(X >= 20) = 0.068. By that rule 4 of 6 kept-model values are below the threshold, one equals it (`raw_gru64`, target 1: 21 of 58; its last-epoch value is 0.310) and one is above it (24 of 58). All 6 last-epoch values are below it (20 of 58 at most). The first row said "5 of 6", because it counted the value at 21 of 58 as below the threshold. The reading is unchanged: the kept-model value carries the selection bias, and the last-epoch values show no label leak |
| Cause of the one high value | The kept model is the epoch with the lowest loss on the same 58 trials, with their true labels. Choosing among 100 epochs on the scoring trials can lift a model that learned nothing above chance. The last-epoch value of the same job is 0.155. This is the selection bias named in section 3, not a label leak |
| Consequence | The run starts. The kept-model accuracy stays the primary outcome because the screens used it, but every table and test is given for the last-epoch accuracy as well, and a conclusion that holds only for the kept model is reported as not established |

## 7. Reporting rules

| Rule | Detail |
|---|---|
| All arms and all folds are reported | Also arms that score low and jobs that fail |
| Words | "Session-1 validation accuracy", never "test accuracy" |
| Selection | Primary and last-epoch value side by side |
| Sources | Dataset: BCI Competition IV 2a `[cite: dataset description]`. Software cited by its official reference `[cite: PyTorch, snnTorch, MOABB, scikit-learn, SciPy]` |
| Data use | Public data with subject codes only. No raw data are redistributed |
| AI use | The code and this protocol were written with an AI assistant and are logged in `ai-use-log.md`. The group must be able to explain every choice here |

## 8. Changes after the start

| Date | Change | Reason |
|---|---|---|
| 27 November 2026, minutes after the start | The full package list is in `results_full/PACKAGES.txt` (174 packages), not in `MANIFEST.json`, where the `pip_freeze` field is empty | The environment has no `pip` module, so the manifest step returned an empty list. The list was written from the installed package metadata instead. `full_run.py` was not changed, so every job keeps the same code hash. The versions of the libraries that matter are also in every job record |

| 30 November 2026, during the run | The code check of `analyze_full.py` uses the SHA-256 of all code files, not the git commit | Results and notes were committed while the run went on, so the recorded git commit changes between jobs (6 commits) although no code file changed. All 705 jobs finished by then carry the same code hashes. The commits are still listed in the check |
| 30 November 2026, after the run | Correction of the analysis, no new training. `analyze_full.py` now (1) builds the subject values of the signed-rank test from the counts of correct trials (exact fractions), (2) computes the p-value by full enumeration of the sign assignments, with mean ranks for tied differences, and (3) counts a fold as above chance from 21 of 58 correct trials. Five exact p-values changed. Kept model: spiking LSTM against LSTM on raw EEG 0.098 to 0.125; spiking GRU against GRU behind the front end 0.734 to 0.758. Last-epoch model: spiking LSTM against LSTM behind the front end 0.203 to 0.172; spiking GRU against GRU behind the front end 0.820 to 0.758; front end for the GRU 0.203 to 0.172. Five Holm values changed with them (kept model: 0.734 to 0.758; last-epoch model: 0.812 to 0.719 for the spiking GRU on raw EEG, 0.812 to 0.688 for the spiking LSTM behind the front end and for the front end for the GRU, 0.820 to 0.758 for the spiking GRU behind the front end). The "folds above chance" counts in `per_subject.csv` rose by 2 to 6 folds per arm. No mean, median, confidence interval or count of subjects changed, and no statement about significance changed: the front end for the LSTM stays the only significant comparison (p = 0.0039, Holm 0.023, no tied differences) | A code review of the next run found three faults that this script shared. (1) The differences were taken between floating-point means; two subjects with the same number of correct trials can differ in the last bit, so a tie between two differences was ranked as if one were larger. (2) `scipy.stats.wilcoxon(method="exact")` uses the null distribution for data without ties; 7 of the 12 comparisons have tied differences, and for these its p-value is not the exact one (SciPy's own permutation method gives a different value). (3) The rule was "more than 21 of 58", but 21 of 58 is already above chance: P(X >= 21) = 0.038, P(X >= 20) = 0.068. The correction was made in two steps on the same day: the first step fixed (1) and (3) and gave 0.129 and 0.820 for the two kept-model values; the second step fixed (2) and gave the values stated here. The 720 job records, predictions and weights are untouched (`SHA256SUMS` still verifies) |

The protocol hash in `MANIFEST.json` is the hash of this file at the start, before this section was filled. The git history shows every later change.
