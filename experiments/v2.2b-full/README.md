# v2.2b full run: frozen EEGNet stage and a recurrent layer, 90 folds (session 1 only)

> EEGNet's first block is copied from the trained EEGNet of the same fold and is not trained further (frozen). A recurrent layer of 64 units is trained on its output: leaky integrate-and-fire (LIF) neurons in one arm, exponential linear units (ELU) in the other. Both arms ran on all 90 folds (180 jobs) with a complete record per job. The 9-fold screen of this model is in `../v2.x/`. Every number is a session-1 validation accuracy (58 trials of the target's session 1 per fold). The target's session 2, the test set of the plan, was never loaded. No number here is a test result.

## 0. Status

| Item | State |
|---|---|
| Full run (2 arms x 90 folds = 180 jobs) | Done, 0 failed. `results/` |
| Protocol | `PROTOCOL.md`, fixed before the start. Section 6.1 has the checks before the start. Section 8 lists what happened after the start: one interruption of the run and one correction of the results text |
| Analysis | `results/analysis/RESULTS.md` and its CSV files |
| Checks after the run | 21 of 21 pass (`results/analysis/checks.csv`) |
| Plan status | `[DEVIATION: a hybrid model with a front end copied from EEGNet is not in the submitted research plan. Exploratory]` |
| Open | `[CONFIRM: the group agrees how the v2.2b result is used in the report]`. `[TBD: which version gets a scored session-2 run]` |

## 1. The model and what is compared

![The v2.2b model](figures/model.svg)

| | Spiking arm (`frozen_rsnn64`) | Non-spiking arm (`frozen_rnn64`) | EEGNet reference |
|---|---|---|---|
| Front end | EEGNet block 1, frozen, copied from the EEGNet of the same fold | The same | Its own block 1, trained in the v1 run |
| After the front end | One all-to-all recurrent layer of LIF neurons (leak 0.9, threshold 1, surrogate gradient with slope 25) | One all-to-all recurrent layer of ELU units | EEGNet block 2 (separable convolution, 8 filters of length 16) |
| Output | Dense layer to 4 classes, from the mean spike rate over 64 steps | Dense layer to 4 classes, from the mean activity over 64 steps | Dense layer to 4 classes |
| Recurrent units | 64 | 64 | none |
| Trained parameters | 4,932 (input 576, recurrent 4,096, output 260) | 4,932 | 796 |
| Frozen parameters | 328 (block 1) | 328 (block 1) | 0 |
| Epochs | 500 pretraining + 100 fine-tuning | 500 + 100 | 500 + 100, in the v1 run |
| Batch size | 64 | 64 | 16 |
| Folds | 90 (9 subjects x 10 repeats) | 90, the same folds | 90, the same folds |

The block is phase-matched: pretraining uses block 1 of the pretrained EEGNet (other subjects only), fine-tuning uses block 1 of the fine-tuned EEGNet (the target's 80 % split). The EEGNet reference is the saved model of the v1 run (`../v1/results/20261029_141407/checkpoints/ann/`), scored on the same 58 validation trials. It is not trained again, and only its kept version exists.

## 2. Results

Session-1 validation accuracy, mean ± SD over 9 subjects (each subject = mean of its 10 repeats). Kept model = the fine-tuning epoch with the lowest validation loss. It is selected twice on the scoring trials: by the EEGNet checkpoint that supplies the block, and by the recurrent layer's own kept epoch. Last-epoch model = epoch 100, no selection by the recurrent layer.

| Arm | Trained parameters | Kept model | Last-epoch model | Cohen's kappa (kept) | Macro-F1 (kept) | Before fine-tuning (288 trials) |
|---|---|---|---|---|---|---|
| `frozen_rsnn64` | 4,932 | 0.630 ± 0.176 | 0.608 ± 0.165 | 0.506 | 0.619 | 0.367 |
| `frozen_rnn64` | 4,932 | 0.634 ± 0.166 | 0.607 ± 0.168 | 0.512 | 0.624 | 0.371 |
| EEGNet reference | 796 | 0.631 ± 0.151 | not saved | 0.508 | 0.619 | 0.375 |

![Accuracy per subject](figures/accuracy_per_subject.svg)

Per subject: square = EEGNet reference; filled dot = kept model, hollow dot = last-epoch model; green = spiking arm, violet = non-spiking arm; whisker = ± 1 SD over the 10 repeats (last column: over the 9 subjects); dashed line = chance threshold of one fold (21 of 58 trials = 0.362). Values: `results/analysis/per_subject.csv`.

Planned comparisons (exact two-sided Wilcoxon signed-rank test on the 9 subject differences, Holm correction over the 2 comparisons of each outcome, bootstrap 95 % interval of the median difference):

| Comparison (first - second) | Outcome | Mean difference | Median difference (95 % CI) | Subjects: first higher / second higher / equal | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| Spiking arm - EEGNet reference | Kept model | −0.001 | +0.002 (−0.036 to +0.021) | 5 / 4 / 0 | 1.00 | 1.00 |
| Spiking arm - EEGNet reference | Last-epoch model against the kept EEGNet | −0.022 | −0.026 (−0.045 to −0.005) | 1 / 8 / 0 | 0.043 | 0.086 |
| Spiking arm - non-spiking arm | Kept model | −0.004 | 0.000 (−0.024 to +0.007) | 4 / 4 / 1 | 0.74 | 1.00 |
| Spiking arm - non-spiking arm | Last-epoch model | +0.002 | +0.009 (−0.019 to +0.017) | 6 / 3 / 0 | 0.82 | 0.82 |

![Paired differences](figures/paired_differences.svg)

No comparison is significant at 0.05 after the Holm correction. The smallest possible exact p-value with 9 subjects is 0.0039. Read as ten separate 9-fold screens, the 10 repeats give gaps of the spiking arm to EEGNet from −0.036 to +0.069 (SD 0.032); repeats 0 to 2 are the three repeats of the screen in `../v2.x/`.

![Median loss per epoch](figures/loss_curves.svg)

Median loss over the 90 folds: solid = training, dashed = validation, dotted = guess level ln 4, triangle = median kept epoch. The validation loss of pretraining (3 other subjects) is lowest early and then rises. The non-spiking arm fits the pretraining subjects much more closely: its pretraining validation loss goes above 5 in 77 of 90 jobs (largest value 94.9). The kept pretraining model comes from before that rise (median kept epoch 6.5 of 500). No loss is non-finite.

## 3. What it shows and what it does not show

| | Statement |
|---|---|
| Shows | Given EEGNet's features, the recurrent spiking layer scores like EEGNet's own second block: 0.630 against 0.631, median difference +0.002 (95 % CI −0.036 to +0.021), exact p = 1.00 |
| Shows | Spiking and non-spiking units do not differ measurably here (−0.004 with the kept model, +0.002 with the last-epoch model) |
| Shows | Without the second selection the spiking layer is 0.022 below EEGNet (8 of 9 subjects lower, exact p = 0.043, Holm p = 0.086). This sets an unselected value against a selected one; the selection bias of the arm is 0.021 |
| Does not show | That a recurrent spiking network equals or beats EEGNet. The front end is EEGNet's and was trained by EEGNet. The model is a hybrid |
| Does not show | That two models are equal. A non-significant test with 9 subjects is not evidence of no difference, and no equivalence test was planned |
| Does not show | Anything about a new session or a new person. The 80 % and 20 % parts are a random split of one session |
| Does not show | Anything about the research question of the plan. The converted spiking network and the plan's recurrent spiking network are not in this run |

The version 3 full run (`../v3/`) used the same 90 folds (fold seed, pretraining and validation subjects and both lists of trial indices are equal in all 720 of its records). On these folds its eight arms reach 0.474 to 0.550 with the kept model. This is a description; no test between the two runs was planned.

![All models with a score on the same 90 folds](figures/all_models_same_folds.svg)

## 4. Checks

| When | Check | Outcome |
|---|---|---|
| Before the start | Split audit of all 90 folds, every fold equal to the v1 fold | 90 of 90 |
| Before the start | Reproduction of the screen (target 1, repeat 0) | Identical accuracies and kept epochs |
| Before the start | Label-shuffle test, first form: only the recurrent layer got permuted labels, the frozen block came from the EEGNet trained on the true labels | Failed: 11, 11, 22 correct trials of 58 (targets 1, 3, 9; limit 0.362). Not a valid test for this model: protocol section 6.1 |
| Before the start | Label-shuffle test of the whole chain (EEGNet and the recurrent layer trained on permuted labels), 9 folds, last-epoch model | Passed: 11, 21, 12, 9, 16, 11, 15, 11, 18 of 58, pooled 124 of 522 (rule: below 148). The rule was changed once, after the first form failed and before this form ran |
| In every job | Fold equal to the v1 fold; arrays equal to the recorded trials; no trial in two splits (by trial values); the v1 EEGNet gives its logged validation loss on the job's data | The job stops if one fails. 180 of 180 passed |
| After the run | 21 checks of `results/analysis/checks.csv`: 90 records per arm, screen folds reproduced (27 and 9), no non-finite loss, one code version, firing of the spiking layer, second run of one job per arm identical, checksum list | 21 of 21 pass |

Run record: 1 December 2026, 13:52 to 23:51 local time, 3 jobs at a time on one laptop GPU. The run was interrupted once by a loss of power (14:45) and continued at 18:24 with the same command, the same code and the same manifest. The 12 finished jobs are unchanged. The 3 jobs that were running ran again from the start and printed the same values at pretraining epoch 100 as before. A job that ends with the power writes no failure record, so the check "every started job has a result" does not count these 3. Details: protocol section 8.

## 5. What is in this folder

| Path | Content |
|---|---|
| `PROTOCOL.md` | Claim, arms, outcomes, planned comparisons, tests and checks, fixed before the start; outcomes of the checks before the start (6.1); changes after the start (8) |
| `code/full_run_frozen.py` | One job (one arm on one fold): checks, training, record. Also `prepare` (manifest, split audit) and `finalize` (checksum list) |
| `code/run_full.sh` | The launcher: 3 jobs at a time, finished jobs are skipped, then the second run of one job per arm, the checksum list and the analysis |
| `code/analyze_frozen.py` | Builds `results/analysis/` from the records. Needs no model, no data and no GPU |
| `code/check_before_start.py` | The checks before the start (reproduction, label-shuffle runs) |
| `results/<arm>_s<target>_r<repeat>.json` | 180 job records: settings, fold definition with trial indices, code and data checksums, software and hardware, times, kept epochs, metrics, confusion matrices, firing statistics, the EEGNet reference on the same trials |
| `results/histories/`, `results/predictions/`, `results/weights/` | Per job: loss and accuracy per epoch; labels and output scores of the validation trials (kept and last-epoch model); kept weights after pretraining and after fine-tuning |
| `results/repeat_check/` | The second run of one job per arm (target 5, repeat 5) |
| `results/split_audit/`, `results/MANIFEST.json`, `results/PACKAGES.txt`, `results/SHA256SUMS`, `results/DONE` | Split audit of the 90 folds, run manifest, package list, checksum of every result file in this folder (731 files), end marker of the launcher |
| `results/analysis/` | `RESULTS.md` and the tables: `summary.csv`, `per_subject.csv`, `comparisons.csv`, `checks.csv`, `coverage.csv`, `run_record.csv` |
| `results_check/` | Records, histories and predictions of the checks before the start (`reproduce/`, `shuffle_layer/`, `shuffle_chain_eegnet_without_max_norm/`, `shuffle_chain/`) |
| `logs/` | The output of every job and of the launcher |
| `figures/` | The five figures of this file |
| `PROVENANCE.md`, `code_diffs.txt` | How the files here differ from the files as run |

## 6. Check the numbers

```bash
cd experiments/v2.2b-full
(cd results && sha256sum -c --quiet SHA256SUMS)   # no output: every result file is unchanged
python -B code/analyze_frozen.py                  # writes results/analysis/ again from the 180 records
```

The analysis reads the records and the screen records in `../v2.x/results/`. It was run in this folder after the copy: all tables are byte-identical to the tables of the run, except one row of `checks.csv` that counts the files of the checksum list (731 here, 913 in the run, because the split manifests are not in this folder).

## 7. Run it again

| Needed | Where |
|---|---|
| Python packages | `results/PACKAGES.txt` (Python 3.12, PyTorch 2.4.0, snnTorch 1.0.0) and one GPU |
| The preprocessed data cache | Built by `../v1.5/code/screen_common.py`; not in the repository |
| The EEGNet checkpoints of the v1 run | `../v1/results/20261029_141407/checkpoints/ann/` (in the repository) |
| Two audit scripts (`sanity.py`, `split_audit.py`) | Not in the repository. `full_run_frozen.py` expects them in `code/audit_tools/`. They write and audit the split manifest of each fold. Their checksums are in every record |

`[CONFIRM: a job has not been run again from this folder. The analysis and the checksum step were run here; the training step was run only in the development workspace]`

## 8. Use of AI

The code, the protocol and this file were written with an AI assistant (`PROTOCOL.md` section 7). `[CONFIRM: code and numbers checked by the group before they are used in the report]`
