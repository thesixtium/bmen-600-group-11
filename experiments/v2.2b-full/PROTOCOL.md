# Protocol of the v2.2b full run (fixed before the run)

> The 9-fold screen v2.2b put EEGNet's first block, copied from the trained EEGNet of the same fold and frozen, in front of a trained recurrent layer. On session-1 validation the spiking version was level with EEGNet in three repeats (+0.011, -0.017, -0.010). This run measures it on all 90 folds with the audit record of the v3 full run. This file was written before any of the 90-fold results existed. A change after the start is added in section 8 with its date and reason. Its hash is stored in `results/MANIFEST.json`.

## 0. Status

| Item | State | Your open action |
|---|---|---|
| Code | `full_run_frozen.py`, `run_full.sh`, `analyze_frozen.py`, `check_before_start.py` | None |
| Checks before the start | Done on 30 November 2026: section 6.1. One check failed in its first form and was replaced before the new form ran | Read section 6.1 |
| Run | Not started | Give the start signal |
| Plan status | `[DEVIATION: a hybrid model with a front end copied from EEGNet is not in the submitted research plan. Exploratory]` | Agree with the group before the result is used in the report |

## 1. Claim and scope

| Item | Fixed value |
|---|---|
| Question | When the recurrent layer receives the features of EEGNet's own trained first block, does a spiking recurrent layer reach the accuracy of EEGNet's own second block and dense layer on the same fold? Does it differ from a non-spiking recurrent layer of the same size? |
| What is NOT claimed | That an RSNN beats EEGNet: the frozen block is trained by EEGNet. Accuracy on a new session: session 2 is not loaded. No result of this run is a test result |
| Population | 9 subjects of one public dataset (BCI Competition IV 2a), one laboratory. A small-sample estimate |
| Unit of analysis | The subject: the 10 repeats of a subject are averaged first, giving 9 paired values per arm |
| Folds | 9 target subjects x 10 repeats = 90 per arm. Fold seed = 2026 + 100 x target + repeat. Every fold must equal the fold of the v1 run whose EEGNet checkpoint is used; the job stops otherwise |
| Split per fold | Pretraining on session 1 of 5 other subjects, 3 others for validation. Fine-tuning on 80 % of the target's session 1 (stratified). The other 20 % (58 trials) is the validation split |
| Limit of the split | The 80 % and 20 % parts are a random stratified split of ONE session of the target, not a split by time: their trials are interleaved in the recording. The score is a within-person, within-session estimate and says nothing about a new session or a new person. The split audit reports this as two warnings (C1: the target is in fine-tuning training and validation; C6: no split named "test"). Both are by design and are not removed |

## 2. Arms and reference

| Arm | Front end | Recurrent layer | Trainable parameters |
|---|---|---|---|
| `frozen_rsnn64` | EEGNet block 1, frozen, from the v1 EEGNet of the same fold | 64 recurrent LIF neurons (leak 0.9, threshold 1, surrogate gradient slope 25) | 4,932 |
| `frozen_rnn64` | The same | 64 recurrent ELU units (non-spiking twin) | 4,932 |
| EEGNet reference | The whole v1 EEGNet of the same fold, scored from its checkpoint | (no training in this run) | 796 |

Phase-matched block: the pretrained EEGNet's block during pretraining (it has seen only the other subjects), the fine-tuned EEGNet's block during fine-tuning. Training: 500 pretraining and 100 fine-tuning epochs, Adam, learning rate 0.001, batch 64, dropout 0.25 and 0.5, gradient clipping at norm 1.0, cross-entropy. Nothing is tuned in this run.

## 3. Outcomes

| Outcome | Definition | Role |
|---|---|---|
| Accuracy of the kept model on the 20 % split | Fine-tuning epoch with the lowest validation loss | Primary. Optimistic |
| Accuracy of the last-epoch model on the 20 % split | Epoch 100, no selection | Secondary, free of the recurrent layer's selection |
| Cohen's kappa, macro-F1, confusion matrix | From the saved predictions | Secondary |
| EEGNet reference accuracy on the same 58 trials | The v1 checkpoint, which v1 kept by the same rule on the same trials | Paired reference. Only a kept version exists |
| Chance level | Binomial threshold for 58 trials at p = 0.25, alpha 0.05: a fold with 21 or more correct trials (0.362) is above chance, because P(X >= 21) = 0.038 and P(X >= 20) = 0.068 | Reference |

Selection bias stated in advance: the frozen block comes from an EEGNet checkpoint that was itself selected on the same 58 trials, and the recurrent layer's kept epoch is selected on them again. The kept-model accuracy is therefore selected twice; the EEGNet reference once. The last-epoch outcome removes the second selection, not the first.

## 4. Planned comparisons and tests

| # | Comparison (9 paired subject values) | Outcome pairs |
|---|---|---|
| 1 | `frozen_rsnn64` - EEGNet reference | Kept vs EEGNet; last epoch vs EEGNet |
| 2 | `frozen_rsnn64` - `frozen_rnn64` | Kept vs kept; last epoch vs last epoch |

| Item | Fixed value |
|---|---|
| Test | Exact two-sided Wilcoxon signed-rank test on the 9 subject differences. The subject values are exact fractions (correct trials / trials). The p-value comes from all sign assignments of the ranked differences (at most 512), with mean ranks for tied differences and zero differences left out, so it is exact also with ties. `scipy.stats.wilcoxon(method="exact")` is not used, because it assumes no ties |
| Correction | Holm over the 2 comparisons, separately for the kept and the last-epoch outcome |
| Effect size | Mean and median paired difference, subjects with a higher value, bootstrap 95 % confidence interval of the median difference (10,000 resamples over subjects, seed 2026) |
| Smallest possible p-value | 0.0039 for 9 subjects, so 0.0078 after Holm over 2. A non-significant result is not evidence of no difference: it cannot show equivalence |
| Reading of "level with EEGNet" | Only as description of the confidence interval of the median difference. No equivalence test is planned |
| Spread | Mean and standard deviation over the 10 repeats per subject and over the 9 subjects |

## 5. What every job saves

Everything of the v3 full run (`../v3/PROTOCOL_full_run.md` section 5): settings, fold definition with trial indices, git commit and SHA-256 of every code file and of the data cache, software and hardware, times, per-epoch history with a row before any update, kept epochs, largest loss, predictions of the kept and the last-epoch model, accuracy, kappa, macro-F1 and confusion matrices, kept weights with hash, firing statistics, a failure record, and SHA256SUMS at the end. In addition:

| Saved | Why |
|---|---|
| SHA-256 of the EEGNet checkpoint, of the v1 config and of the v1 fold file | Identifies the frozen block exactly |
| Fold check against the v1 fold file (seed, subjects, both trial index sets) | The block must come from an EEGNet trained on the same trials |
| Logits and metrics of the reference EEGNet on the same trials | The paired comparison can be recomputed |
| Split manifest of the fold (`manifests/<job>.csv`) and its hash | Input of the split audit. The analysis checks that it equals the manifest audited before the run |
| Array content check: number of trials shared between any two splits, by the values of the trials | A leak check on the arrays the job trains on, independent of indices and manifest |
| v1 history check: validation loss logged by the v1 run at its kept epoch, and the loss computed here | Shows that checkpoint, trials and preprocessing are those of the v1 run |

## 6. Checks

| When | Check | Pass means |
|---|---|---|
| Before the start | Split audit (`split_audit.py` of the audit skill) on all 90 folds, and every fold equal to the v1 fold. All training code committed | Exit 0 for all 90, all equal, no uncommitted code file. `run_full.sh` starts no job otherwise |
| Before the start | Code review of the new code (`/code-review high`), and a second review of the fixed code | No open correctness finding |
| Before the start | Starting loss near ln 4 = 1.386 | Within 0.1 |
| Before the start | Label-shuffle test of the whole chain on 9 folds of `frozen_rsnn64` (targets 1 to 9, repeat 0): training labels permuted, an EEGNet trained on them in the job by the pipeline's own training function (the settings of v1, with its weight-norm limits), the frozen block taken from that EEGNet, the recurrent layer trained on the same permuted labels, validation labels true. This rule replaced the first version before the new test was run: section 6.1 | Pooled last-epoch hits over 9 x 58 = 522 trials below the binomial threshold (p = 0.25, alpha 0.05: fewer than 148 of 522). Per-fold values and the number of folds with 21 or more of 58 are reported (expected by chance: 0.34 of 9). The kept-model value is reported but is not the pass rule: selection on the scoring trials can lift it (`../v3/PROTOCOL_full_run.md` section 6.1) |
| In every job | Split assertions: sizes, trial indices in ascending order, fine-tuning arrays equal to the indexed trials. Fold equal to the v1 fold. No trial shared between two splits, compared by the values of the trials (SHA-1 per trial). The v1 EEGNet gives, on this job's validation arrays, the validation loss that the v1 run logged at its kept epoch (difference below 0.0001) | The job stops if one fails |
| After the run | 90 records per arm; a job that failed and was run again is reported. Repeat 0 to 2 of `frozen_rsnn64` (27 jobs) and repeat 0 of `frozen_rnn64` (9 jobs) equal the 9-fold screen in validation accuracy, training accuracy, accuracy before fine-tuning and both kept epochs. One job per arm run a second time (target 5, repeat 5) | Identical result: the same predictions file and the same history, the time column excluded |
| After the run | Largest loss, kept epochs, firing statistics, one code version (SHA-256 of all code files), SHA256SUMS verified | Reported, whatever they are |
| After the run | `run_full.sh` writes `results/DONE` only when all 180 records exist and the closing steps worked; otherwise `results/INCOMPLETE` with the reason | `DONE` exists |

### 6.1 Outcome of the checks before the start

All checks ran on 30 November 2026, before any job of the run. Records: `results_check/` (records, histories and predictions are kept; weights are not).

| Check | Outcome | Pass |
|---|---|---|
| Split audit of all 90 folds | Exit 0 for 90 of 90, and all 90 equal the v1 folds. The audit gives two warnings on every fold, both by design (section 1, "Limit of the split"): the target is in fine-tuning training and validation, and no split is named "test" | ✅ |
| Reproduction of the screen (target 1, repeat 0, final code) | Identical: validation accuracy 0.7069, training accuracy 0.8652, accuracy before fine-tuning 0.4444, kept epochs 24 and 48. Last-epoch accuracy 0.6724. Reference EEGNet on the same trials 0.7069 | ✅ |
| Starting loss | 1.385 (training) and 1.383 (validation) before the first update; ln 4 = 1.386 | ✅ |
| v1 EEGNet on this job's data | Its validation loss here differs from the loss the v1 run logged by 2.3e-07 (pretraining) and 1.3e-07 (fine-tuning) | ✅ |
| Trials shared between two splits (by trial values) | 0 in all 8 pairs of splits | ✅ |
| Spiking layer | Before training: median firing rate 0.002, 53 % of neurons silent. After fine-tuning: median 0.372, 1.6 % silent, 12.5 % fire in more than half of the steps | Reported |
| Code review, first pass | 10 findings and 3 smaller points, all fixed. The main ones: test input from floating-point means; "above chance" started at 22 of 58 and not at 21; the split-audit gate did not stop the run; checks could pass on old or missing data | ✅ |
| Code review, second pass (on the fixed code) | 10 findings, all fixed. The main ones: the library's "exact" p-value is not exact with tied differences (replaced by full enumeration); the EEGNet of the label-shuffle check lacked the weight-norm limits of v1; the start gate now refuses uncommitted code; the run now ends with `DONE` or `INCOMPLETE` | ✅ |
| Label-shuffle test, first version | Failed. See the next table | ❌ |
| Label-shuffle test of the whole chain (the check of section 6) | 124 of 522 pooled last-epoch hits = 0.238. The rule is fewer than 148 | ✅ |

**The label-shuffle test, in the order it happened**

| Step | What was done | Result |
|---|---|---|
| 1. First version, rule as first written ("last-epoch accuracy at or below 0.362" on 3 folds) | Only the recurrent layer got permuted labels. The frozen block came from the v1 EEGNet, which was trained on the true labels. Folds 1, 3, 9 of repeat 0 | Last epoch: 11, 11 and 22 of 58. The third value is above the limit, so the check failed. Kept model: 16, 13 and 22 of 58 |
| 2. Reading of the failure | The same runs were also far BELOW chance: the model after pretraining scored 50 of 288 on target 1 (binomial P(X <= 50) = 0.001) and 105 of 288 on target 9. A leak of validation labels can only raise a score. A frozen block trained on the true labels gives features that are grouped by class; a layer trained on permuted labels then learns an arbitrary but consistent class mapping. This version therefore does not test what a label-shuffle test must test | The version was replaced. Its records stay in `results_check/shuffle_layer/` |
| 3. New rule, written into section 6 before the new version ran | Labels permuted for the whole chain: an EEGNet is trained on them in the job, the block comes from that EEGNet. 9 folds, pooled rule (fewer than 148 of 522). The first code review also showed that 21 of 58 is itself above chance, so the old limit "at or below 0.362" was off by one trial | Fixed in advance |
| 4. First run of the new version | The EEGNet of the check was trained by the training loop of v3, which does not apply the weight-norm limits of v1 (found by the second review while this run was going) | Last epoch: 14, 13, 8, 6, 15, 17, 17, 16, 18 of 58. Pooled 124 of 522 = 0.238. No fold at 21 or more. Pass. Records: `results_check/shuffle_chain_eegnet_without_max_norm/` |
| 5. Second run, as section 6 states it | The EEGNet of the check is trained by the pipeline's own function, with the v1 settings and limits | Last epoch: 11, 21, 12, 9, 16, 11, 15, 11, 18 of 58. Pooled 124 of 522 = 0.238, P(X >= 124) = 0.76. Pass. One fold (target 2) has exactly 21 of 58; by chance 0.34 folds of 9 are expected at 21 or more, and the probability of at least one is 0.30. Kept model: 8, 13, 18, 18, 15, 17, 14, 14, 18 of 58 (135 of 522 = 0.259). Records: `results_check/shuffle_chain/` |

| Limit of this check | Detail |
|---|---|
| What it can show | That training on labels without information gives chance-level accuracy on the true validation labels. So no validation label reaches the training, and the scoring is aligned |
| What it cannot show | A trial that is in two splits (the split audit and the trial content check cover that). The selection bias of the kept model (it is reported, not removed) |
| The binomial threshold is approximate here | The spread over folds is wider than a binomial spread, mostly on the low side. In step 4 the model after pretraining scored 34 of 288 on target 3, on trials that no part of the chain saw (P(X <= 34) = 2e-8), and target 4 had 6 of 58 at the last epoch. A network trained on random labels still gives similar outputs to trials of one class, with an arbitrary mapping to the classes. Trials of one fold are then not independent draws. This reading was not tested further |
| The pass rule was changed once | From 3 folds with a per-fold limit to 9 folds with a pooled limit, after the first version had failed and before the new version ran. The first version and its failure are reported above. The check was not repeated until it passed: steps 4 and 5 are the only two runs of the new version, and step 5 exists because step 4 did not train its EEGNet as section 6 states |

| Still open before the result can be used | Detail |
|---|---|
| Second run of one job per arm | Done by `run_full.sh` at the end of the run (target 5, repeat 5) |
| Shared code under both the screen and this run | The reproduction check shows that this script equals the screen. An error in the model or training code of the v1.4 pipeline, which both import, would not be seen by it. That code was reviewed earlier in the project, not again here |

## 7. Reporting rules

| Rule | Detail |
|---|---|
| All arms and folds are reported | Also low scores and failed jobs |
| Words | "Session-1 validation accuracy", never "test accuracy" |
| No "beats EEGNet" | The front end is EEGNet's. A positive difference is reported as "the recurrent layer on EEGNet's features scores higher than EEGNet's own second block on these trials", with the double selection stated |
| Selection | Kept and last-epoch values side by side |
| Sources | Dataset and software cited by their official references `[cite: dataset description; PyTorch; snnTorch; MOABB; scikit-learn; SciPy]` |
| AI use | Code and protocol written with an AI assistant, logged in `ai-use-log.md` |

## 8. Changes after the start

| Date | Change | Reason |
|---|---|---|
| 1 December 2026, during the run | The run was interrupted at 14:45 and continued at 18:24 with the same command (`run_full.sh`), the same commit and the same manifest. 12 jobs were finished. The 3 jobs that were running (`frozen_rsnn64`, targets 4, 5, 6, repeat 1) were lost during pretraining and ran again from the start. The start gate (split audit, committed code) was not run a second time, because `MANIFEST.json` existed: before the restart the hashed code files inside the repository and this file were compared with the hashes in the manifest (all equal), and the 12 finished weight files with the hashes in their records (all equal) | The laptop lost power. No protocol setting, code file or fold changed. The 3 jobs printed the same validation loss and accuracy at pretraining epoch 100 before and after the interruption |
| 1 December 2026, during the run | The check "every started job has a result" reports 0 jobs that failed once and completed later. The 3 interrupted jobs are not in that count | A job writes its failure record on an exception. A process that ends with the power writes none. The interruption is recorded here and in the journal instead |
| 1 December 2026, during the run | The seconds per epoch are not the same in all jobs of `frozen_rsnn64`. The 500 pretraining epochs took 339 to 344 s in the first 6 jobs, 754 to 778 s in the next 6 jobs (started between 14:05 and 14:19), and 342 to 400 s in the 78 jobs after the interruption. The run record gives one median per arm over all of them | The system log reports a low battery at 14:37, 8 minutes before the laptop went off. A laptop on battery from about 14:05, with the GPU limited, would give this pattern; this was not tested. The results do not depend on the pace: the second run of one job per arm is identical |
| 2 December 2026, after the run | Correction of the results text, no new training and no change of a table. `analyze_frozen.py` now writes the values of `RESULTS.md` from the unrounded numbers. One printed value changed: the kept-model accuracy of `frozen_rsnn64` from 0.629 to 0.630 (3,286 of 5,220 correct trials = 0.6295). The six tables in `results/analysis/` are byte-identical before and after | The text rounded to 3 decimals from the 4-decimal value of `summary.csv` (0.6295), which is a second rounding. Found by a separate recomputation from the 180 records |

The protocol hash in `MANIFEST.json` is the hash of this file at the start, before this section was filled. The git history shows every later change.
