# Results of the v2.2b full run

> Session-1 validation accuracy (58 trials per fold), subject as the unit. All 180 jobs are done. Protocol: `PROTOCOL.md`. No session-2 trial was used. The frozen block is EEGNet's own: no result here shows a recurrent network that beats EEGNet.

## 1. Accuracy (mean ± SD over subjects)

| Arm | Jobs | Parameters | Kept model (selected twice) | Last-epoch model | EEGNet reference, same trials | Kappa (kept) | Before fine-tuning (288 trials) |
|---|---|---|---|---|---|---|---|
| `frozen_rsnn64` | 90 | 4,932 | 0.630 ± 0.176 | 0.608 ± 0.165 | 0.631 ± 0.151 | 0.506 ± 0.235 | 0.367 ± 0.095 |
| `frozen_rnn64` | 90 | 4,932 | 0.634 ± 0.166 | 0.607 ± 0.168 | 0.631 ± 0.151 | 0.512 ± 0.221 | 0.371 ± 0.096 |

## 2. Planned comparisons (exact two-sided Wilcoxon, Holm over 2 per outcome)

| Question | First | Second | Mean difference | Median difference (95 % CI) | Higher: first / second / equal | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|
| recurrent spiking layer on EEGNet features against EEGNet | frozen_rsnn64 (kept) | EEGNet reference (kept) | -0.001 | +0.002 (-0.036 to +0.021) | 5 / 4 / 0 | 1.0 | 1.0 |
| recurrent spiking layer on EEGNet features against EEGNet | frozen_rsnn64 (last_epoch) | EEGNet reference (kept) | -0.022 | -0.026 (-0.045 to -0.005) | 1 / 8 / 0 | 0.04297 | 0.08594 |
| spiking against non-spiking recurrent layer | frozen_rsnn64 (kept) | frozen_rnn64 (kept) | -0.004 | +0.000 (-0.024 to +0.007) | 4 / 4 / 1 | 0.74219 | 1.0 |
| spiking against non-spiking recurrent layer | frozen_rsnn64 (last_epoch) | frozen_rnn64 (last_epoch) | +0.002 | +0.009 (-0.019 to +0.017) | 6 / 3 / 0 | 0.82031 | 0.82031 |

The smallest possible exact p-value with 9 subjects is 0.0039 (0.0078 after Holm over 2). A non-significant result cannot show equivalence. Subjects with an equal value on both sides are left out of the signed-rank test (the usual rule), which makes the smallest possible p-value larger. The p-value comes from all sign assignments of the ranked differences, with mean ranks for ties, so it is exact also with ties.

## 3. Checks

| Check | Arm | Result | Pass |
|---|---|---|---|
| split audit of every fold before the run (exit 0) and fold equal to v1 | all | 90 of 90 | ✅ |
| equals the 9-fold screen (3 accuracies and both kept epochs) on every fold the screen ran | frozen_rsnn64 | 27 equal, 0 different, 0 without a screen record, of 27 due | ✅ |
| no non-finite loss | frozen_rsnn64 | 0 of 90; largest loss of any epoch 4.022 | ✅ |
| fold equal to the fold of the EEGNet checkpoint | frozen_rsnn64 | 90 of 90 | ✅ |
| the v1 EEGNet gives its logged validation loss on the job's data (difference below 0.0001) | frozen_rsnn64 | 90 of 90 checked, largest difference 3.2e-07 | ✅ |
| no trial shared between two splits, compared by trial values | frozen_rsnn64 | 90 of 90 | ✅ |
| split manifest of the job equals the manifest that was audited before the run | frozen_rsnn64 | 90 of 90 | ✅ |
| identical training code (SHA-256 of all code files), all of it committed | frozen_rsnn64 | 1 code version(s), 0 jobs with uncommitted code | ✅ |
| spiking layer neither silent nor saturated after fine-tuning | frozen_rsnn64 | median rate 0.311, silent 2.2%, above 0.5 11.2% | ✅ |
| second run of frozen_rsnn64_s5_r5 is identical | frozen_rsnn64 | predictions file identical, history identical | ✅ |
| equals the 9-fold screen (3 accuracies and both kept epochs) on every fold the screen ran | frozen_rnn64 | 9 equal, 0 different, 0 without a screen record, of 9 due | ✅ |
| no non-finite loss | frozen_rnn64 | 0 of 90; largest loss of any epoch 94.853 | ✅ |
| fold equal to the fold of the EEGNet checkpoint | frozen_rnn64 | 90 of 90 | ✅ |
| the v1 EEGNet gives its logged validation loss on the job's data (difference below 0.0001) | frozen_rnn64 | 90 of 90 checked, largest difference 3.2e-07 | ✅ |
| no trial shared between two splits, compared by trial values | frozen_rnn64 | 90 of 90 | ✅ |
| split manifest of the job equals the manifest that was audited before the run | frozen_rnn64 | 90 of 90 | ✅ |
| identical training code (SHA-256 of all code files), all of it committed | frozen_rnn64 | 1 code version(s), 0 jobs with uncommitted code | ✅ |
| second run of frozen_rnn64_s5_r5 is identical | frozen_rnn64 | predictions file identical, history identical | ✅ |
| identical code across both arms | all | 1 code version(s) | ✅ |
| every started job has a result | all | 0 failed without a result; 0 failed once and completed on a later pass | ✅ |
| result files unchanged since SHA256SUMS was written | all | 731 files listed, 0 changed, 0 not present here | ✅ |

## 4. Run record

| Arm | Jobs | Median minutes per job | Hours in total | First start | Last finish | Median kept epoch, pretraining / fine-tuning |
|---|---|---|---|---|---|---|
| `frozen_rsnn64` | 90 | 6.65 | 10.59 | 2026-12-01T13:52:00-06:00 | 2026-12-01T21:17:11-06:00 | 8 / 64 |
| `frozen_rnn64` | 90 | 4.81 | 7.21 | 2026-12-01T21:17:04-06:00 | 2026-12-01T23:43:15-06:00 | 6.5 / 40.5 |
