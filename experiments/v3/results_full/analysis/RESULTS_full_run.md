# Results of the v3 full run

> Session-1 validation accuracy (58 trials per fold), subject as the unit. All 720 jobs are done. Protocol: `PROTOCOL_full_run.md`. No session-2 trial was used.

## 1. Coverage

| Arm | Jobs done of 90 | Subjects with all 10 repeats | Failed |
|---|---|---|---|
| `raw_lstm64` | 90 | 9 of 9 | 0 |
| `raw_gru64` | 90 | 9 of 9 | 0 |
| `conv_lstm64` | 90 | 9 of 9 | 0 |
| `conv_gru64` | 90 | 9 of 9 | 0 |
| `raw_slstm64` | 90 | 9 of 9 | 0 |
| `raw_sgru64` | 90 | 9 of 9 | 0 |
| `conv_slstm64` | 90 | 9 of 9 | 0 |
| `conv_sgru64` | 90 | 9 of 9 | 0 |

## 2. Accuracy per arm (mean ± SD over subjects)

| Arm | Parameters | Kept model (primary, optimistic) | Last-epoch model (no selection) | Kappa | Macro-F1 | Before fine-tuning (288 trials) |
|---|---|---|---|---|---|---|
| `raw_lstm64` (9 subjects, 90 jobs) | 22,788 | 0.474 ± 0.140 | 0.429 ± 0.131 | 0.300 ± 0.186 | 0.443 ± 0.150 | 0.309 ± 0.070 |
| `raw_gru64` (9 subjects, 90 jobs) | 17,156 | 0.489 ± 0.144 | 0.460 ± 0.144 | 0.319 ± 0.192 | 0.462 ± 0.150 | 0.330 ± 0.075 |
| `conv_lstm64` (9 subjects, 90 jobs) | 19,532 | 0.550 ± 0.169 | 0.517 ± 0.163 | 0.400 ± 0.226 | 0.518 ± 0.188 | 0.374 ± 0.112 |
| `conv_gru64` (9 subjects, 90 jobs) | 14,796 | 0.532 ± 0.186 | 0.498 ± 0.172 | 0.376 ± 0.249 | 0.492 ± 0.210 | 0.387 ± 0.121 |
| `raw_slstm64` (9 subjects, 90 jobs) | 22,789 | 0.503 ± 0.166 | 0.500 ± 0.167 | 0.338 ± 0.221 | 0.482 ± 0.163 | 0.345 ± 0.114 |
| `raw_sgru64` (9 subjects, 90 jobs) | 17,157 | 0.506 ± 0.152 | 0.476 ± 0.147 | 0.342 ± 0.203 | 0.486 ± 0.159 | 0.338 ± 0.081 |
| `conv_slstm64` (9 subjects, 90 jobs) | 19,533 | 0.505 ± 0.165 | 0.484 ± 0.169 | 0.340 ± 0.220 | 0.467 ± 0.177 | 0.380 ± 0.115 |
| `conv_sgru64` (9 subjects, 90 jobs) | 14,797 | 0.531 ± 0.179 | 0.496 ± 0.169 | 0.374 ± 0.239 | 0.489 ± 0.197 | 0.379 ± 0.117 |

## 3. Planned comparisons (exact two-sided Wilcoxon on subject differences, Holm over 6)

| Question | First − second | Outcome | Mean difference | Median difference (95 % CI) | Subjects higher: first / second | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|
| spiking form of the LSTM on raw EEG | `raw_slstm64` − `raw_lstm64` | accuracy kept | +0.029 | +0.033 (-0.022 to +0.095) | 6 / 3 | 0.09766 | 0.39064 |
| spiking form of the LSTM on raw EEG | `raw_slstm64` − `raw_lstm64` | accuracy last epoch | +0.071 | +0.074 (+0.019 to +0.135) | 8 / 1 | 0.01172 | 0.0586 |
| spiking form of the GRU on raw EEG | `raw_sgru64` − `raw_gru64` | accuracy kept | +0.017 | +0.009 (-0.007 to +0.064) | 6 / 3 | 0.25 | 0.5 |
| spiking form of the GRU on raw EEG | `raw_sgru64` − `raw_gru64` | accuracy last epoch | +0.016 | +0.005 (-0.010 to +0.062) | 6 / 3 | 0.35938 | 0.81248 |
| spiking form of the LSTM behind the front end | `conv_slstm64` − `conv_lstm64` | accuracy kept | -0.046 | -0.022 (-0.131 to +0.000) | 0 / 7 | 0.01562 | 0.0781 |
| spiking form of the LSTM behind the front end | `conv_slstm64` − `conv_lstm64` | accuracy last epoch | -0.033 | -0.022 (-0.126 to +0.015) | 3 / 6 | 0.20312 | 0.81248 |
| spiking form of the GRU behind the front end | `conv_sgru64` − `conv_gru64` | accuracy kept | -0.002 | -0.005 (-0.024 to +0.021) | 4 / 5 | 0.73438 | 0.73438 |
| spiking form of the GRU behind the front end | `conv_sgru64` − `conv_gru64` | accuracy last epoch | -0.002 | -0.009 (-0.021 to +0.017) | 4 / 5 | 0.82031 | 0.82031 |
| front end for the LSTM | `conv_lstm64` − `raw_lstm64` | accuracy kept | +0.076 | +0.072 (+0.036 to +0.121) | 9 / 0 | 0.00391 | 0.02346 |
| front end for the LSTM | `conv_lstm64` − `raw_lstm64` | accuracy last epoch | +0.088 | +0.083 (+0.041 to +0.126) | 9 / 0 | 0.00391 | 0.02346 |
| front end for the GRU | `conv_gru64` − `raw_gru64` | accuracy kept | +0.043 | +0.045 (-0.035 to +0.147) | 6 / 3 | 0.09766 | 0.39064 |
| front end for the GRU | `conv_gru64` − `raw_gru64` | accuracy last epoch | +0.038 | +0.014 (-0.009 to +0.140) | 5 / 4 | 0.20312 | 0.81248 |

The smallest possible exact p-value with 9 subjects is 0.0039 (0.023 after Holm over 6). A non-significant result is not evidence of no difference.

## 4. Checks

| Check | Arm | Result | Pass |
|---|---|---|---|
| repeat 0 equals the screen result | raw_lstm64 | 9 equal, 0 different | ✅ |
| no non-finite loss | raw_lstm64 | 0 of 90 jobs | ✅ |
| identical code in every job (SHA-256 of all code files), no uncommitted code | raw_lstm64 | 1 code version(s); 0 jobs with uncommitted code; git commits recorded: develop | ✅ |
| repeat 0 equals the screen result | raw_gru64 | 9 equal, 0 different | ✅ |
| no non-finite loss | raw_gru64 | 0 of 90 jobs | ✅ |
| identical code in every job (SHA-256 of all code files), no uncommitted code | raw_gru64 | 1 code version(s); 0 jobs with uncommitted code; git commits recorded: develop | ✅ |
| repeat 0 equals the screen result | conv_lstm64 | 9 equal, 0 different | ✅ |
| no non-finite loss | conv_lstm64 | 0 of 90 jobs | ✅ |
| identical code in every job (SHA-256 of all code files), no uncommitted code | conv_lstm64 | 1 code version(s); 0 jobs with uncommitted code; git commits recorded: develop | ✅ |
| repeat 0 equals the screen result | conv_gru64 | 9 equal, 0 different | ✅ |
| no non-finite loss | conv_gru64 | 0 of 90 jobs | ✅ |
| identical code in every job (SHA-256 of all code files), no uncommitted code | conv_gru64 | 1 code version(s); 0 jobs with uncommitted code; git commits recorded: develop | ✅ |
| repeat 0 equals the screen result | raw_slstm64 | 9 equal, 0 different | ✅ |
| no non-finite loss | raw_slstm64 | 0 of 90 jobs | ✅ |
| identical code in every job (SHA-256 of all code files), no uncommitted code | raw_slstm64 | 1 code version(s); 0 jobs with uncommitted code; git commits recorded: develop | ✅ |
| spiking layer neither silent nor saturated after fine-tuning | raw_slstm64 | median rate 0.057, silent 10.4%, above 0.5 0.0% | ✅ |
| repeat 0 equals the screen result | raw_sgru64 | 9 equal, 0 different | ✅ |
| no non-finite loss | raw_sgru64 | 0 of 90 jobs | ✅ |
| identical code in every job (SHA-256 of all code files), no uncommitted code | raw_sgru64 | 1 code version(s); 0 jobs with uncommitted code; git commits recorded: develop | ✅ |
| spiking layer neither silent nor saturated after fine-tuning | raw_sgru64 | median rate 0.270, silent 0.1%, above 0.5 6.9% | ✅ |
| repeat 0 equals the screen result | conv_slstm64 | 9 equal, 0 different | ✅ |
| no non-finite loss | conv_slstm64 | 0 of 90 jobs | ✅ |
| identical code in every job (SHA-256 of all code files), no uncommitted code | conv_slstm64 | 1 code version(s); 0 jobs with uncommitted code; git commits recorded: develop | ✅ |
| spiking layer neither silent nor saturated after fine-tuning | conv_slstm64 | median rate 0.072, silent 7.0%, above 0.5 1.8% | ✅ |
| repeat 0 equals the screen result | conv_sgru64 | 9 equal, 0 different | ✅ |
| no non-finite loss | conv_sgru64 | 0 of 90 jobs | ✅ |
| identical code in every job (SHA-256 of all code files), no uncommitted code | conv_sgru64 | 1 code version(s); 0 jobs with uncommitted code; git commits recorded: develop | ✅ |
| spiking layer neither silent nor saturated after fine-tuning | conv_sgru64 | median rate 0.185, silent 7.5%, above 0.5 8.1% | ✅ |
| identical code across all arms | all | 1 code version(s) | ✅ |
| no failed job | all | 0 failed:  | ✅ |
| result files unchanged since SHA256SUMS was written | all | 0 files differ or are missing | ✅ |

## 5. Run record

| Arm | Jobs | Median minutes per job | Hours in total | First start | Last finish | Median kept epoch, pretraining / fine-tuning |
|---|---|---|---|---|---|---|
| `raw_lstm64` | 90 | 1.83 | 2.72 | 2026-11-27T18:48:22-06:00 | 2026-11-27T19:46:03-06:00 | 15 / 45 |
| `raw_gru64` | 90 | 1.71 | 2.53 | 2026-11-27T19:45:41-06:00 | 2026-11-27T20:38:56-06:00 | 24.5 / 29.5 |
| `conv_lstm64` | 90 | 2.31 | 3.45 | 2026-11-27T16:29:57-06:00 | 2026-11-27T17:41:20-06:00 | 30.5 / 82.5 |
| `conv_gru64` | 90 | 2.24 | 3.33 | 2026-11-27T17:39:41-06:00 | 2026-11-27T18:50:26-06:00 | 24.5 / 68.5 |
| `raw_slstm64` | 90 | 44.42 | 114.17 | 2026-11-28T08:53:30-06:00 | 2026-11-29T23:03:09-06:00 | 126.5 / 98 |
| `raw_sgru64` | 90 | 37.76 | 56.7 | 2026-11-29T22:57:26-06:00 | 2026-11-30T17:58:58-06:00 | 36 / 34 |
| `conv_slstm64` | 90 | 13.74 | 20.15 | 2026-11-27T20:37:34-06:00 | 2026-11-28T03:24:16-06:00 | 38 / 90.5 |
| `conv_sgru64` | 90 | 11.01 | 16.49 | 2026-11-28T03:22:18-06:00 | 2026-11-28T08:56:01-06:00 | 24 / 75.5 |

Per subject: `analysis/per_subject.csv`. Per job: `<job>.json`, `histories/`, `predictions/`.
