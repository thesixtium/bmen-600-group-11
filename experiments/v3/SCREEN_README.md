# v3 screen: LSTM and GRU reference screen, 9 folds (session 1 only)

> A department professor named two likely causes for the low RSNN accuracy: a single recurrent layer must also extract the spatial features, and a plain recurrent layer covers only short time dependencies. Gated units (long short-term memory, LSTM, and gated recurrent unit, GRU) are the standard answer to the second cause. v3 measures them in the place of the RSNN layer, with and without a convolutional front end. The arms and rules below were fixed before any result existed.

## 0. Status

| Item | State | Your open action |
|---|---|---|
| Code | `screen_v3.py` (one arm, one fold), `run_v3.sh`, `analyze_v3.py` | None |
| Results | `[RESULT: section 4, written by analyze_v3.py]` | Read section 4 |
| Plan status | `[DEVIATION: LSTM and GRU are not in the submitted plan. Non-spiking reference models, session-1 screen]` | Needs the group's agreement before it goes into the report |

## 1. Arms

```mermaid
flowchart LR
  X[EEG trial 22 x 256] --> S{Front end?}
  S -- raw --> R[LSTM or GRU layer, 256 steps]
  S -- conv --> C[EEGNet block 1: 8 values x 64 steps]
  C --> R2[LSTM or GRU layer, 64 steps]
  R --> M[Mean or last hidden state]
  R2 --> M
  M --> D[Dense layer, 4 classes]
```

```
EEG trial 22 x 256 --raw--------------------------------> LSTM or GRU, 256 steps --+
                   --conv--> EEGNet block 1 (8 x 64) ---> LSTM or GRU, 64 steps ---+--> mean or last state --> dense, 4 classes
```

| Arm | Input of the recurrent layer | Unit | Hidden units | Readout | Trainable parameters | Compared with |
|---|---|---|---|---|---|---|
| `raw_lstm6` | 22 channels, 256 steps | LSTM | 6 | Mean over time | 748 | `base17` (752 parameters) |
| `raw_gru7` | 22 channels, 256 steps | GRU | 7 | Mean | 683 | `base17` |
| `raw_lstm17`, `raw_gru17` | 22 channels, 256 steps | LSTM, GRU | 17 | Mean | 2,860 and 2,163 | `base17` (17 neurons) |
| `raw_lstm64`, `raw_gru64` | 22 channels, 256 steps | LSTM, GRU | 64 | Mean | 22,788 and 17,156 | `base17`, `wide256` |
| `raw_lstm64_last` | 22 channels, 256 steps | LSTM | 64 | Last step | 22,788 | `raw_lstm64` |
| `conv_lstm17`, `conv_gru17` | 8 values, 64 steps | LSTM, GRU | 17 | Mean | 2,236 and 1,777 | `conv_rsnn17`, `conv_rnn17` |
| `conv_lstm64`, `conv_gru64` | 8 values, 64 steps | LSTM, GRU | 64 | Mean | 19,532 and 14,796 | `conv_rsnn64`, `conv_rnn64`, EEGNet |
| `conv_lstm64_last` | 8 values, 64 steps | LSTM | 64 | Last step | 19,532 | `conv_lstm64` |

### 1.1 Spiking counterparts: spiking LSTM and spiking GRU

A trained LSTM or GRU cannot be converted to a spiking network with the pipeline's conversion: the gates multiply two signals, and a rate-coded neuron only adds its inputs. The spiking counterparts are trained directly, with surrogate gradients, as the RSNN is.

| Arm | Input | Unit | Hidden units | Runs per fold |
|---|---|---|---|---|
| `raw_slstm17`, `raw_slstm64` | 22 channels, 256 steps | Spiking LSTM (`SLSTM` of snnTorch) | 17, 64 | 1 (and a second run of 3 folds for the noise) |
| `raw_sgru17`, `raw_sgru64` | 22 channels, 256 steps | Spiking GRU (written for this screen, not a library model) | 17, 64 | 1 (and a second run of 3 folds) |
| `conv_slstm17`, `conv_slstm64` | 8 values, 64 steps | Spiking LSTM | 17, 64 | 2 |
| `conv_sgru17`, `conv_sgru64` | 8 values, 64 steps | Spiking GRU | 17, 64 | 2 |

| Property | Value |
|---|---|
| What spikes | The hidden state is the membrane potential. The layer emits a spike when it is above the threshold. The dense layer reads the mean spike rate over the trial, as for the RSNN |
| What does not spike | The gates and the recurrence use the analog membrane potential, as in `SLSTM`. Only the output of the layer is spikes. These are hybrid models, less strictly spiking than the RSNN, whose recurrence carries spikes |
| Reset | None after a spike |
| Threshold | One learned value per layer, started at 0.05. With a fixed 0.5 all neurons of the spiking LSTM and of every front-end arm were silent before training. Chosen from firing rates on unlabelled pretraining trials, before any accuracy existed |
| Surrogate gradient | Fast sigmoid, slope 25, as the RSNN |
| Saved in addition | Firing statistics before training and after fine-tuning, gradient norms before training, the learned threshold |

## 2. Settings (the same as the recurrent arms of v2.x)

| Setting | Value |
|---|---|
| Folds | Repeat 0 of each of the 9 target subjects. Every job is run twice (`results/`, `results_repeat/`) to measure the run-to-run noise |
| Split | 5 pretraining and 3 validation subjects, target's session 1 split 80 / 20 (main pipeline) |
| Score | Accuracy on the target's 20 % split (58 trials). Session 2 is never loaded |
| Training | 500 + 100 epochs, Adam 0.001, batch 64, dropout 0.25 and 0.5, gradient clipping 1.0, lowest validation loss kept |
| Readout | Mean of the hidden state over time, as the RSNN reads its mean spike rate. Two arms use the last step |
| Determinism | Deterministic GPU algorithms requested. The two runs of each job show if it worked |
| Run record | Start and end time, seconds per phase, loss and accuracy per epoch (with a row before any update), kept epoch, environment, kept weights, log |

## 3. Rules fixed before any result

| Question | Comparison (20 % split, 9 subjects, mean of the two runs) | Rule |
|---|---|---|
| Does a gated unit beat the RSNN on raw EEG? | `raw_*` arms against `base17` (0.420) | Better for at least 7 of 9 subjects and mean gain at least 0.04 (the noise of a 9-fold mean in v2.x) |
| Does a gated unit beat the spiking layer behind the front end? | `conv_lstm64`, `conv_gru64` against `conv_rsnn64` (0.534). `conv_*17` against `conv_rsnn17` (0.527) | The same rule |
| Does the last-step readout differ from the mean? | `*_lstm64_last` against `*_lstm64` | 7 of 9 either way |
| Does making the gated unit spike cost accuracy? | `*_slstm*` against `*_lstm*`, `*_sgru*` against `*_gru*`, same input and size | 7 of 9 either way and a mean difference of at least 0.04 |
| Does a spiking gated unit beat the RSNN layer? | `raw_s*17` against `base17`. `conv_s*17` against `conv_rsnn17`. `conv_s*64` against `conv_rsnn64` | Better for at least 7 of 9 subjects and mean gain at least 0.04 |
| Reference only | EEGNet 0.623 on the same folds | Not a rule |

Reading of the outcomes, written in advance:

| Outcome | Meaning |
|---|---|
| Gated units win on raw EEG | Long time dependencies matter and the plain recurrent layer misses them |
| Gated units win only behind the front end | Spatial extraction must come first. Then longer memory helps |
| Gated units do not win anywhere | With this readout and training, the kind of recurrent unit is not the limit. The front end is |

All references were trained with the same 100 fine-tuning epochs, which undertrains recurrent models at batch 64 (v2.2d). The comparison is like for like, but the absolute values are low for all of them.

## 4. Results

Session-1 screen, accuracy on the target's 20 % split, mean of 9 folds and of the two runs of each job. All arms complete.

| Arm | Trainable parameters | Before fine-tuning (288 trials) | After, training split | After, 20 % split | Kept epoch, pretraining / fine-tuning (median) | Largest loss |
|---|---|---|---|---|---|---|
| `raw_lstm6` | 748 | 0.306 | 0.435 | **0.391** | 29 / 95 | 2.27 |
| `raw_gru7` | 683 | 0.284 | 0.430 | **0.425** | 19 / 92 | 2.57 |
| `raw_lstm17` | 2,860 | 0.321 | 0.492 | **0.420** | 11 / 66 | 3.44 |
| `raw_gru17` | 2,163 | 0.310 | 0.524 | **0.421** | 14 / 89 | 4.4 |
| `raw_lstm64` | 22,788 | 0.307 | 0.533 | **0.460** | 14 / 19 | 10.92 |
| `raw_gru64` | 17,156 | 0.329 | 0.554 | **0.510** | 13 / 31 | 12.2 |
| `raw_lstm64_last` | 22,788 | 0.254 | 0.370 | **0.310** | 6 / 7 | 7.47 |
| `conv_lstm17` | 2,236 | 0.356 | 0.515 | **0.521** | 15 / 90 | 4.02 |
| `conv_gru17` | 1,777 | 0.360 | 0.536 | **0.525** | 26 / 56 | 3.5 |
| `conv_lstm64` | 19,532 | 0.362 | 0.529 | **0.508** | 16 / 94 | 5.44 |
| `conv_gru64` | 14,796 | 0.351 | 0.507 | **0.498** | 15 / 42 | 4.79 |
| `conv_lstm64_last` | 19,532 | 0.306 | 0.473 | **0.427** | 13 / 60 | 3.83 |
| `raw_slstm17` | 2,861 | 0.317 | 0.526 | **0.529** | 217 / 100 | 2.43 |
| `raw_sgru17` | 2,164 | 0.301 | 0.523 | **0.464** | 18 / 91 | 4.76 |
| `raw_slstm64` | 22,789 | 0.336 | 0.573 | **0.519** | 80 / 100 | 3.24 |
| `raw_sgru64` | 17,157 | 0.310 | 0.594 | **0.502** | 8 / 85 | 10.77 |
| `conv_slstm17` | 2,237 | 0.390 | 0.509 | **0.508** | 28 / 94 | 3.36 |
| `conv_sgru17` | 1,778 | 0.355 | 0.526 | **0.498** | 26 / 92 | 3.54 |
| `conv_slstm64` | 19,533 | 0.363 | 0.502 | **0.511** | 14 / 89 | 5.29 |
| `conv_sgru64` | 14,797 | 0.353 | 0.490 | **0.492** | 15 / 58 | 4.24 |

| Reference (v2.x screens, same folds, split and training) | 20 % split |
|---|---|
| RSNN, 17 LIF neurons, raw EEG (`base17`) | 0.420 |
| RSNN, 256 LIF neurons, raw EEG (`wide256`) | 0.423 |
| Front end + 17 LIF neurons (`conv_rsnn17`) | 0.527 |
| Front end + 64 LIF neurons (`conv_rsnn64`) | 0.534 |
| Front end + 64 ELU units (`conv_rnn64`) | 0.449 |
| EEGNet (`EEGNet (reference)`) | 0.623 |

| Question | Arm | Against | Arm | Reference | Difference | Subjects | Rule met |
|---|---|---|---|---|---|---|---|
| gated unit against the RSNN on raw EEG | `raw_lstm6` | `base17` | 0.391 | 0.420 | -0.029 | 4 better, 5 worse | ❌ no |
| gated unit against the RSNN on raw EEG | `raw_gru7` | `base17` | 0.425 | 0.420 | +0.006 | 6 better, 3 worse | ❌ no |
| gated unit against the RSNN on raw EEG | `raw_lstm17` | `base17` | 0.420 | 0.420 | -0.000 | 4 better, 5 worse | ❌ no |
| gated unit against the RSNN on raw EEG | `raw_gru17` | `base17` | 0.421 | 0.420 | +0.002 | 5 better, 4 worse | ❌ no |
| gated unit against the RSNN on raw EEG | `raw_lstm64` | `base17` | 0.460 | 0.420 | +0.040 | 6 better, 3 worse | ❌ no |
| gated unit against the RSNN on raw EEG | `raw_gru64` | `base17` | 0.510 | 0.420 | +0.090 | 9 better, 0 worse | ✅ yes |
| gated unit against the RSNN on raw EEG | `raw_slstm17` | `base17` | 0.529 | 0.420 | +0.109 | 8 better, 1 worse | ✅ yes |
| gated unit against the RSNN on raw EEG | `raw_sgru17` | `base17` | 0.464 | 0.420 | +0.044 | 7 better, 2 worse | ✅ yes |
| gated unit against the RSNN on raw EEG | `raw_slstm64` | `base17` | 0.519 | 0.420 | +0.100 | 8 better, 1 worse | ✅ yes |
| gated unit against the RSNN on raw EEG | `raw_sgru64` | `base17` | 0.502 | 0.420 | +0.082 | 9 better, 0 worse | ✅ yes |
| gated unit against the spiking layer behind the front end | `conv_lstm17` | `conv_rsnn17` | 0.521 | 0.527 | -0.006 | 5 better, 4 worse | ❌ no |
| gated unit against the spiking layer behind the front end | `conv_gru17` | `conv_rsnn17` | 0.525 | 0.527 | -0.002 | 4 better, 5 worse | ❌ no |
| gated unit against the spiking layer behind the front end | `conv_lstm64` | `conv_rsnn64` | 0.508 | 0.534 | -0.026 | 3 better, 6 worse | ❌ no |
| gated unit against the spiking layer behind the front end | `conv_gru64` | `conv_rsnn64` | 0.498 | 0.534 | -0.035 | 3 better, 6 worse | ❌ no |
| gated unit against the plain ELU unit behind the front end | `conv_lstm64` | `conv_rnn64` | 0.508 | 0.449 | +0.058 | 6 better, 3 worse | ❌ no |
| gated unit against the plain ELU unit behind the front end | `conv_gru64` | `conv_rnn64` | 0.498 | 0.449 | +0.049 | 4 better, 5 worse | ❌ no |
| against EEGNet (reference only) | `conv_lstm64` | `EEGNet (reference)` | 0.508 | 0.623 | -0.115 | 1 better, 8 worse | ❌ no |
| against EEGNet (reference only) | `conv_gru64` | `EEGNet (reference)` | 0.498 | 0.623 | -0.125 | 1 better, 8 worse | ❌ no |
| against EEGNet (reference only) | `raw_lstm64` | `EEGNet (reference)` | 0.460 | 0.623 | -0.163 | 0 better, 9 worse | ❌ no |
| last-step readout against the mean | `raw_lstm64_last` | `raw_lstm64` | 0.310 | 0.460 | -0.149 | 2 better, 7 worse | ✅ yes |
| last-step readout against the mean | `conv_lstm64_last` | `conv_lstm64` | 0.427 | 0.508 | -0.080 | 2 better, 7 worse | ✅ yes |
| spiking gated unit against its non-spiking unit | `raw_slstm17` | `raw_lstm17` | 0.529 | 0.420 | +0.109 | 7 better, 0 worse | ✅ yes |
| spiking gated unit against its non-spiking unit | `raw_sgru17` | `raw_gru17` | 0.464 | 0.421 | +0.042 | 6 better, 1 worse | ❌ no |
| spiking gated unit against its non-spiking unit | `raw_slstm64` | `raw_lstm64` | 0.519 | 0.460 | +0.059 | 6 better, 3 worse | ❌ no |
| spiking gated unit against its non-spiking unit | `raw_sgru64` | `raw_gru64` | 0.502 | 0.510 | -0.008 | 4 better, 5 worse | ❌ no |
| spiking gated unit against its non-spiking unit | `conv_slstm17` | `conv_lstm17` | 0.508 | 0.521 | -0.013 | 3 better, 5 worse | ❌ no |
| spiking gated unit against its non-spiking unit | `conv_sgru17` | `conv_gru17` | 0.498 | 0.525 | -0.027 | 4 better, 3 worse | ❌ no |
| spiking gated unit against its non-spiking unit | `conv_slstm64` | `conv_lstm64` | 0.511 | 0.508 | +0.004 | 4 better, 4 worse | ❌ no |
| spiking gated unit against its non-spiking unit | `conv_sgru64` | `conv_gru64` | 0.492 | 0.498 | -0.006 | 5 better, 2 worse | ❌ no |
| spiking gated unit against the RSNN layer | `raw_slstm17` | `base17` | 0.529 | 0.420 | +0.109 | 8 better, 1 worse | ✅ yes |
| spiking gated unit against the RSNN layer | `raw_sgru17` | `base17` | 0.464 | 0.420 | +0.044 | 7 better, 2 worse | ✅ yes |
| spiking gated unit against the RSNN layer | `conv_slstm17` | `conv_rsnn17` | 0.508 | 0.527 | -0.019 | 4 better, 5 worse | ❌ no |
| spiking gated unit against the RSNN layer | `conv_sgru17` | `conv_rsnn17` | 0.498 | 0.527 | -0.029 | 4 better, 5 worse | ❌ no |
| spiking gated unit against the RSNN layer | `conv_slstm64` | `conv_rsnn64` | 0.511 | 0.534 | -0.022 | 4 better, 5 worse | ❌ no |
| spiking gated unit against the RSNN layer | `conv_sgru64` | `conv_rsnn64` | 0.492 | 0.534 | -0.041 | 2 better, 7 worse | ❌ no |

| Spiking arm | Median rate before training | Silent before | Median rate after fine-tuning | Silent after | Above rate 0.5 after | Learned threshold |
|---|---|---|---|---|---|---|
| `raw_slstm17` | 0.305 | 2% | 0.064 | 6% | 0% | 0.301 |
| `raw_sgru17` | 0.431 | 0% | 0.253 | 0% | 12% | 0.153 |
| `raw_slstm64` | 0.176 | 4% | 0.062 | 8% | 0% | 0.249 |
| `raw_sgru64` | 0.396 | 0% | 0.277 | 0% | 7% | 0.135 |
| `conv_slstm17` | 0.017 | 55% | 0.095 | 4% | 4% | 0.194 |
| `conv_sgru17` | 0.332 | 40% | 0.198 | 4% | 11% | 0.177 |
| `conv_slstm64` | 0.0 | 84% | 0.085 | 6% | 4% | 0.173 |
| `conv_sgru64` | 0.008 | 51% | 0.174 | 9% | 9% | 0.119 |

Repeatability: 156 jobs were run twice. 0 differ, by up to 0 of 58 trials. The largest change of a 9-fold mean between the two runs is 0.000.

Run record: 336 jobs, 53.7 hours summed, from 2026-11-24T19:17:17 to 2026-11-25T13:20:42. Per arm: `results/run_record.csv`. Loss and accuracy per epoch: `results/histories/`. Kept weights: `results/weights/` (not in git).
