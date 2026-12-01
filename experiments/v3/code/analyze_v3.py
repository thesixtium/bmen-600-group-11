"""Summary of the v3 screen (LSTM and GRU references). Works on partial results.

Reads results/ and results_repeat/ (the two runs of every job; a fold counts with the mean of its runs) and the
v2.x references from ../v2.x/results/per_subject_ft_val.csv. Rules: README.md section 3.
Writes results/summary.csv, comparisons.csv, per_subject_ft_val.csv, repeatability.csv, run_record.csv and replaces
section 4 of README.md.
"""
import csv
import json
from pathlib import Path
from statistics import mean, median

V3 = Path(__file__).resolve().parents[1]  # experiments/v3/
ARMS = ["raw_lstm6", "raw_gru7", "raw_lstm17", "raw_gru17", "raw_lstm64", "raw_gru64", "raw_lstm64_last",
        "conv_lstm17", "conv_gru17", "conv_lstm64", "conv_gru64", "conv_lstm64_last",
        "raw_slstm17", "raw_sgru17", "raw_slstm64", "raw_sgru64", "conv_slstm17", "conv_sgru17", "conv_slstm64", "conv_sgru64"]
KEYS = ("pre_pre_train", "pre_target_s1", "ft_ft_train", "ft_ft_val")
ref_rows = {r["arm"]: r for r in csv.DictReader(open(V3.parent / "v2.x" / "results" / "per_subject_ft_val.csv"))}
REF = {a: {t: float(r[f"s{t}"]) for t in range(1, 10) if r[f"s{t}"] != ""} for a, r in ref_rows.items()}

data, rep, record = {}, [], []
for arm in ARMS:
    d, runs_all = {}, []
    for t in range(1, 10):
        runs = [json.loads(p.read_text()) for p in (V3 / "results" / f"{arm}_s{t}_r0.json", V3 / "results_repeat" / f"{arm}_s{t}_r0.json") if p.exists()]
        if not runs:
            continue
        runs_all += runs
        d[t] = dict(runs[0], n_runs=len(runs), **{k: mean(r[k] for r in runs) for k in KEYS})
        if len(runs) == 2:
            rep.append({"arm": arm, "target": t, "first_run": round(runs[0]["ft_ft_val"], 3), "second_run": round(runs[1]["ft_ft_val"], 3),
                        "difference_trials": round((runs[1]["ft_ft_val"] - runs[0]["ft_ft_val"]) * 58)})
    if d:
        data[arm] = d
        record.append({"arm": arm, "jobs": len(runs_all), "median_minutes_per_job": round(median(r["seconds"] for r in runs_all) / 60, 2),
                       "hours_total": round(sum(r["seconds"] for r in runs_all) / 3600, 2),
                       "median_pretrain_seconds": round(median(r["pretrain_seconds"] for r in runs_all)),
                       "median_finetune_seconds": round(median(r["finetune_seconds"] for r in runs_all), 1),
                       "first_start": min(r["started"] for r in runs_all), "last_finish": max(r["finished"] for r in runs_all)})

summary = []
for arm, d in data.items():
    one = next(iter(d.values()))
    summary.append({"arm": arm, "folds": len(d), "runs_per_fold": max(v["n_runs"] for v in d.values()), "trainable_params": one["trainable_params"],
                    **{k: round(mean(v[k] for v in d.values()), 3) for k in KEYS},
                    "median_pretrain_best_epoch": median(v["pretrain_best_epoch"] for v in d.values()),
                    "median_finetune_best_epoch": median(v["finetune_best_epoch"] for v in d.values()),
                    "largest_loss": round(max(v["max_loss"] for v in d.values()), 2)})


def compare(a, b, question, gain=0.04):
    xa = {t: v["ft_ft_val"] for t, v in data.get(a, {}).items()}
    xb = {t: v["ft_ft_val"] for t, v in data[b].items()} if b in data else REF.get(b, {})
    common = sorted(set(xa) & set(xb))
    if not common:
        return None
    diff = [xa[t] - xb[t] for t in common]
    better, worse = sum(x > 0 for x in diff), sum(x < 0 for x in diff)
    rule = (better >= 7 and mean(diff) >= gain) if gain else (better >= 7 or worse >= 7)
    return {"question": question, "arm": a, "against": b, "folds": len(common), "arm_mean": round(mean(xa[t] for t in common), 3),
            "against_mean": round(mean(xb[t] for t in common), 3), "mean_difference": round(mean(diff), 3), "better": better,
            "worse": worse, "rule_met": rule if len(common) == 9 else "partial"}


comps = [compare(a, "base17", "gated unit against the RSNN on raw EEG") for a in ARMS if a.startswith("raw") and not a.endswith("last")]
comps += [compare(a, b, "gated unit against the spiking layer behind the front end") for a, b in
          (("conv_lstm17", "conv_rsnn17"), ("conv_gru17", "conv_rsnn17"), ("conv_lstm64", "conv_rsnn64"), ("conv_gru64", "conv_rsnn64"))]
comps += [compare(a, "conv_rnn64", "gated unit against the plain ELU unit behind the front end") for a in ("conv_lstm64", "conv_gru64")]
comps += [compare(a, "EEGNet (reference)", "against EEGNet (reference only)") for a in ("conv_lstm64", "conv_gru64", "raw_lstm64")]
comps += [compare("raw_lstm64_last", "raw_lstm64", "last-step readout against the mean", 0), compare("conv_lstm64_last", "conv_lstm64", "last-step readout against the mean", 0)]
for front in ("raw", "conv"):
    for h in (17, 64):
        comps += [compare(f"{front}_slstm{h}", f"{front}_lstm{h}", "spiking gated unit against its non-spiking unit"),
                  compare(f"{front}_sgru{h}", f"{front}_gru{h}", "spiking gated unit against its non-spiking unit")]
comps += [compare(a_, b_, "spiking gated unit against the RSNN layer") for a_, b_ in
          (("raw_slstm17", "base17"), ("raw_sgru17", "base17"), ("conv_slstm17", "conv_rsnn17"), ("conv_sgru17", "conv_rsnn17"),
           ("conv_slstm64", "conv_rsnn64"), ("conv_sgru64", "conv_rsnn64"))]
comps = [c for c in comps if c]
firing = []
for arm, d in data.items():
    v = [x for x in d.values() if "firing_after_finetuning" in x]
    if v:
        firing.append({"arm": arm, "folds": len(v),
                       "median_rate_at_init": round(mean(x["firing_at_init"]["median_rate"] for x in v), 3),
                       "silent_at_init": round(mean(x["firing_at_init"]["frac_silent"] for x in v), 3),
                       "median_rate_after": round(mean(x["firing_after_finetuning"]["median_rate"] for x in v), 3),
                       "silent_after": round(mean(x["firing_after_finetuning"]["frac_silent"] for x in v), 3),
                       "saturated_after": round(mean(x["firing_after_finetuning"]["frac_saturated"] for x in v), 3),
                       "threshold_after": round(mean(x["threshold_after_finetuning"] for x in v), 3)})
per_subject = [{"arm": a, **{f"s{t}": round(d[t]["ft_ft_val"], 3) if t in d else "" for t in range(1, 10)}} for a, d in data.items()]
for name, table in (("summary.csv", summary), ("comparisons.csv", comps), ("per_subject_ft_val.csv", per_subject),
                    ("repeatability.csv", rep), ("run_record.csv", record), ("firing.csv", firing)):
    if table:
        with open(V3 / "results" / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)

# ------------------------------------------------------------------ README section 4
done = all(len(data.get(a, {})) == 9 for a in ARMS)
ref_mean = {a: mean(v.values()) for a, v in REF.items() if len(v) == 9}
lines = ["## 4. Results", "", f"Session-1 screen, accuracy on the target's 20 % split, mean of 9 folds and of the two runs of each job. {'All arms complete.' if done else '[RESULT: some arms are not complete]'}", "",
         "| Arm | Trainable parameters | Before fine-tuning (288 trials) | After, training split | After, 20 % split | Kept epoch, pretraining / fine-tuning (median) | Largest loss |", "|---|---|---|---|---|---|---|"]
for s in summary:
    part = "" if s["folds"] == 9 else f" ({s['folds']} of 9 folds)"
    lines.append(f"| `{s['arm']}`{part} | {s['trainable_params']:,} | {s['pre_target_s1']:.3f} | {s['ft_ft_train']:.3f} | **{s['ft_ft_val']:.3f}** | "
                 f"{s['median_pretrain_best_epoch']:g} / {s['median_finetune_best_epoch']:g} | {s['largest_loss']} |")
lines += ["", "| Reference (v2.x screens, same folds, split and training) | 20 % split |", "|---|---|"]
for a, lab in (("base17", "RSNN, 17 LIF neurons, raw EEG"), ("wide256", "RSNN, 256 LIF neurons, raw EEG"), ("conv_rsnn17", "Front end + 17 LIF neurons"),
               ("conv_rsnn64", "Front end + 64 LIF neurons"), ("conv_rnn64", "Front end + 64 ELU units"), ("EEGNet (reference)", "EEGNet")):
    if a in ref_mean:
        lines.append(f"| {lab} (`{a}`) | {ref_mean[a]:.3f} |")
lines += ["", "| Question | Arm | Against | Arm | Reference | Difference | Subjects | Rule met |", "|---|---|---|---|---|---|---|---|"]
for c in comps:
    mark = "partial" if c["rule_met"] == "partial" else ("✅ yes" if c["rule_met"] else "❌ no")
    lines.append(f"| {c['question']} | `{c['arm']}` | `{c['against']}` | {c['arm_mean']:.3f} | {c['against_mean']:.3f} | {c['mean_difference']:+.3f} | "
                 f"{c['better']} better, {c['worse']} worse | {mark} |")
if firing:
    lines += ["", "| Spiking arm | Median rate before training | Silent before | Median rate after fine-tuning | Silent after | Above rate 0.5 after | Learned threshold |", "|---|---|---|---|---|---|---|"]
    lines += [f"| `{r['arm']}` | {r['median_rate_at_init']} | {r['silent_at_init']:.0%} | {r['median_rate_after']} | {r['silent_after']:.0%} | {r['saturated_after']:.0%} | {r['threshold_after']} |" for r in firing]
if rep:
    n = [abs(r["difference_trials"]) for r in rep]
    by = {}
    for r in rep:
        by.setdefault(r["arm"], []).append(r["second_run"] - r["first_run"])
    worst = max(abs(mean(v)) for v in by.values() if len(v) == 9) if any(len(v) == 9 for v in by.values()) else float("nan")
    lines += ["", f"Repeatability: {len(rep)} jobs were run twice. {sum(x > 0 for x in n)} differ, by up to {max(n)} of 58 trials. "
              f"The largest change of a 9-fold mean between the two runs is {worst:.3f}."]
if record:
    lines += ["", f"Run record: {sum(r['jobs'] for r in record)} jobs, {sum(r['hours_total'] for r in record):.1f} hours summed, "
              f"from {min(r['first_start'] for r in record)} to {max(r['last_finish'] for r in record)}. Per arm: `results/run_record.csv`. "
              "Loss and accuracy per epoch: `results/histories/`. Kept weights: `results/weights/` (not in git)."]
readme = (V3 / "README.md").read_text()
readme = readme[:readme.index("## 4. Results")] + "\n".join(lines) + "\n"
for a in ("conv_lstm17", "conv_gru17", "conv_gru64"):
    if a in data:
        p = f"{next(iter(data[a].values()))['trainable_params']:,}"
        readme = readme.replace("| LSTM, GRU | 17 | Mean | `[RESULT]` |", f"| LSTM, GRU | 17 | Mean | {next(iter(data['conv_lstm17'].values()))['trainable_params']:,} and {next(iter(data['conv_gru17'].values()))['trainable_params']:,} |") if a == "conv_gru17" and "conv_lstm17" in data else readme
        readme = readme.replace("| 19,532 and `[RESULT]` |", f"| 19,532 and {p} |") if a == "conv_gru64" else readme
(V3 / "README.md").write_text(readme)
print("\n".join(lines))
