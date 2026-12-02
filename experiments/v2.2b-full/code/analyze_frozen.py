"""Analysis of the v2.2b full run as fixed in PROTOCOL.md sections 3, 4 and 6. Works on partial results.

Subject is the unit: the repeats of a subject are pooled, which gives up to 9 paired values per arm. Reads only the
per-job records (no model, no training). Writes results/analysis/: coverage.csv, summary.csv, per_subject.csv,
comparisons.csv, checks.csv, run_record.csv, RESULTS.md.

Exact arithmetic for the tests: accuracy is a count of correct trials, so every subject value is kept as a fraction
(correct trials / trials, taken from the diagonal of the saved confusion matrix). A difference of two equal values is
then exactly zero and equal differences are exactly tied. With floating-point means, equal counts can differ in the
last bit, and the signed-rank test would rank that noise. The p-value is computed by full enumeration of the sign
assignments (signed_rank_exact), which stays exact when differences are tied.

    python analyze_frozen.py [--dir results]
"""
import argparse
import csv
import gzip
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

HERE = Path(__file__).resolve().parents[1]  # experiments/v2.2b-full/: results, logs and checks are written here
SCREEN = HERE.parent / "v2.x" / "results"
ARMS = ["frozen_rsnn64", "frozen_rnn64"]
SCREEN_REPEATS = {"frozen_rsnn64": (0, 1, 2), "frozen_rnn64": (0,)}  # what the 9-fold screen ran
REPEAT_CHECK = (5, 5)  # target, repeat of the job that run_full.sh runs a second time per arm
CHANCE_HITS_58 = 21  # smallest count that is above chance: P(X >= 21 | n = 58, p = 0.25) = 0.038
# accuracy outcomes: where the confusion matrix of the 58 validation trials is in a job record
COUNTS = {"kept": lambda r: r["metrics"]["finetuned_kept"]["ft_val"],
          "last_epoch": lambda r: r["metrics"]["finetuned_last_epoch"]["ft_val"],
          "eegnet": lambda r: r["eegnet_reference"]["finetuned"]["ft_val"]}
# other outcomes, reported as means only (no test)
OTHER = {"kappa_kept": lambda r: r["metrics"]["finetuned_kept"]["ft_val"]["kappa"],
         "macro_f1_kept": lambda r: r["metrics"]["finetuned_kept"]["ft_val"]["macro_f1"],
         "before_finetuning_288": lambda r: r["pre_target_s1"]}
# planned comparisons: (question, first arm, first outcome, second arm, second outcome, family)
PLANNED = [("recurrent spiking layer on EEGNet features against EEGNet", "frozen_rsnn64", "kept", "frozen_rsnn64", "eegnet", "kept"),
           ("recurrent spiking layer on EEGNet features against EEGNet", "frozen_rsnn64", "last_epoch", "frozen_rsnn64", "eegnet", "last_epoch"),
           ("spiking against non-spiking recurrent layer", "frozen_rsnn64", "kept", "frozen_rnn64", "kept", "kept"),
           ("spiking against non-spiking recurrent layer", "frozen_rsnn64", "last_epoch", "frozen_rnn64", "last_epoch", "last_epoch")]


def hits(m: dict) -> tuple[int, int]:
    """Correct trials and trials of one metrics entry, as integers."""
    cm = m["confusion_matrix_rows_true"]
    return sum(cm[i][i] for i in range(len(cm))), m["n"]


def subject_fractions(recs: dict, outcome: str, folds=None) -> dict:
    """{subject: correct trials / trials over its repeats} as exact fractions. `folds` restricts the (target, repeat) set."""
    tot = {}
    for (t, rep), r in recs.items():
        if folds is None or (t, rep) in folds:
            h, n = hits(COUNTS[outcome](r))
            a, b = tot.get(t, (0, 0))
            tot[t] = (a + h, b + n)
    return {t: Fraction(h, n) for t, (h, n) in tot.items()}


def signed_rank_exact(diffs) -> float:
    """Exact two-sided p-value of the Wilcoxon signed-rank test by full enumeration. Zero differences are left out
    (Wilcoxon's rule), tied absolute differences get the mean of their ranks, and the statistic is compared with all
    2^n sign assignments (n <= 9, so at most 512). `diffs` must be exact numbers (fractions), so that zeros and ties
    are exact. scipy.stats.wilcoxon(method="exact") is NOT used: it takes the null distribution for data without
    ties, which gives a different p-value as soon as two absolute differences are equal."""
    d = [v for v in diffs if v != 0]
    n = len(d)
    if n == 0:
        return 1.0
    a = sorted(abs(v) for v in d)
    rank2, i = {}, 0  # twice the rank, so that mean ranks stay integers
    while i < n:
        j = i
        while j < n and a[j] == a[i]:
            j += 1
        rank2[a[i]] = i + 1 + j  # twice the mean of the ranks i+1 .. j
        i = j
    r = [rank2[abs(v)] for v in d]
    total = sum(r)
    w_plus = sum(x for x, v in zip(r, d) if v > 0)
    observed = min(w_plus, total - w_plus)
    sums = (sum(r[k] for k in range(n) if mask >> k & 1) for mask in range(1 << n))
    return sum(min(s, total - s) <= observed for s in sums) / (1 << n)


def holm(p):
    order, out, run = np.argsort(p), [None] * len(p), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        out[i] = run
    return out


def write(path, table):
    if table:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def history_without_time(path: Path) -> list[str]:
    """History rows without the last column (seconds per epoch), which differs between two runs of the same job."""
    return [line.rsplit(",", 1)[0] for line in gzip.open(path, "rt").read().splitlines()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    D = HERE / ap.parse_args().dir
    out = D / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    jobs = {a: {} for a in ARMS}
    for f in D.glob("frozen_*_s*_r*.json"):
        r = json.loads(f.read_text())
        if r["arm"] in jobs and not r.get("training_labels_shuffled"):
            jobs[r["arm"]][(r["target"], r["repeat"])] = r
    done_names = {f"{a}_s{t}_r{rep}" for a in ARMS for (t, rep) in jobs[a]}
    fail_records = sorted(p.stem for p in (D / "failed").glob("*.json")) if (D / "failed").exists() else []
    failed = [x for x in fail_records if x not in done_names]    # no result
    retried = [x for x in fail_records if x in done_names]       # failed once, completed on a later pass
    complete = all(len(jobs[a]) == 90 for a in ARMS)

    subj = {a: {k: {} for k in list(COUNTS) + list(OTHER)} for a in ARMS}
    per_subject, coverage = [], []
    for a in ARMS:
        coverage.append({"arm": a, "jobs_done": len(jobs[a]), "jobs_planned": 90,
                         "subjects_with_all_repeats": sum(sum(1 for (t, _) in jobs[a] if t == s) == 10 for s in range(1, 10)),
                         "failed_without_result": sum(x.startswith(a + "_s") for x in failed),
                         "failed_once_then_completed": sum(x.startswith(a + "_s") for x in retried)})
        for k in COUNTS:
            subj[a][k] = {t: float(v) for t, v in subject_fractions(jobs[a], k).items()}
            by = {}
            for (t, _), r in jobs[a].items():
                by.setdefault(t, []).append(hits(COUNTS[k](r)))
            for t, v in sorted(by.items()):
                acc = [h / n for h, n in v]
                per_subject.append({"arm": a, "outcome": k, "subject": t, "repeats": len(v), "correct_trials": sum(h for h, _ in v),
                                    "trials": sum(n for _, n in v), "mean": round(subj[a][k][t], 4),
                                    "sd_over_repeats": round(stdev(acc), 4) if len(acc) > 1 else "",
                                    "repeats_with_21_or_more_of_58": sum(h >= CHANCE_HITS_58 for h, _ in v)})
        for k, get in OTHER.items():
            by = {}
            for (t, _), r in jobs[a].items():
                by.setdefault(t, []).append(get(r))
            subj[a][k] = {t: mean(v) for t, v in by.items()}
    summary = []
    full = {}  # values before rounding, for RESULTS.md: a value is rounded once, not from its 4-decimal form in the tables
    for a in ARMS:
        if jobs[a]:
            row = {"arm": a, "jobs": len(jobs[a]), "subjects": len(subj[a]["kept"]),
                   "trainable_params": next(iter(jobs[a].values()))["model"]["trainable_params"]}
            for k in list(COUNTS) + list(OTHER):
                v = list(subj[a][k].values())
                row[k + "_mean"] = round(mean(v), 4)
                row[k + "_sd_over_subjects"] = round(stdev(v), 4) if len(v) > 1 else ""
                full[(a, k)] = (mean(v), stdev(v) if len(v) > 1 else None)
            summary.append(row)

    comps, rng = [], np.random.default_rng(2026)
    for q, a1, k1, a2, k2, fam in PLANNED:
        folds = set(jobs[a1]) & set(jobs[a2])  # paired by fold: only folds that both sides have
        x, y = subject_fractions(jobs[a1], k1, folds), subject_fractions(jobs[a2], k2, folds)
        common = sorted(set(x) & set(y))
        if len(common) < 2:
            continue
        exact = [x[t] - y[t] for t in common]  # fractions: zero is zero, ties are ties
        d = np.array([float(v) for v in exact])
        nonzero = [abs(v) for v in exact if v != 0]
        p = signed_rank_exact(exact)
        boot = np.median(rng.choice(d, size=(10_000, len(d)), replace=True), axis=1)
        comps.append({"question": q, "family": fam, "first": f"{a1} ({k1})", "second": f"{a2} ({k2})" if a2 != a1 else f"EEGNet reference ({k2.replace('eegnet', 'kept')})",
                      "subjects": len(common), "folds_paired": len(folds), "complete": len(common) == 9 and len(folds) == 90,
                      "mean_difference": round(float(d.mean()), 4), "median_difference": round(float(np.median(d)), 4),
                      "ci95_median_low": round(float(np.percentile(boot, 2.5)), 4), "ci95_median_high": round(float(np.percentile(boot, 97.5)), 4),
                      "first_higher": sum(v > 0 for v in exact), "second_higher": sum(v < 0 for v in exact), "zero_differences": sum(v == 0 for v in exact),
                      "tied_absolute_differences": len(nonzero) != len(set(nonzero)), "p_exact": round(p, 5)})
        full[len(comps) - 1] = (float(d.mean()), float(np.median(d)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    for fam in ("kept", "last_epoch"):
        rows = [c for c in comps if c["family"] == fam]
        ph = holm([c["p_exact"] for c in rows]) if len(rows) == 2 else ["needs both comparisons"] * len(rows)
        for c, v in zip(rows, ph):
            c["p_holm_over_2"] = round(v, 5) if isinstance(v, float) else v

    checks = []
    audited = {}
    sa = D / "split_audit" / "split_audit_summary.csv"
    if sa.exists():
        rows = list(csv.DictReader(open(sa)))
        audited = {r["fold"]: r["manifest_sha256"] for r in rows}
        ok = sum(r["split_audit_exit"] == "0" and r["fold_equal_to_v1"] == "True" for r in rows)
        checks.append({"check": "split audit of every fold before the run (exit 0) and fold equal to v1", "arm": "all", "result": f"{ok} of {len(rows)}", "pass": ok == len(rows) == 90})
    else:
        checks.append({"check": "split audit of every fold before the run (exit 0) and fold equal to v1", "arm": "all", "result": "split_audit_summary.csv is missing", "pass": False})
    for a in ARMS:
        recs = list(jobs[a].values())
        if not recs:
            continue
        # 9-fold screen: accuracy on the 20 % split, on the 80 % split, before fine-tuning, and both kept epochs
        same = diff = 0
        for (t, rep), r in jobs[a].items():
            s = SCREEN / f"{a}_s{t}_r{rep}.json"
            if rep in SCREEN_REPEATS[a] and s.exists():
                s = json.loads(s.read_text())
                ok = (all(s[k] == r[k] for k in ("ft_ft_val", "ft_ft_train", "pre_target_s1"))
                      and (s["pretrain_best_epoch"], s["finetune_best_epoch"]) == (r["kept_epoch"]["pretrain"], r["kept_epoch"]["finetune"]))
                same, diff = same + ok, diff + (not ok)
        due = sum(rep in SCREEN_REPEATS[a] for (_, rep) in jobs[a])  # jobs done so far that the screen also ran
        checks.append({"check": "equals the 9-fold screen (3 accuracies and both kept epochs) on every fold the screen ran", "arm": a,
                       "result": f"{same} equal, {diff} different, {due - same - diff} without a screen record, of {due} due",
                       "pass": diff == 0 and same == due and due > 0})
        nf = sum(bool(r.get("non_finite_loss")) for r in recs)
        big = [r["largest_loss"] for r in recs if isinstance(r["largest_loss"], (int, float))]
        checks.append({"check": "no non-finite loss", "arm": a, "result": f"{nf} of {len(recs)}; largest loss of any epoch {max(big):.3f}" if big else f"{nf} of {len(recs)}", "pass": nf == 0})
        v1 = sum(all(r["frozen_block"]["fold_equal_to_v1"].values()) for r in recs)
        checks.append({"check": "fold equal to the fold of the EEGNet checkpoint", "arm": a, "result": f"{v1} of {len(recs)}", "pass": v1 == len(recs)})
        hc = [max(v["abs_difference"] for v in r["frozen_block"]["v1_history_check"].values()) for r in recs if "v1_history_check" in r["frozen_block"]]
        checks.append({"check": "the v1 EEGNet gives its logged validation loss on the job's data (difference below 0.0001)", "arm": a,
                       "result": f"{len(hc)} of {len(recs)} checked, largest difference {max(hc):.1e}" if hc else "0 checked", "pass": len(hc) == len(recs) and max(hc) < 1e-4})
        cc = sum("array_content_check" in r["fold"] and not any(r["fold"]["array_content_check"]["trials_shared_between_splits"].values()) for r in recs)
        checks.append({"check": "no trial shared between two splits, compared by trial values", "arm": a, "result": f"{cc} of {len(recs)}", "pass": cc == len(recs)})
        ms = sum(audited.get(f"s{r['target']}_r{r['repeat']}") == r["fold"]["split_manifest_sha256"] for r in recs)
        checks.append({"check": "split manifest of the job equals the manifest that was audited before the run", "arm": a, "result": f"{ms} of {len(recs)}", "pass": ms == len(recs)})
        codes = {json.dumps(r["provenance"]["code_sha256"], sort_keys=True) for r in recs}
        dirty = sum(bool(r["provenance"]["uncommitted_code_files"]) for r in recs)
        checks.append({"check": "identical training code (SHA-256 of all code files), all of it committed", "arm": a,
                       "result": f"{len(codes)} code version(s), {dirty} jobs with uncommitted code", "pass": len(codes) == 1 and dirty == 0})
        fa = [r["firing_after_finetuning"] for r in recs if "firing_after_finetuning" in r]
        if fa:
            checks.append({"check": "spiking layer neither silent nor saturated after fine-tuning", "arm": a,
                           "result": f"median rate {mean(x['median_rate'] for x in fa):.3f}, silent {mean(x['frac_silent'] for x in fa):.1%}, above 0.5 {mean(x['frac_saturated'] for x in fa):.1%}",
                           "pass": mean(x["frac_silent"] for x in fa) < 0.5 and mean(x["frac_saturated"] for x in fa) < 0.5})
        # second run of one job (run_full.sh): identical predictions and history
        name = f"{a}_s{REPEAT_CHECK[0]}_r{REPEAT_CHECK[1]}"
        rep_dir = D / "repeat_check"
        if (rep_dir / f"{name}.json").exists() and REPEAT_CHECK in jobs[a]:
            same_pred = sha(rep_dir / "predictions" / f"{name}.json") == sha(D / "predictions" / f"{name}.json")
            same_hist = history_without_time(rep_dir / "histories" / f"{name}.csv.gz") == history_without_time(D / "histories" / f"{name}.csv.gz")
            checks.append({"check": f"second run of {name} is identical", "arm": a,
                           "result": f"predictions file {'identical' if same_pred else 'DIFFERENT'}, history {'identical' if same_hist else 'DIFFERENT'}", "pass": same_pred and same_hist})
        elif complete:
            checks.append({"check": f"second run of {name} is identical", "arm": a, "result": "the second run is missing", "pass": False})
    all_codes = {json.dumps(r["provenance"]["code_sha256"], sort_keys=True) for recs in jobs.values() for r in recs.values()}
    checks.append({"check": "identical code across both arms", "arm": "all", "result": f"{len(all_codes)} code version(s)", "pass": len(all_codes) <= 1})
    checks.append({"check": "every started job has a result", "arm": "all",
                   "result": f"{len(failed)} failed without a result; {len(retried)} failed once and completed on a later pass" + (f" ({', '.join(retried)})" if retried else ""),
                   "pass": not failed})
    sums = D / "SHA256SUMS"
    if sums.exists():
        # A file that is not here is reported, not failed: the weights (*.pt) and the split manifests are not carried by
        # the repository, so a fresh clone lacks them. A file that is here must have the recorded hash.
        listed = [line.split("  ", 1) for line in sums.read_text().splitlines()]
        missing = [rel for _, rel in listed if not (D / rel).exists()]
        changed = sum((D / rel).exists() and sha(D / rel) != h for h, rel in listed)
        kinds = sorted({rel.rsplit("/", 1)[0] if "/" in rel else "records" for rel in missing})
        checks.append({"check": "result files unchanged since SHA256SUMS was written", "arm": "all",
                       "result": f"{len(listed)} files listed, {changed} changed, {len(missing)} not present here" + (f" ({', '.join(kinds)})" if missing else ""),
                       "pass": changed == 0})
    elif complete:
        checks.append({"check": "result files unchanged since SHA256SUMS was written", "arm": "all", "result": "SHA256SUMS is missing", "pass": False})

    record = []
    for a in ARMS:
        recs = list(jobs[a].values())
        if recs:
            sec = [r["times"]["total_seconds"] for r in recs]
            record.append({"arm": a, "jobs": len(recs), "median_minutes_per_job": round(median(sec) / 60, 2), "hours_total": round(sum(sec) / 3600, 2),
                           "first_start": min(r["times"]["started"] for r in recs), "last_finish": max(r["times"]["finished"] for r in recs),
                           "median_kept_epoch_pretrain": median(r["kept_epoch"]["pretrain"] for r in recs),
                           "median_kept_epoch_finetune": median(r["kept_epoch"]["finetune"] for r in recs)})
    for name, table in (("coverage.csv", coverage), ("summary.csv", summary), ("per_subject.csv", per_subject), ("comparisons.csv", comps),
                        ("checks.csv", checks), ("run_record.csv", record)):
        write(out / name, table)

    L = ["# Results of the v2.2b full run", "", f"> Session-1 validation accuracy (58 trials per fold), subject as the unit. "
         f"{'All 180 jobs are done.' if complete else '[RESULT: the run is not complete; values below are partial]'} Protocol: `PROTOCOL.md`. "
         "No session-2 trial was used. The frozen block is EEGNet's own: no result here shows a recurrent network that beats EEGNet.", "",
         "## 1. Accuracy (mean ± SD over subjects)", "",
         "| Arm | Jobs | Parameters | Kept model (selected twice) | Last-epoch model | EEGNet reference, same trials | Kappa (kept) | Before fine-tuning (288 trials) |",
         "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        pm = lambda k: (f"{full[(s['arm'], k)][0]:.3f} ± {full[(s['arm'], k)][1]:.3f}" if full[(s['arm'], k)][1] is not None  # noqa: E731
                        else f"{full[(s['arm'], k)][0]:.3f}")
        L.append(f"| `{s['arm']}` | {s['jobs']} | {s['trainable_params']:,} | {pm('kept')} | {pm('last_epoch')} | {pm('eegnet')} | {pm('kappa_kept')} | {pm('before_finetuning_288')} |")
    L += ["", "## 2. Planned comparisons (exact two-sided Wilcoxon, Holm over 2 per outcome)", "",
          "| Question | First | Second | Mean difference | Median difference (95 % CI) | Higher: first / second / equal | p (exact) | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {c['question']}{'' if c['complete'] else ' (partial)'} | {c['first']} | {c['second']} | {full[i][0]:+.3f} | "
          f"{full[i][1]:+.3f} ({full[i][2]:+.3f} to {full[i][3]:+.3f}) | {c['first_higher']} / {c['second_higher']} / {c['zero_differences']} | {c['p_exact']} | {c['p_holm_over_2']} |"
          for i, c in enumerate(comps)]
    L += ["", "The smallest possible exact p-value with 9 subjects is 0.0039 (0.0078 after Holm over 2). A non-significant result cannot show equivalence. "
          "Subjects with an equal value on both sides are left out of the signed-rank test (the usual rule), which makes the smallest possible p-value larger. "
          "The p-value comes from all sign assignments of the ranked differences, with mean ranks for ties, so it is exact also with ties.",
          "", "## 3. Checks", "", "| Check | Arm | Result | Pass |", "|---|---|---|---|"]
    L += [f"| {c['check']} | {c['arm']} | {c['result']} | {'✅' if c['pass'] else '❌'} |" for c in checks]
    L += ["", "## 4. Run record", "", "| Arm | Jobs | Median minutes per job | Hours in total | First start | Last finish | Median kept epoch, pretraining / fine-tuning |", "|---|---|---|---|---|---|---|"]
    L += [f"| `{r['arm']}` | {r['jobs']} | {r['median_minutes_per_job']} | {r['hours_total']} | {r['first_start']} | {r['last_finish']} | {r['median_kept_epoch_pretrain']:g} / {r['median_kept_epoch_finetune']:g} |" for r in record]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
