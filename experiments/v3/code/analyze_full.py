"""Analysis of the v3 full run, as fixed in PROTOCOL_full_run.md sections 3, 4 and 6. Works on partial results.

Subject is the unit: the repeats of a subject are averaged, which gives up to 9 paired values per arm.
Writes into <dir>/analysis/: coverage.csv, summary.csv, per_subject.csv, comparisons.csv, checks.csv, run_record.csv
and RESULTS_full_run.md. Reads only the per-job records; no model is loaded and nothing is trained.

Exact arithmetic for the tests (correction of 30 November 2026, PROTOCOL_full_run.md section 8): accuracy on the 58
validation trials is a count of correct trials, so the subject values used for the signed-rank test are exact fractions.
With floating-point means, equal counts can differ in the last bit; a zero difference or a tie was then ranked as noise.
The p-value is computed by full enumeration of the sign assignments (signed_rank_exact), which stays exact when two
differences are tied; SciPy's method="exact" does not. A fold counts as above chance from 21 of 58 correct trials
(P(X >= 21) = 0.038), not from 22.

    python analyze_full.py                 (results_full/)
    python analyze_full.py --dir results   (logic test on the screen results: repeat 0 only)
"""
import argparse
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

V3 = Path(__file__).resolve().parents[1]  # experiments/v3/
ARMS = ["raw_lstm64", "raw_gru64", "conv_lstm64", "conv_gru64", "raw_slstm64", "raw_sgru64", "conv_slstm64", "conv_sgru64"]
PLANNED = [("raw_slstm64", "raw_lstm64", "spiking form of the LSTM on raw EEG"), ("raw_sgru64", "raw_gru64", "spiking form of the GRU on raw EEG"),
           ("conv_slstm64", "conv_lstm64", "spiking form of the LSTM behind the front end"),
           ("conv_sgru64", "conv_gru64", "spiking form of the GRU behind the front end"),
           ("conv_lstm64", "raw_lstm64", "front end for the LSTM"), ("conv_gru64", "raw_gru64", "front end for the GRU")]
OUTCOMES = {"accuracy_kept": lambda r: r["ft_ft_val"],
            "accuracy_last_epoch": lambda r: r.get("ft_ft_val_last_epoch"),
            "kappa_kept": lambda r: r.get("metrics", {}).get("finetuned_kept", {}).get("ft_val", {}).get("kappa"),
            "macro_f1_kept": lambda r: r.get("metrics", {}).get("finetuned_kept", {}).get("ft_val", {}).get("macro_f1"),
            "accuracy_before_finetuning_288": lambda r: r["pre_target_s1"]}
CHANCE_HITS_58 = 21  # smallest count above chance: 58 trials, p = 0.25, alpha 0.05, P(X >= 21) = 0.038
EXACT = ("accuracy_kept", "accuracy_last_epoch")  # outcomes that are counts of 58 trials per fold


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


def holm(pvals):
    order = np.argsort(pvals)
    out, running = [None] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        out[i] = running
    return out


def write(path, table):
    if table:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_full")
    a = ap.parse_args()
    D = V3 / a.dir
    out = D / "analysis"
    out.mkdir(exist_ok=True)
    jobs = {arm: {} for arm in ARMS}
    for f in D.glob("*_s*_r*.json"):
        r = json.loads(f.read_text())
        if r["arm"] in jobs:
            jobs[r["arm"]][(r["target"], r["repeat"])] = r
    failed = sorted(p.stem for p in (D / "failed").glob("*.json")) if (D / "failed").exists() else []

    # ---- coverage and per-subject values
    coverage, per_subject, subj, exact = [], [], {}, {}
    for arm in ARMS:
        recs = jobs[arm]
        coverage.append({"arm": arm, "jobs_done": len(recs), "jobs_planned": 90, "subjects_with_all_repeats": sum(
            sum(1 for (t, _) in recs if t == s) == 10 for s in range(1, 10)), "failed": sum(x.startswith(arm + "_s") for x in failed)})
        subj[arm], exact[arm] = {}, {}
        for name, get in OUTCOMES.items():
            by = {}
            for (t, _), r in recs.items():
                v = get(r)
                if v is not None:
                    by.setdefault(t, []).append(v)
            subj[arm][name] = {t: mean(v) for t, v in by.items()}
            if name in EXACT:  # v = correct / 58 per fold, so round(v * 58) is the count
                exact[arm][name] = {t: Fraction(sum(round(x * 58) for x in v), 58 * len(v)) for t, v in by.items()}
            if name == "accuracy_kept":
                for t, v in sorted(by.items()):
                    per_subject.append({"arm": arm, "subject": t, "repeats": len(v), "mean": round(mean(v), 4),
                                        "sd_over_repeats": round(stdev(v), 4) if len(v) > 1 else "", "min": round(min(v), 4), "max": round(max(v), 4),
                                        "repeats_above_chance_0.362": sum(round(x * 58) >= CHANCE_HITS_58 for x in v)})

    # ---- summary: mean and SD over subjects
    summary = []
    for arm in ARMS:
        if not jobs[arm]:
            continue
        one = next(iter(jobs[arm].values()))
        row = {"arm": arm, "jobs": len(jobs[arm]), "subjects": len(subj[arm]["accuracy_kept"]),
               "trainable_params": one.get("model", {}).get("trainable_params", one.get("trainable_params"))}
        for name in OUTCOMES:
            v = list(subj[arm][name].values())
            row[name + "_mean"] = round(mean(v), 4) if v else ""
            row[name + "_sd_over_subjects"] = round(stdev(v), 4) if len(v) > 1 else ""
        summary.append(row)

    # ---- planned comparisons: exact two-sided Wilcoxon on subject differences, Holm over the 6, bootstrap CI of the median
    comps, rng = [], np.random.default_rng(2026)
    for x, y, question in PLANNED:
        for outcome in ("accuracy_kept", "accuracy_last_epoch"):
            sx, sy = subj[x][outcome], subj[y][outcome]
            common = sorted(set(sx) & set(sy))
            if len(common) < 2:
                continue
            dx = [exact[x][outcome][t] - exact[y][outcome][t] for t in common]  # fractions: exact zeros and ties
            d = np.array([float(v) for v in dx])
            p = signed_rank_exact(dx)
            boot = np.median(rng.choice(d, size=(10_000, len(d)), replace=True), axis=1)
            comps.append({"question": question, "first": x, "second": y, "outcome": outcome, "subjects": len(common),
                          "complete": len(common) == 9 and all(len(jobs[m]) == 90 for m in (x, y)),
                          "mean_difference": round(float(d.mean()), 4), "median_difference": round(float(np.median(d)), 4),
                          "ci95_median_low": round(float(np.percentile(boot, 2.5)), 4), "ci95_median_high": round(float(np.percentile(boot, 97.5)), 4),
                          "first_higher": int((d > 0).sum()), "second_higher": int((d < 0).sum()), "p_exact": round(p, 5)})
    for outcome in ("accuracy_kept", "accuracy_last_epoch"):
        rows = [c for c in comps if c["outcome"] == outcome]
        if len(rows) == len(PLANNED):  # Holm only when all 6 planned comparisons exist
            for c, ph in zip(rows, holm([c["p_exact"] for c in rows])):
                c["p_holm_over_6"] = round(ph, 5)
        else:
            for c in rows:
                c["p_holm_over_6"] = "needs all 6 comparisons"

    # ---- checks
    checks = []
    for arm in ARMS:  # repeat 0 must equal the screen (deterministic training, same code)
        same = diff = 0
        for (t, rep), r in jobs[arm].items():
            s = V3 / "results" / f"{arm}_s{t}_r0.json"
            if rep == 0 and s.exists() and D.name != "results":
                ok = json.loads(s.read_text())["ft_ft_val"] == r["ft_ft_val"]
                same, diff = same + ok, diff + (not ok)
        if same + diff:
            checks.append({"check": "repeat 0 equals the screen result", "arm": arm, "result": f"{same} equal, {diff} different", "pass": diff == 0})
        recs = list(jobs[arm].values())
        if recs:
            nf = sum(bool(r.get("non_finite_loss")) or r.get("max_loss") == float("inf") for r in recs)
            checks.append({"check": "no non-finite loss", "arm": arm, "result": f"{nf} of {len(recs)} jobs", "pass": nf == 0})
            # The code is identified by the SHA-256 of every code file. The git commit can change during a run when
            # results or notes are committed; that is not a code change, so it is reported but not the criterion.
            codes = {json.dumps(r.get("provenance", {}).get("code_sha256"), sort_keys=True) for r in recs}
            commits = {r.get("provenance", {}).get("git_commit", "not recorded")[:7] for r in recs}
            dirty = sum(bool(r.get("provenance", {}).get("uncommitted_code_files")) for r in recs)
            checks.append({"check": "identical code in every job (SHA-256 of all code files), no uncommitted code", "arm": arm,
                           "result": f"{len(codes)} code version(s); {dirty} jobs with uncommitted code; git commits recorded: {', '.join(sorted(commits))}",
                           "pass": len(codes) == 1 and dirty == 0})
            fa = [r["firing_after_finetuning"] for r in recs if "firing_after_finetuning" in r]
            if fa:
                checks.append({"check": "spiking layer neither silent nor saturated after fine-tuning", "arm": arm,
                               "result": f"median rate {mean(x['median_rate'] for x in fa):.3f}, silent {mean(x['frac_silent'] for x in fa):.1%}, "
                                         f"above 0.5 {mean(x['frac_saturated'] for x in fa):.1%}",
                               "pass": mean(x["frac_silent"] for x in fa) < 0.5 and mean(x["frac_saturated"] for x in fa) < 0.5})
    all_codes = {json.dumps(r.get("provenance", {}).get("code_sha256"), sort_keys=True) for recs_ in jobs.values() for r in recs_.values()}
    checks.append({"check": "identical code across all arms", "arm": "all", "result": f"{len(all_codes)} code version(s)", "pass": len(all_codes) == 1})
    checks.append({"check": "no failed job", "arm": "all", "result": f"{len(failed)} failed: {', '.join(failed[:5])}", "pass": not failed})
    sums = D / "SHA256SUMS"
    if sums.exists():
        bad = 0
        for line in sums.read_text().splitlines():
            h, rel = line.split("  ", 1)
            p = D / rel
            if not rel.startswith("analysis/") and (not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h):
                bad += 1
        checks.append({"check": "result files unchanged since SHA256SUMS was written", "arm": "all", "result": f"{bad} files differ or are missing", "pass": bad == 0})

    # ---- run record
    record = []
    for arm in ARMS:
        recs = [r for r in jobs[arm].values() if "times" in r or "seconds" in r]
        if recs:
            sec = [r["times"]["total_seconds"] if "times" in r else r["seconds"] for r in recs]
            st = [r["times"]["started"] if "times" in r else r.get("started", "") for r in recs]
            fi = [r["times"]["finished"] if "times" in r else r.get("finished", "") for r in recs]
            record.append({"arm": arm, "jobs": len(recs), "median_minutes_per_job": round(median(sec) / 60, 2), "hours_total": round(sum(sec) / 3600, 2),
                           "first_start": min(st), "last_finish": max(fi),
                           "median_kept_epoch_pretrain": median(r["kept_epoch"]["pretrain"] if "kept_epoch" in r else r["pretrain_best_epoch"] for r in recs),
                           "median_kept_epoch_finetune": median(r["kept_epoch"]["finetune"] if "kept_epoch" in r else r["finetune_best_epoch"] for r in recs)})

    for name, table in (("coverage.csv", coverage), ("summary.csv", summary), ("per_subject.csv", per_subject), ("comparisons.csv", comps),
                        ("checks.csv", checks), ("run_record.csv", record)):
        write(out / name, table)

    # ---- report
    complete = all(c["jobs_done"] == 90 for c in coverage)
    f = lambda v: "n/a" if v == "" or v is None else f"{v:.3f}"  # noqa: E731
    L = ["# Results of the v3 full run", "",
         f"> Session-1 validation accuracy (58 trials per fold), subject as the unit. {'All 720 jobs are done.' if complete else '[RESULT: the run is not complete; values below are partial]'} "
         "Protocol: `PROTOCOL_full_run.md`. No session-2 trial was used.", "", "## 1. Coverage", "",
         "| Arm | Jobs done of 90 | Subjects with all 10 repeats | Failed |", "|---|---|---|---|"]
    L += [f"| `{c['arm']}` | {c['jobs_done']} | {c['subjects_with_all_repeats']} of 9 | {c['failed']} |" for c in coverage]
    L += ["", "## 2. Accuracy per arm (mean ± SD over subjects)", "",
          "| Arm | Parameters | Kept model (primary, optimistic) | Last-epoch model (no selection) | Kappa | Macro-F1 | Before fine-tuning (288 trials) |", "|---|---|---|---|---|---|---|"]
    for s in summary:
        pm = lambda k: f"{f(s[k + '_mean'])} ± {f(s[k + '_sd_over_subjects'])}"  # noqa: E731
        L.append(f"| `{s['arm']}` ({s['subjects']} subjects, {s['jobs']} jobs) | {s['trainable_params']:,} | {pm('accuracy_kept')} | {pm('accuracy_last_epoch')} | "
                 f"{pm('kappa_kept')} | {pm('macro_f1_kept')} | {pm('accuracy_before_finetuning_288')} |")
    L += ["", "## 3. Planned comparisons (exact two-sided Wilcoxon on subject differences, Holm over 6)", "",
          "| Question | First − second | Outcome | Mean difference | Median difference (95 % CI) | Subjects higher: first / second | p (exact) | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    for c in comps:
        L.append(f"| {c['question']}{'' if c['complete'] else ' (partial)'} | `{c['first']}` − `{c['second']}` | {c['outcome'].replace('_', ' ')} | {c['mean_difference']:+.3f} | "
                 f"{c['median_difference']:+.3f} ({c['ci95_median_low']:+.3f} to {c['ci95_median_high']:+.3f}) | {c['first_higher']} / {c['second_higher']} | {c['p_exact']} | {c['p_holm_over_6']} |")
    L += ["", "The smallest possible exact p-value with 9 subjects is 0.0039 (0.023 after Holm over 6). A non-significant result is not evidence of no difference.",
          "", "## 4. Checks", "", "| Check | Arm | Result | Pass |", "|---|---|---|---|"]
    L += [f"| {c['check']} | {c['arm']} | {c['result']} | {'✅' if c['pass'] else '❌'} |" for c in checks]
    L += ["", "## 5. Run record", "", "| Arm | Jobs | Median minutes per job | Hours in total | First start | Last finish | Median kept epoch, pretraining / fine-tuning |", "|---|---|---|---|---|---|---|"]
    L += [f"| `{r['arm']}` | {r['jobs']} | {r['median_minutes_per_job']} | {r['hours_total']} | {r['first_start']} | {r['last_finish']} | "
          f"{r['median_kept_epoch_pretrain']:g} / {r['median_kept_epoch_finetune']:g} |" for r in record]
    L += ["", "Per subject: `analysis/per_subject.csv`. Per job: `<job>.json`, `histories/`, `predictions/`."]
    (out / "RESULTS_full_run.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
