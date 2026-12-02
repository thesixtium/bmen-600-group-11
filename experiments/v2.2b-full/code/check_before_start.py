"""Checks of PROTOCOL.md section 6 that run before the start. Outputs go to results_check/<check>/, never to results/.
Every check deletes its own output folder first, so a printed value always comes from the code as it is now.

  reproduce       one job (frozen_rsnn64, target 1, repeat 0) with the full-run script must equal the 9-fold screen, and
                  the starting loss must be near ln 4. Prints the main fields of the record.
  shuffle-chain   label-shuffle test of the WHOLE chain on 9 folds (targets 1 to 9, repeat 0): the training labels are
                  permuted, an EEGNet is trained on them in the job, the frozen block comes from that EEGNet, and the
                  recurrent layer is trained on the same permuted labels. Validation labels stay true.
                  Pass rule (PROTOCOL.md section 6): the pooled last-epoch hits over 9 x 58 = 522 trials are below the
                  binomial threshold (p = 0.25, alpha = 0.05).
  shuffle-layer   the first version of the test on folds 1, 3 and 9: only the recurrent layer sees permuted labels, the
                  block is the v1 block trained on the TRUE labels. Kept for the record; PROTOCOL.md section 6.1
                  explains why it is not a valid chance test for this model.
"""
import gzip
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from scipy.stats import binom

HERE = Path(__file__).resolve().parents[1]  # experiments/v2.2b-full/: results, logs and checks are written here
PY = sys.executable
CHK = HERE / "results_check"
THRESHOLD_58 = int(binom.isf(0.05, 58, 0.25)) + 1  # smallest count with P(X >= count) <= 0.05: 21


def jobs(out: str, folds, *extra, parallel: int = 3) -> None:
    """Runs frozen_rsnn64 on the folds, `parallel` at a time, into a fresh results_check/<out>/."""
    shutil.rmtree(CHK / out, ignore_errors=True)
    todo = list(folds)
    while todo:
        batch, todo = todo[:parallel], todo[parallel:]
        procs = [subprocess.Popen([PY, "-B", "-u", "code/full_run_frozen.py", "run", "--arm", "frozen_rsnn64", "--fold", f"{t}:0",
                                   "--out", f"results_check/{out}", *extra], cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                 for t in batch]
        for p in procs:
            err = p.communicate()[1]
            if p.returncode:
                sys.exit(err.decode()[-3000:])


def shuffle_report(out: str, folds) -> list[int]:
    hits = []
    for t in folds:
        d = json.load(open(CHK / out / f"frozen_rsnn64_s{t}_r0.json"))
        last, kept = round(d["ft_ft_val_last_epoch"] * 58), round(d["ft_ft_val"] * 58)
        hits.append(last)
        print(f"s{t} r0 | labels shuffled: {d['training_labels_shuffled']} | last epoch {last}/58 = {last / 58:.3f} "
              f"{'AT OR ABOVE' if last >= THRESHOLD_58 else 'below'} {THRESHOLD_58}/58 | kept {kept}/58 = {kept / 58:.3f} | "
              f"EEGNet of the job {d['eegnet_ft_val']:.3f} | before fine-tuning {round(d['pre_target_s1'] * 288)}/288")
    return hits


cmd = sys.argv[1] if len(sys.argv) > 1 else ""
if cmd == "reproduce":
    jobs("reproduce", [1])
    a = json.load(open(CHK / "reproduce" / "frozen_rsnn64_s1_r0.json"))
    s = json.load(open(HERE.parent / "v2.x" / "results" / "frozen_rsnn64_s1_r0.json"))
    failed = []  # the check FAILS (exit 1) on any of these; it does not only print
    for k in ("ft_ft_val", "ft_ft_train", "pre_target_s1"):
        print(f"{k}: full-run script {a[k]:.4f}, screen {s[k]:.4f}, equal {a[k] == s[k]}")
        if a[k] != s[k]:
            failed.append(f"{k} differs from the screen")
    epochs_equal = (a["kept_epoch"]["pretrain"], a["kept_epoch"]["finetune"]) == (s["pretrain_best_epoch"], s["finetune_best_epoch"])
    print("kept epochs:", a["kept_epoch"], "screen:", (s["pretrain_best_epoch"], s["finetune_best_epoch"]), "equal", epochs_equal)
    if not epochs_equal:
        failed.append("kept epochs differ from the screen")
    print(f"last-epoch accuracy {a['ft_ft_val_last_epoch']:.4f} | EEGNet reference on the same trials {a['eegnet_ft_val']:.4f}")
    print("frozen block:", a["frozen_block"]["checkpoint_sha256"][:12], a["frozen_block"]["fold_equal_to_v1"])
    print("v1 history check:", {k: f"{v['abs_difference']:.2e}" for k, v in a["frozen_block"]["v1_history_check"].items()})
    print("array content check:", a["fold"]["array_content_check"]["trials_shared_between_splits"])
    print("firing before training:", a["firing_at_init"], "| after fine-tuning:", a["firing_after_finetuning"])
    print("uncommitted code files:", a["provenance"]["uncommitted_code_files"], "| code files hashed:", len(a["provenance"]["code_sha256"]))
    h = gzip.open(CHK / "reproduce" / "histories" / "frozen_rsnn64_s1_r0.csv.gz", "rt").read().splitlines()
    first = dict(zip(h[0].split(","), h[1].split(",")))
    print(f"starting loss (epoch -1): train {first['train_loss']}, validation {first['val_loss']}, ln 4 = {math.log(4):.3f}; history rows {len(h) - 1}")
    print(f"weights {a['files']['weights_bytes']} bytes | job seconds {a['times']['total_seconds']}")
    for name in ("train_loss", "val_loss"):
        if abs(float(first[name]) - math.log(4)) > 0.1:
            failed.append(f"starting {name} {first[name]} is not within 0.1 of ln 4")
    print("PASS" if not failed else "FAIL: " + "; ".join(failed))
    sys.exit(1 if failed else 0)
elif cmd == "shuffle-chain":
    folds = range(1, 10)
    jobs("shuffle_chain", folds, "--shuffle-labels", "chain")
    hits = shuffle_report("shuffle_chain", folds)
    n = 58 * len(hits)
    limit = int(binom.isf(0.05, n, 0.25)) + 1
    print(f"pooled last-epoch hits {sum(hits)}/{n} = {sum(hits) / n:.3f} | smallest significant count {limit}/{n} = {limit / n:.3f} | "
          f"P(X >= hits) = {binom.sf(sum(hits) - 1, n, 0.25):.4f} | folds at or above {THRESHOLD_58}/58: {sum(h >= THRESHOLD_58 for h in hits)} of {len(hits)} "
          f"(expected by chance {len(hits) * binom.sf(THRESHOLD_58 - 1, 58, 0.25):.2f})")
    print("PASS" if sum(hits) < limit else "FAIL")
    sys.exit(0 if sum(hits) < limit else 1)
elif cmd == "shuffle-layer":
    jobs("shuffle_layer", (1, 3, 9), "--shuffle-labels", "layer")
    shuffle_report("shuffle_layer", (1, 3, 9))
else:
    sys.exit(__doc__)
