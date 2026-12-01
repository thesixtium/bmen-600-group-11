"""v3 full run: one arm on one fold (target, repeat), session-1 data only, with a complete audit record.

Arms: the eight 64-unit arms of the v3 screen (models imported unchanged from screen_v3.py and screen_v3_spiking.py):
  raw_lstm64, raw_gru64, conv_lstm64, conv_gru64, raw_slstm64, raw_sgru64, conv_slstm64, conv_sgru64
Protocol, hypotheses and the planned analysis: PROTOCOL_full_run.md (fixed before the run).

What every job writes into results_full/ (see PROTOCOL_full_run.md section 5 for the reason of each item):
  <job>.json                 settings, fold definition, provenance (git commit, file hashes, data hash), environment,
                             times, kept epochs, metrics (accuracy, Cohen's kappa, macro-F1, confusion matrix) for the
                             kept model and for the last-epoch model, parameter counts, firing statistics (spiking arms)
  histories/<job>.csv.gz     one row per epoch and phase: learning rate, training and validation loss and accuracy,
                             largest gradient norm, share of clipped steps, seconds; epoch -1 = before any update
  predictions/<job>.json     labels and logits of the validation trials for the kept and the last-epoch model, and of
                             the target's 288 session-1 trials before fine-tuning: every metric can be recomputed
  weights/<job>.pt           kept weights after pretraining and after fine-tuning (not in git; hash in <job>.json)
  failed/<job>.json          written instead if the job raises: the error and the traceback
The target's session 2 is never loaded: build_variant_data reads session 1 only, and this script checks the sizes.

    python full_run.py run --arm conv_lstm64 --fold 1:0 [--out results_full]
    python full_run.py run --arm conv_lstm64 --fold 1:0 --shuffle-labels --out results_check     (sanity check)
    python full_run.py prepare        writes results_full/MANIFEST.json (planned jobs, code and data hashes, pip freeze)
    python full_run.py finalize       writes results_full/SHA256SUMS over every result file
"""
import argparse
import copy
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.dont_write_bytecode = True
import screen_v3 as G  # noqa: E402  (sets the deterministic flags)
import screen_v3_spiking as SP  # noqa: E402
from screen_v3 import V3, RSNN_TRAIN, _to_tensors, build_variant_data, get_fold, load_processed, set_dropout  # noqa: E402
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score  # noqa: E402

ARMS = ["conv_lstm64", "conv_gru64", "raw_lstm64", "raw_gru64", "conv_slstm64", "conv_sgru64", "raw_slstm64", "raw_sgru64"]
EXP = V3.parent                                     # experiments/
WT = EXP.parent                                     # the repository root
PIPE = EXP / "v1.4" / "code" / "src"
CODE_FILES = [V3 / "code" / "full_run.py", V3 / "code" / "screen_v3.py", V3 / "code" / "screen_v3_spiking.py",
              EXP / "v2.x" / "code" / "screen_v2x.py", EXP / "v1.5" / "code" / "screen_common.py"] + [PIPE / n for n in
              ("models.py", "training.py", "folds.py", "benchmark_config.py", "preprocess_data.py", "download_data.py")]
DATA_CACHE = EXP / "v1.5" / "code" / "cache" / "processed_v14.pkl"  # built by screen_common.py (not in the repository)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(WT), *args], capture_output=True, text=True).stdout.strip()


def provenance() -> dict:
    return {"git_commit": git("rev-parse", "HEAD"),
            "uncommitted_code_files": [l[3:] for l in git("status", "--porcelain", "--", "experiments/v3", "experiments/v2.x").splitlines()
                                       if l.endswith(".py")],
            "code_sha256": {str(p.relative_to(WT)): sha256(p) for p in CODE_FILES},
            "data_cache_sha256": sha256(DATA_CACHE),
            "dataset": "BCI Competition IV 2a (MOABB BNCI2014_001), preprocessed by the v1.4 pipeline code: 22 EEG channels, "
                       "4-40 Hz, 128 Hz, 0.5-2.5 s after the cue, values in microvolts"}


def environment() -> dict:
    smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    import moabb, scipy, sklearn, snntorch  # noqa: E401
    return {"python": platform.python_version(), "os": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "snntorch": snntorch.__version__, "moabb": moabb.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
            "gpu_driver_and_memory": smi, "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


@torch.no_grad()
def logits_of(model, X, batch_size):
    model.eval()
    return torch.cat([model(X[i:i + batch_size]) for i in range(0, len(X), batch_size)])


def metrics(logits: torch.Tensor, y: torch.Tensor) -> dict:
    yt, yp = y.cpu().numpy(), logits.argmax(1).cpu().numpy()
    return {"n": int(len(yt)), "loss": float(F.cross_entropy(logits, y)), "accuracy": float((yt == yp).mean()),
            "kappa": float(cohen_kappa_score(yt, yp)), "macro_f1": float(f1_score(yt, yp, average="macro", labels=[0, 1, 2, 3], zero_division=0)),
            "confusion_matrix_rows_true": confusion_matrix(yt, yp, labels=[0, 1, 2, 3]).tolist()}


def fit(model, train, val, *, phase, epochs, batch_size, learning_rate, dropout, seed, device, grad_clip_norm, rows):
    """The training loop of screen_v3.fit (itself the pipeline's training.fit: same seeding, shuffling, clipping and
    best-validation rule) with one history row per epoch appended to `rows`. Returns the kept state and its epoch;
    on return the model holds the LAST-epoch weights (the caller stores both)."""
    X_tr, y_tr = _to_tensors(train, device)
    X_va, y_va = _to_tensors(val, device)
    set_dropout(model, dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    shuffler = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    tl, ta = G.evaluate(model, X_tr, y_tr, batch_size)
    vl, va = G.evaluate(model, X_va, y_va, batch_size)
    rows.append([phase, -1, learning_rate, tl, ta, vl, va, "", "", 0.0])  # before any update, evaluation mode
    best_loss, best_state, best_epoch = float("inf"), copy.deepcopy(model.state_dict()), 0
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        te = time.perf_counter()
        model.train()
        order = torch.randperm(len(X_tr), generator=shuffler).to(device)
        running, hit, norms = 0.0, 0, []
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            out = model(X_tr[idx])
            loss = F.cross_entropy(out, y_tr[idx])
            optimizer.zero_grad()
            loss.backward()
            if grad_clip_norm is not None:
                norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)))  # norm before clipping
            optimizer.step()
            running += loss.item() * len(idx)
            hit += (out.argmax(1) == y_tr[idx]).sum().item()
        vl, va = G.evaluate(model, X_va, y_va, batch_size)
        rows.append([phase, epoch, learning_rate, running / len(X_tr), hit / len(X_tr), vl, va,
                     max(norms) if norms else "", sum(n > grad_clip_norm for n in norms) / len(norms) if norms else "",
                     time.perf_counter() - te])
        if vl < best_loss:
            best_loss, best_state, best_epoch = vl, copy.deepcopy(model.state_dict()), epoch
        if epoch % 100 == 0:
            print(f"  {phase} epoch {epoch}/{epochs} | val_loss {vl:.4f} val_acc {va:.3f} | elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    return best_state, best_epoch, time.perf_counter() - t0


HIST_HEAD = ["phase", "epoch", "learning_rate", "train_loss", "train_acc", "val_loss", "val_acc", "grad_norm_max_before_clipping",
             "clipped_step_fraction", "seconds"]


def run(arm: str, target: int, repeat: int, out_dir: Path, shuffle_labels: bool = False) -> None:
    job = f"{arm}_s{target}_r{repeat}"
    out = out_dir / f"{job}.json"
    if out.exists():
        print(f"skip {job} (done)")
        return
    for sub in ("histories", "predictions", "weights", "failed"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    cfg, device = RSNN_TRAIN, torch.device("cuda")
    started, t_start = datetime.now().astimezone().isoformat(timespec="seconds"), time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    processed = load_processed()
    fold = get_fold(processed, target, repeat)
    data = build_variant_data(processed, fold, "X", "v1.4")  # session 1 only
    if shuffle_labels:  # sanity check: training labels permuted, validation labels true -> the score must fall to chance
        from folds import Split
        from screen_common import ScreenData
        rng = np.random.default_rng(fold.seed)
        data = ScreenData(Split(data.pre_train.X, rng.permutation(data.pre_train.y)), data.pre_val,
                          Split(data.ft_train.X, rng.permutation(data.ft_train.y)), data.ft_val, data.target_s1)
    tr_idx, va_idx = sorted(fold.finetune_train_idx), sorted(fold.finetune_val_idx)
    assert len(data.target_s1.y) == 288 and len(tr_idx) + len(va_idx) == 288 and not set(tr_idx) & set(va_idx)
    assert target not in fold.pretrain_subjects and target not in fold.val_subjects and not set(fold.pretrain_subjects) & set(fold.val_subjects)
    spiking = arm in SP.ARMS
    torch.manual_seed(fold.seed)
    if spiking:
        front, unit, hidden = SP.ARMS[arm]
        model = SP.SpikingGatedNet(front, unit, hidden)
    else:
        front, unit, hidden, readout = G.ARMS[arm]
        model = G.GatedNet(front, unit, hidden, readout)
    model.set_input_stats(data.pre_train.X)  # pretraining trials only
    model.to(device)
    counts = lambda s: np.bincount(s.y, minlength=4).tolist()  # noqa: E731
    res = {"job": job, "arm": arm, "status": "completed", "target": target, "repeat": repeat,
           "training_labels_shuffled": shuffle_labels,
           "model": {"front_end": "EEGNet block 1 (ConvFrontEnd)" if front else "none (22 standardized channels)", "unit": unit,
                     "hidden": hidden, "readout": "mean spike rate" if spiking else readout, "steps": 64 if front else 256,
                     "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                     "params_per_tensor": {n: p.numel() for n, p in model.named_parameters()},
                     **({"threshold_start": SP.THRESHOLD, "surrogate": f"fast sigmoid, slope {SP.SLOPE}", "reset": "none"} if spiking else {})},
           "training": {"optimizer": "Adam (default betas and epsilon, no weight decay)", "learning_rate": cfg.learning_rate,
                        "batch_size": cfg.batch_size, "pretrain_epochs": cfg.pretrain_epochs, "finetune_epochs": cfg.finetune_epochs,
                        "pretrain_dropout": cfg.pretrain_dropout, "finetune_dropout": cfg.finetune_dropout,
                        "grad_clip_norm": cfg.grad_clip_norm, "loss": "cross-entropy",
                        "selection": "epoch with the lowest validation loss, per phase"},
           "fold": {"seed": fold.seed, "finetune_seed": fold.seed + 1, "pretrain_subjects": list(fold.pretrain_subjects),
                    "pretrain_validation_subjects": list(fold.val_subjects),
                    "n_trials": {s: int(len(getattr(data, s).y)) for s in ("pre_train", "pre_val", "ft_train", "ft_val", "target_s1")},
                    "class_counts": {s: counts(getattr(data, s)) for s in ("pre_train", "pre_val", "ft_train", "ft_val")},
                    "finetune_train_idx": tr_idx, "finetune_val_idx": va_idx, "sessions_used": ["session 1 (0train)"]},
           "provenance": provenance(), "environment": environment()}
    if spiking:
        res["firing_at_init"] = SP.firing(model, data.pre_train, device)
        res["grad_norms_at_init"] = SP.grad_norms(model, data.pre_train, device)
    rows = []
    common = dict(batch_size=cfg.batch_size, learning_rate=cfg.learning_rate, device=device, grad_clip_norm=cfg.grad_clip_norm, rows=rows)
    print(f"[{job}] pretraining", flush=True)
    pre_state, pre_best, pre_s = fit(model, data.pre_train, data.pre_val, phase="pretrain", epochs=cfg.pretrain_epochs,
                                     dropout=cfg.pretrain_dropout, seed=fold.seed, **common)
    model.load_state_dict(pre_state)  # fine-tuning starts from the kept pretraining weights
    X = {s: _to_tensors(getattr(data, s), device) for s in ("pre_train", "pre_val", "ft_train", "ft_val", "target_s1")}
    L = {"pretrained_kept": {s: logits_of(model, X[s][0], cfg.batch_size) for s in ("pre_train", "pre_val", "target_s1", "ft_val")}}
    print(f"[{job}] fine-tuning", flush=True)
    ft_state, ft_best, ft_s = fit(model, data.ft_train, data.ft_val, phase="finetune", epochs=cfg.finetune_epochs,
                                  dropout=cfg.finetune_dropout, seed=fold.seed + 1, **common)
    L["finetuned_last_epoch"] = {s: logits_of(model, X[s][0], cfg.batch_size) for s in ("ft_train", "ft_val")}
    model.load_state_dict(ft_state)
    L["finetuned_kept"] = {s: logits_of(model, X[s][0], cfg.batch_size) for s in ("ft_train", "ft_val")}
    res["kept_epoch"] = {"pretrain": pre_best, "finetune": ft_best}
    res["metrics"] = {state: {s: metrics(lg, X[s][1]) for s, lg in d.items()} for state, d in L.items()}
    for k, (state, s) in {"pre_pre_train": ("pretrained_kept", "pre_train"), "pre_pre_val": ("pretrained_kept", "pre_val"),
                          "pre_target_s1": ("pretrained_kept", "target_s1"), "pre_ft_val": ("pretrained_kept", "ft_val"),
                          "ft_ft_train": ("finetuned_kept", "ft_train"), "ft_ft_val": ("finetuned_kept", "ft_val"),
                          "ft_ft_val_last_epoch": ("finetuned_last_epoch", "ft_val")}.items():
        res[k] = res["metrics"][state][s]["accuracy"]  # the names used by the screens
    if spiking:
        res["firing_after_finetuning"] = SP.firing(model, data.ft_train, device)
        res["threshold_after_finetuning"] = float(model.cell.threshold if unit == "slstm" else model.threshold)
    losses = [v for r in rows for v in (r[3], r[5])]
    weights = out_dir / "weights" / f"{job}.pt"
    torch.save({"pretrained": pre_state, "finetuned": ft_state}, weights)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(HIST_HEAD)
    w.writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in r] for r in rows])
    with gzip.GzipFile(out_dir / "histories" / f"{job}.csv.gz", "wb", mtime=0) as f:
        f.write(buf.getvalue().encode())
    r4 = lambda t: [[round(float(v), 4) for v in row] for row in t.cpu().tolist()]  # noqa: E731
    (out_dir / "predictions" / f"{job}.json").write_text(json.dumps({
        "job": job, "classes": "0 to 3, label order of the v1.4 pipeline", "ft_val_labels": X["ft_val"][1].cpu().tolist(),
        "ft_val_logits_finetuned_kept": r4(L["finetuned_kept"]["ft_val"]),
        "ft_val_logits_finetuned_last_epoch": r4(L["finetuned_last_epoch"]["ft_val"]),
        "ft_val_logits_pretrained_kept": r4(L["pretrained_kept"]["ft_val"]),
        "target_s1_labels": X["target_s1"][1].cpu().tolist(), "target_s1_logits_pretrained_kept": r4(L["pretrained_kept"]["target_s1"])}))
    res.update(largest_loss=max(losses) if all(math.isfinite(v) for v in losses) else "non-finite",
               non_finite_loss=not all(math.isfinite(v) for v in losses),
               times={"started": started, "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
                      "pretrain_seconds": round(pre_s, 1), "finetune_seconds": round(ft_s, 1),
                      "total_seconds": round(time.perf_counter() - t_start, 1)},
               gpu_peak_memory_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
               files={"history": f"histories/{job}.csv.gz", "predictions": f"predictions/{job}.json",
                      "weights": f"weights/{job}.pt", "weights_sha256": sha256(weights), "weights_bytes": weights.stat().st_size,
                      "log": f"../logs/full_{job}.txt"})
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"job": job, "ft_ft_val": res["ft_ft_val"], "kappa": round(res["metrics"]["finetuned_kept"]["ft_val"]["kappa"], 3),
                      "kept_epoch": res["kept_epoch"], "seconds": res["times"]["total_seconds"]}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "prepare", "finalize"))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--fold")
    ap.add_argument("--out", default="results_full")
    ap.add_argument("--shuffle-labels", action="store_true", help="label-shuffle sanity check; use with --out results_check")
    a = ap.parse_args()
    if a.shuffle_labels and a.out == "results_full":
        sys.exit("a label-shuffle job must not write into results_full: add --out results_check")
    out_dir = V3 / a.out
    out_dir.mkdir(exist_ok=True)
    if a.cmd == "prepare":
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
        (out_dir / "MANIFEST.json").write_text(json.dumps({
            "written": datetime.now().astimezone().isoformat(timespec="seconds"), "arms": ARMS,
            "folds": "targets 1 to 9 x repeats 0 to 9 (90 per arm, 720 jobs)", "protocol_sha256": sha256(V3 / "PROTOCOL_full_run.md"),
            "provenance": provenance(), "environment": environment(), "pip_freeze": freeze}, indent=1))
        print("MANIFEST.json written")
    elif a.cmd == "finalize":
        files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
        (out_dir / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out_dir)}\n" for p in files))
        print(f"SHA256SUMS over {len(files)} files")
    else:
        target, repeat = map(int, a.fold.split(":"))
        try:
            run(a.arm, target, repeat, out_dir, a.shuffle_labels)
        except Exception as e:  # the failure is recorded, not hidden
            (out_dir / "failed").mkdir(parents=True, exist_ok=True)
            (out_dir / "failed" / f"{a.arm}_s{target}_r{repeat}.json").write_text(json.dumps(
                {"job": f"{a.arm}_s{target}_r{repeat}", "status": "failed", "error": repr(e), "traceback": traceback.format_exc(),
                 "time": datetime.now().astimezone().isoformat(timespec="seconds")}, indent=1))
            raise


if __name__ == "__main__":
    main()
