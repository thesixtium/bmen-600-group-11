"""v2.2b full run: EEGNet block 1 copied from the trained EEGNet of the same fold and frozen, followed by a trained
recurrent layer. One arm on one fold (target, repeat), session-1 data only, with the complete audit record of the
v3 full run. Protocol, hypotheses and planned analysis: PROTOCOL.md (fixed before the run).

Arms
  frozen_rsnn64   frozen EEGNet block 1 -> 64 recurrent LIF neurons (spiking), 64 steps
  frozen_rnn64    frozen EEGNet block 1 -> 64 recurrent ELU units (non-spiking twin)
Model classes: FrozenFrontNet of ../../v2.x/code/screen_v2x_frozen.py with RecurrentLIFNet / RecurrentELUNet of the
v1.4 pipeline, unchanged. The training loop (fit), the metrics, the hashing and the environment record are imported
from ../../v3/code/full_run.py. The assembly of the job record in run() follows FR.run and is adapted to the frozen block;
../../v3/code/full_run.py itself is not edited, so that it stays identical to the hashes stored in the v3 run records.

EEGNet weights: the v1 run (20261029_141407), checkpoints/ann/s<T>_r<R>.pt with "pretrained" and "finetuned".
Phase-matched: pretraining uses the block of the PRETRAINED EEGNet (other subjects only), fine-tuning the block of the
FINE-TUNED EEGNet (target's 80 % split). Every job checks that the v1 fold (seed, subjects, 80 % and 20 % trial
indices) equals the fold used here, records the checkpoint's SHA-256, and scores the checkpoint's own EEGNet on the
same trials as the paired reference (no training of EEGNet).

Per job, in results/: <job>.json (record), histories/<job>.csv.gz, predictions/<job>.json (labels and logits of the
recurrent model AND of the reference EEGNet), weights/<job>.pt (trained recurrent layer and readout; the frozen block
is identified by the checkpoint hash), manifests/<job>.csv (split manifest written from the arrays the job uses, for
the split audit), failed/<job>.json on an exception.
The target's session 2 is never loaded: build_variant_data reads session 1 only, and the job checks the sizes.

    python full_run_frozen.py run --arm frozen_rsnn64 --fold 1:0 [--out results]
    python full_run_frozen.py run --arm frozen_rsnn64 --fold 1:0 --shuffle-labels chain --out results_check/chain
        sanity check, never in results/. "chain": the labels are permuted for the whole chain, so an EEGNet is trained in
        the job on the permuted labels and the frozen block comes from it. "layer": only the recurrent layer sees
        permuted labels and the block is the v1 block trained on the TRUE labels (kept for the record: PROTOCOL.md 6.1
        explains why this version is not a valid chance test).
    python full_run_frozen.py prepare      MANIFEST.json, PACKAGES.txt, split audit of all 90 folds (no training)
    python full_run_frozen.py finalize     SHA256SUMS over every result file
"""
import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # experiments/v2.2b-full/: results, logs and checks are written here
sys.path.insert(0, str(HERE.parent / "v3" / "code"))
sys.dont_write_bytecode = True
import full_run as FR  # noqa: E402  (imports screen_v3: deterministic GPU settings, data access)
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(HERE.parent / "v2.x" / "code"))
import screen_v2x_frozen  # noqa: E402
from screen_v2x_frozen import FrozenFrontNet  # noqa: E402
from benchmark_config import ANN_TRAIN, EEGNET_CFG, RNN_CFG, RSNN_CFG, RSNN_TRAIN  # noqa: E402
from models import EEGNet, RecurrentELUNet, RecurrentLIFNet  # noqa: E402
from screen_v3 import N_MAPS, _to_tensors, build_variant_data, get_fold, load_processed  # noqa: E402
from training import pretrain_then_finetune  # noqa: E402  (the pipeline's EEGNet training, label-shuffle check only)

ARMS = {"frozen_rsnn64": ("lif", 64), "frozen_rnn64": ("elu", 64)}
V1_RUN = HERE.parent / "v1" / "results" / "20261029_141407"
# the EEGNet checkpoints of the v1 run, at their place in this repository; screen_v2x_frozen.py reads them through its CKPT
CKPT = screen_v2x_frozen.CKPT = V1_RUN / "checkpoints" / "ann"
V1_FOLDS = V1_RUN / "folds.json"
SKILL = HERE / "code" / "audit_tools"  # sanity.py and split_audit.py: not in this repository (PROVENANCE.md)
V1_HIST = V1_RUN / "histories" / "ann"
# The code identity of this run: the v3 files, the files of this arm, the launcher, and the two audit-tool scripts
# used for the split manifest and the split audit. FR.provenance() hashes this list.
OWN_CODE = [HERE / "code" / "full_run_frozen.py", HERE.parent / "v2.x" / "code" / "screen_v2x_frozen.py", HERE / "code" / "run_full.sh"]
FR.CODE_FILES = FR.CODE_FILES + OWN_CODE + [SKILL / "sanity.py", SKILL / "split_audit.py"]


def provenance() -> dict:
    """FR.provenance() with two changes. The audit-tool scripts live outside the repository, so their hash keys are
    shortened to the file name. "uncommitted_code_files" lists only files that define the training (the hashed code
    files inside the repository) and counts an untracked file as uncommitted; an edit of the analysis script during
    the run is therefore not flagged. A file outside the repository is identified by its hash only."""
    p = FR.provenance()
    p["code_sha256"] = {(Path(k).name + " (audit tool)" if "audit_tools" in k else k): v for k, v in p["code_sha256"].items()}
    tracked_here = [str(f.relative_to(FR.WT)) for f in FR.CODE_FILES if f.is_relative_to(FR.WT)]
    status = subprocess.run(["git", "-C", str(FR.WT), "status", "--porcelain", "--untracked-files=all", "--", *tracked_here],
                            capture_output=True, text=True).stdout
    p["uncommitted_code_files"] = [line[3:] for line in status.splitlines() if line.strip()]  # "XY path": no strip before the cut
    return p


def v1_fold(target: int, repeat: int) -> dict:
    return next(f for f in json.loads(V1_FOLDS.read_text())["folds"] if f["target"] == target and f["repeat"] == repeat)


def fold_matches_v1(fold) -> dict:
    v = v1_fold(fold.target, fold.repeat)
    checks = {"seed": v["seed"] == fold.seed,
              "pretrain_subjects": sorted(v["pretrain_subjects"]) == sorted(fold.pretrain_subjects),
              "validation_subjects": sorted(v["val_subjects"]) == sorted(fold.val_subjects),
              "finetune_train_idx": sorted(v["finetune_train_idx"]) == sorted(fold.finetune_train_idx),
              "finetune_val_idx": sorted(v["finetune_val_idx"]) == sorted(fold.finetune_val_idx)}
    return checks


def write_split_manifest(fold, path: Path) -> str:
    """One row per trial and split, in the row order of the arrays. Groups = subjects; trials = subject + index of
    the trial in that subject's session 1. The target is in fine-tuning training and validation by design (calibration
    on the target), so the audit runs with --allow-shared-groups; trials must still be disjoint.
    The rows come from the fold definition (every pretraining subject gives all 288 trials of session 1). run() ties
    them to the arrays it trains on: the array sizes and the fine-tuning arrays are asserted there, and
    array_content_check() compares the arrays by content, independent of any index."""
    sys.path.insert(0, str(SKILL))
    import sanity  # noqa: E402
    split, groups, trials = [], [], []
    for name, subjects in (("pretrain_train", fold.pretrain_subjects), ("pretrain_val", fold.val_subjects)):
        for s in subjects:
            for i in range(288):
                split.append(name), groups.append(f"S{s}"), trials.append(f"S{s}_session1_trial{i}")
    for name, idx in (("finetune_train", fold.finetune_train_idx), ("finetune_val", fold.finetune_val_idx)):
        for i in idx:
            split.append(name), groups.append(f"S{fold.target}"), trials.append(f"S{fold.target}_session1_trial{i}")
    n = len(split)
    path.parent.mkdir(parents=True, exist_ok=True)
    return sanity.write_manifest(path, split, groups, trials, [0] * n, [255] * n)


def array_content_check(data) -> dict:
    """Leak check on the arrays themselves: every trial is hashed by its values (22 x 256 numbers), and no hash may
    occur in two splits or twice in one split. The pretraining arrays must also share no trial with ANY of the target's
    288 session-1 trials. Independent of the fold indices and of the manifest. Stops the job on a violation."""
    h = {s: [hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest() for x in getattr(data, s).X]
         for s in ("pre_train", "pre_val", "ft_train", "ft_val", "target_s1")}
    names = ("pre_train", "pre_val", "ft_train", "ft_val")
    shared = {f"{a} & {b}": len(set(h[a]) & set(h[b])) for i, a in enumerate(names) for b in names[i + 1:]}
    shared.update({f"{a} & target_s1": len(set(h[a]) & set(h["target_s1"])) for a in ("pre_train", "pre_val")})
    repeated = {s: len(h[s]) - len(set(h[s])) for s in names}
    assert not any(shared.values()) and not any(repeated.values()), f"a trial is in two splits or repeated: {shared} {repeated}"
    assert set(h["ft_train"]) | set(h["ft_val"]) == set(h["target_s1"]), "the fine-tuning arrays are not the target's session 1"
    return {"method": "SHA-1 of the values of every trial", "trials_hashed": {s: len(h[s]) for s in h},
            "trials_shared_between_splits": shared, "trials_repeated_within_a_split": repeated}


def v1_history_check(target: int, repeat: int, reference: dict) -> dict:
    """Ties the v1 checkpoint to the data of this job: the validation loss that the v1 run logged at the kept epoch
    of each phase must equal the loss of the checkpoint's EEGNet computed here on this job's validation arrays.
    Equal losses mean the same weights, the same trials and the same preprocessing. Tolerance 1e-4 (batch arithmetic)."""
    hist = json.loads((V1_HIST / f"s{target}_r{repeat}.json").read_text())
    out = {}
    for phase, state, split in (("pretrain", "pretrained", "pre_val"), ("finetune", "finetuned", "ft_val")):
        kept = hist[phase][0]["best_epoch"]
        logged = next(e["val_loss"] for e in hist[phase] if e["epoch"] == kept)
        here = reference[state][split]["loss"]
        out[phase] = {"v1_kept_epoch": kept, "v1_logged_validation_loss": logged, "validation_loss_here": here, "abs_difference": abs(logged - here)}
        assert abs(logged - here) < 1e-4, f"the v1 EEGNet does not give its logged validation loss on this job's data: {out}"
    return out


@torch.no_grad()
def spike_rates(model: FrozenFrontNet, X: torch.Tensor) -> torch.Tensor:
    """Mean spike rate of every LIF neuron over trials and steps, read from the model's own forward pass: the input of
    the readout dropout of RecurrentLIFNet is spike_count / n_steps per trial and neuron. No second copy of the
    neuron equations."""
    seen = []
    hook = model.recurrent_net.dropout.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
    try:
        model(X)
    finally:
        hook.remove()
    return seen[0].mean(0)


def firing(model, split, device) -> dict:
    model.eval()
    r = spike_rates(model, torch.from_numpy(split.X[:256]).to(device))
    return {"median_rate": float(r.median()), "frac_silent": float((r < 0.005).float().mean()),
            "frac_saturated": float((r > 0.5).float().mean())}


def train_eegnet_on_permuted_labels(data, fold, device, rows) -> tuple[dict, dict]:
    """Label-shuffle check of the whole chain. Trains a new EEGNet on `data` (whose training labels the caller has
    permuted) with the pipeline's OWN function pretrain_then_finetune and ANN_TRAIN, exactly as benchmark.py trains the
    EEGNet of a fold: same seed order, epochs, dropout, learning rate, batch size and the max-norm limits applied after
    every step (training.fit calls model.apply_max_norm; the v3 loop FR.fit does not, so it is not used here).
    Returns the kept states in the layout of a v1 checkpoint, plus the kept epochs. The kept epochs are selected on the
    validation splits with their TRUE labels, as in the real chain. The loss history goes into `rows`."""
    torch.manual_seed(fold.seed)
    eeg = EEGNet(EEGNET_CFG)
    outcome = pretrain_then_finetune(eeg, data, ANN_TRAIN, fold.seed, device)
    for phase, hist in (("eegnet_pretrain", outcome.pretrain_history), ("eegnet_finetune", outcome.finetune_history)):
        rows += [[phase, e["epoch"], ANN_TRAIN.learning_rate, e["train_loss"], "", e["val_loss"], "", "", "", ""] for e in hist]
    kept = {"pretrain": outcome.pretrain_history[0]["best_epoch"], "finetune": outcome.finetune_history[0]["best_epoch"]}
    return {"pretrained": outcome.pretrained_state, "finetuned": outcome.finetuned_state}, kept


def run(arm: str, target: int, repeat: int, out_dir: Path, shuffle_labels: str = "") -> None:
    """One job. `shuffle_labels`: "" for a real job, "layer" or "chain" for the two sanity checks (module docstring)."""
    job = f"{arm}_s{target}_r{repeat}"
    out = out_dir / f"{job}.json"
    if out.exists():
        print(f"skip {job} (done)")
        return
    for sub in ("histories", "predictions", "weights", "manifests", "failed"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    cfg, device = RSNN_TRAIN, torch.device("cuda")
    started, t_start = datetime.now().astimezone().isoformat(timespec="seconds"), time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    processed = load_processed()
    fold = get_fold(processed, target, repeat)
    data = build_variant_data(processed, fold, "X", "v1.4")  # session 1 only
    if shuffle_labels:  # sanity check: training labels permuted, validation labels true
        from folds import Split
        from screen_common import ScreenData
        rng = np.random.default_rng(fold.seed)
        data = ScreenData(Split(data.pre_train.X, rng.permutation(data.pre_train.y)), data.pre_val,
                          Split(data.ft_train.X, rng.permutation(data.ft_train.y)), data.ft_val, data.target_s1)
    tr_idx, va_idx = list(fold.finetune_train_idx), list(fold.finetune_val_idx)
    # the saved labels and logits are in array order: it must be the order of the recorded (ascending) trial indices
    assert tr_idx == sorted(tr_idx) and va_idx == sorted(va_idx), "trial indices are not in ascending order"
    assert len(data.target_s1.y) == 288 and len(tr_idx) + len(va_idx) == 288 and not set(tr_idx) & set(va_idx)
    # the arrays the job trains and scores on are exactly the recorded trials of the target's session 1
    assert np.array_equal(data.ft_val.X, data.target_s1.X[va_idx]) and np.array_equal(data.ft_val.y, data.target_s1.y[va_idx])
    assert np.array_equal(data.ft_train.X, data.target_s1.X[tr_idx])
    assert len(data.pre_train.y) == 288 * len(fold.pretrain_subjects) and len(data.pre_val.y) == 288 * len(fold.val_subjects)
    assert target not in fold.pretrain_subjects and target not in fold.val_subjects and not set(fold.pretrain_subjects) & set(fold.val_subjects)
    v1_checks = fold_matches_v1(fold)
    assert all(v1_checks.values()), f"the v1 EEGNet checkpoint was trained on another fold: {v1_checks}"
    content_check = array_content_check(data)
    manifest_sha = write_split_manifest(fold, out_dir / "manifests" / f"{job}.csv")
    ckpt_path = CKPT / f"s{target}_r{repeat}.pt"
    rows = []  # per-epoch history of every training phase of the job
    if shuffle_labels == "chain":
        ckpt, eegnet_kept = train_eegnet_on_permuted_labels(data, fold, device, rows)
        block_source = {"source_run": "EEGNet trained in THIS job on the permuted labels by the pipeline's pretrain_then_finetune (ANN_TRAIN); the v1 checkpoint is not used",
                        "eegnet_kept_epoch": eegnet_kept}
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        block_source = {"source_run": "v1 run 20261029_141407", "checkpoint": f"checkpoints/ann/s{target}_r{repeat}.pt",
                        "checkpoint_sha256": FR.sha256(ckpt_path)}

    # paired reference: the checkpoint's own EEGNet on the same trials (no training)
    X = {s: _to_tensors(getattr(data, s), device) for s in ("pre_train", "pre_val", "ft_train", "ft_val", "target_s1")}
    eeg = EEGNet(EEGNET_CFG).to(device)
    eeg.load_state_dict(ckpt["finetuned"])
    L_eeg = {"finetuned": {s: FR.logits_of(eeg, X[s][0], cfg.batch_size) for s in ("ft_train", "ft_val")}}
    eeg.load_state_dict(ckpt["pretrained"])
    L_eeg["pretrained"] = {s: FR.logits_of(eeg, X[s][0], cfg.batch_size) for s in ("pre_val", "target_s1", "ft_val")}
    del eeg
    eegnet_reference = {state: {s: FR.metrics(lg, X[s][1]) for s, lg in d.items()} for state, d in L_eeg.items()}
    if shuffle_labels != "chain":  # the v1 checkpoint is in use: prove it belongs to this job's data BEFORE training
        block_source["v1_history_check"] = v1_history_check(target, repeat, eegnet_reference)

    kind, hidden = ARMS[arm]
    torch.manual_seed(fold.seed)  # same construction order as the 9-fold screen (screen_v2x_frozen.py)
    rec = RecurrentELUNet(N_MAPS, hidden, 4, RNN_CFG) if kind == "elu" else RecurrentLIFNet(N_MAPS, hidden, 4, RSNN_CFG)
    model = FrozenFrontNet(rec).to(device)
    model.load_block(ckpt["pretrained"], device)
    res = {"job": job, "arm": arm, "status": "completed", "target": target, "repeat": repeat, "training_labels_shuffled": shuffle_labels or False,
           "model": {"front_end": "EEGNet block 1 (conv1, bn1, depthwise, bn2, ELU, pool1), frozen, evaluation mode, copied from "
                                   + ("an EEGNet trained in this job on the permuted labels" if shuffle_labels == "chain" else "the v1 EEGNet of the same fold"),
                     "recurrent": "RecurrentLIFNet (LIF, spiking)" if kind == "lif" else "RecurrentELUNet (ELU, non-spiking)", "hidden": hidden,
                     "readout": "mean spike rate" if kind == "lif" else "mean activity", "steps": 64,
                     "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                     "params_per_tensor": {n: p.numel() for n, p in model.named_parameters()},
                     **({"beta": RSNN_CFG.beta, "threshold": RSNN_CFG.threshold, "surrogate_slope": RSNN_CFG.surrogate_slope} if kind == "lif" else {})},
           "frozen_block": {**block_source, "v1_config_sha256": FR.sha256(V1_RUN / "config.json"),
                            "v1_folds_sha256": FR.sha256(V1_FOLDS), "fold_equal_to_v1": v1_checks,
                            "phase_matching": "pretrained block in pretraining, fine-tuned block in fine-tuning"},
           "training": {"optimizer": "Adam (default betas and epsilon, no weight decay)", "learning_rate": cfg.learning_rate,
                        "batch_size": cfg.batch_size, "pretrain_epochs": cfg.pretrain_epochs, "finetune_epochs": cfg.finetune_epochs,
                        "pretrain_dropout": cfg.pretrain_dropout, "finetune_dropout": cfg.finetune_dropout, "grad_clip_norm": cfg.grad_clip_norm,
                        "loss": "cross-entropy", "selection": "epoch with the lowest validation loss, per phase"},
           "fold": {"seed": fold.seed, "finetune_seed": fold.seed + 1, "pretrain_subjects": list(fold.pretrain_subjects),
                    "pretrain_validation_subjects": list(fold.val_subjects),
                    "n_trials": {s: int(len(getattr(data, s).y)) for s in ("pre_train", "pre_val", "ft_train", "ft_val", "target_s1")},
                    "class_counts": {s: np.bincount(getattr(data, s).y, minlength=4).tolist() for s in ("pre_train", "pre_val", "ft_train", "ft_val")},
                    "finetune_train_idx": tr_idx, "finetune_val_idx": va_idx, "sessions_used": ["session 1 (0train)"],
                    "split_manifest": f"manifests/{job}.csv", "split_manifest_sha256": manifest_sha, "array_content_check": content_check},
           "provenance": provenance(), "environment": FR.environment()}
    if kind == "lif":
        res["firing_at_init"] = firing(model, data.pre_train, device)
    common = dict(batch_size=cfg.batch_size, learning_rate=cfg.learning_rate, device=device, grad_clip_norm=cfg.grad_clip_norm, rows=rows)
    print(f"[{job}] pretraining", flush=True)
    pre_state, pre_best, pre_s = FR.fit(model, data.pre_train, data.pre_val, phase="pretrain", epochs=cfg.pretrain_epochs,
                                        dropout=cfg.pretrain_dropout, seed=fold.seed, **common)
    model.load_state_dict(pre_state)
    L = {"pretrained_kept": {s: FR.logits_of(model, X[s][0], cfg.batch_size) for s in ("pre_train", "pre_val", "target_s1", "ft_val")}}
    model.load_block(ckpt["finetuned"], device)
    print(f"[{job}] fine-tuning", flush=True)
    ft_state, ft_best, ft_s = FR.fit(model, data.ft_train, data.ft_val, phase="finetune", epochs=cfg.finetune_epochs,
                                     dropout=cfg.finetune_dropout, seed=fold.seed + 1, **common)
    L["finetuned_last_epoch"] = {s: FR.logits_of(model, X[s][0], cfg.batch_size) for s in ("ft_train", "ft_val")}
    model.load_state_dict(ft_state)
    L["finetuned_kept"] = {s: FR.logits_of(model, X[s][0], cfg.batch_size) for s in ("ft_train", "ft_val")}
    res["kept_epoch"] = {"pretrain": pre_best, "finetune": ft_best}
    res["metrics"] = {state: {s: FR.metrics(lg, X[s][1]) for s, lg in d.items()} for state, d in L.items()}
    res["eegnet_reference"] = eegnet_reference
    for k, (state, s) in {"pre_pre_train": ("pretrained_kept", "pre_train"), "pre_pre_val": ("pretrained_kept", "pre_val"),
                          "pre_target_s1": ("pretrained_kept", "target_s1"), "pre_ft_val": ("pretrained_kept", "ft_val"),
                          "ft_ft_train": ("finetuned_kept", "ft_train"), "ft_ft_val": ("finetuned_kept", "ft_val"),
                          "ft_ft_val_last_epoch": ("finetuned_last_epoch", "ft_val")}.items():
        res[k] = res["metrics"][state][s]["accuracy"]
    res["eegnet_ft_val"] = res["eegnet_reference"]["finetuned"]["ft_val"]["accuracy"]
    if kind == "lif":
        res["firing_after_finetuning"] = firing(model, data.ft_train, device)
    losses = [v for r in rows for v in (r[3], r[5])]
    weights = out_dir / "weights" / f"{job}.pt"
    torch.save({"pretrained": pre_state, "finetuned": ft_state,
                "frozen_block_checkpoint_sha256": res["frozen_block"].get("checkpoint_sha256", "none: label-shuffle check of the whole chain")}, weights)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(FR.HIST_HEAD)
    w.writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in r] for r in rows])
    with gzip.GzipFile(out_dir / "histories" / f"{job}.csv.gz", "wb", mtime=0) as f:
        f.write(buf.getvalue().encode())
    r4 = lambda t: [[round(float(v), 4) for v in row] for row in t.cpu().tolist()]  # noqa: E731
    (out_dir / "predictions" / f"{job}.json").write_text(json.dumps({
        "job": job, "classes": "0 to 3, label order of the v1.4 pipeline", "ft_val_labels": X["ft_val"][1].cpu().tolist(),
        "ft_val_logits_finetuned_kept": r4(L["finetuned_kept"]["ft_val"]),
        "ft_val_logits_finetuned_last_epoch": r4(L["finetuned_last_epoch"]["ft_val"]),
        "ft_val_logits_pretrained_kept": r4(L["pretrained_kept"]["ft_val"]),
        "ft_val_logits_eegnet_reference": r4(L_eeg["finetuned"]["ft_val"]),
        "target_s1_labels": X["target_s1"][1].cpu().tolist(), "target_s1_logits_pretrained_kept": r4(L["pretrained_kept"]["target_s1"]),
        "target_s1_logits_eegnet_pretrained": r4(L_eeg["pretrained"]["target_s1"])}))
    res.update(largest_loss=max(losses) if all(math.isfinite(v) for v in losses) else "non-finite",
               non_finite_loss=not all(math.isfinite(v) for v in losses),
               times={"started": started, "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
                      "pretrain_seconds": round(pre_s, 1), "finetune_seconds": round(ft_s, 1),
                      "total_seconds": round(time.perf_counter() - t_start, 1)},
               gpu_peak_memory_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
               files={"history": f"histories/{job}.csv.gz", "predictions": f"predictions/{job}.json", "weights": f"weights/{job}.pt",
                      "weights_sha256": FR.sha256(weights), "weights_bytes": weights.stat().st_size,
                      "log": {HERE / "results": f"../logs/full_{job}.txt", HERE / "results" / "repeat_check": f"../../logs/repeat_{job}.txt"}.get(
                          out_dir.resolve(), "not kept (output of a check before the start)")})
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, out)  # the record appears complete or not at all
    print(json.dumps({"job": job, "ft_ft_val": res["ft_ft_val"], "last_epoch": res["ft_ft_val_last_epoch"],
                      "eegnet": res["eegnet_ft_val"], "kept_epoch": res["kept_epoch"], "seconds": res["times"]["total_seconds"]}))


def prepare(out_dir: Path, allow_uncommitted: bool = False) -> None:
    """Run manifest, package list and the split audit of every fold, before any training."""
    pkgs = sorted({f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()}, key=str.lower)
    (out_dir / "PACKAGES.txt").write_text("\n".join(pkgs) + "\n")
    processed = load_processed()
    rows = []
    audit_dir = out_dir / "split_audit"
    for target in range(1, 10):
        for repeat in range(10):
            fold = get_fold(processed, target, repeat)
            v1 = fold_matches_v1(fold)
            path = audit_dir / f"s{target}_r{repeat}.csv"
            sha = write_split_manifest(fold, path)
            r = subprocess.run([sys.executable, str(SKILL / "split_audit.py"), str(path), "--allow-shared-groups"], capture_output=True, text=True)
            fails = [l for l in r.stdout.splitlines() if l.startswith("FAIL")]
            rows.append({"fold": f"s{target}_r{repeat}", "fold_equal_to_v1": all(v1.values()), "manifest_sha256": sha,
                         "split_audit_exit": r.returncode, "fails": " | ".join(fails)})
            path.unlink()  # the job writes its own manifest; the audit result is kept below
    with open(audit_dir / "split_audit_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    ok = sum(r["split_audit_exit"] == 0 and r["fold_equal_to_v1"] for r in rows)
    print(f"split audit: {ok} of {len(rows)} folds pass and equal the v1 folds")
    if ok != len(rows):  # no manifest, so run_full.sh does not start a job
        sys.exit("the split audit did not pass on every fold: see split_audit/split_audit_summary.csv")
    dirty = provenance()["uncommitted_code_files"]
    if dirty and not allow_uncommitted:  # every record would carry it, and only a rerun could repair that
        sys.exit(f"training code is not committed: {dirty}. Commit first; no job started.")
    (out_dir / "MANIFEST.json").write_text(json.dumps({
        "written": datetime.now().astimezone().isoformat(timespec="seconds"), "arms": list(ARMS),
        "folds": "targets 1 to 9 x repeats 0 to 9 (90 per arm)", "protocol_sha256": FR.sha256(HERE / "PROTOCOL.md"),
        "split_audit": f"{ok} of {len(rows)} folds pass and equal the v1 folds (split_audit/split_audit_summary.csv)",
        "provenance": provenance(), "environment": FR.environment(), "packages_file": "PACKAGES.txt"}, indent=1))
    print("MANIFEST.json written")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "prepare", "finalize"))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--fold")
    ap.add_argument("--out", default="results")
    ap.add_argument("--shuffle-labels", choices=("layer", "chain"), default="")
    ap.add_argument("--allow-uncommitted", action="store_true", help="prepare only, for a test outside results/")
    a = ap.parse_args()
    if a.shuffle_labels and Path(a.out).parts[0] != "results_check":
        sys.exit("a label-shuffle job must write into results_check/: add --out results_check/<name>")
    if a.cmd == "run" and not (a.arm and a.fold):
        sys.exit("run needs --arm and --fold")
    out_dir = HERE / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.allow_uncommitted and Path(a.out).parts[0] != "results_check":
        sys.exit("--allow-uncommitted is for a test in results_check/ only")
    if a.cmd == "prepare":
        prepare(out_dir, a.allow_uncommitted)
    elif a.cmd == "finalize":
        files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name not in ("SHA256SUMS", "DONE", "INCOMPLETE") and "analysis" not in p.parts
                       and p.suffix != ".tmp")
        (out_dir / "SHA256SUMS").write_text("".join(f"{FR.sha256(p)}  {p.relative_to(out_dir)}\n" for p in files))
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
