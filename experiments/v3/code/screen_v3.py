"""v3 screen: LSTM and GRU reference models (non-spiking, gated recurrent units). ONE arm on ONE development fold,
session-1 data only. Plan and rules: README.md in this folder.

Arms: <front>_<unit><hidden>[_last]
  front   raw   the recurrent layer reads the 22 standardized EEG channels, 256 steps (as the RSNN of the main pipeline)
          conv  EEGNet block 1 in front (ConvFrontEnd of ../../v2.x/code/screen_v2x.py): 8 values per step, 64 steps
  unit    lstm or gru, one layer, 6 / 7 (parameter-matched to the RSNN's 752), 17 or 64 hidden units
  readout mean of the hidden state over time, then dropout and a dense layer (as the RSNN and its RNN twin);
          "_last": the hidden state of the last step instead (the usual LSTM readout)

Data: the main pipeline's split (5 pretraining + 3 validation subjects, target's session 1 split 80 / 20), built by
screen_common.build_variant_data(..., "X", "v1.4"). The target's session 2 is never loaded.
Training: as the recurrent arms of v2.x: 500 + 100 epochs, Adam 1e-3, batch 64, dropout 0.25 / 0.5, gradient
clipping 1.0, lowest validation loss kept. The loop copies the pipeline's training.fit and adds the run record.

Run record (audit gate G5.7), saved by every job: start and end time, seconds per phase, loss and accuracy per epoch
for training and validation with an epoch = -1 row before any update, kept epoch, largest loss, environment, seed,
deterministic flag, the kept weights (results/weights/, not in git) and the log (logs/).

    python screen_v3.py --arm conv_lstm64 --fold 1:0 [--out results_repeat]      --smoke: 2 + 2 epochs, results_smoke/
"""
import argparse
import copy
import json
import math
import os
import platform
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic GPU matrix products
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

V3 = Path(__file__).resolve().parents[1]  # experiments/v3/: results, logs and weights are written here
sys.path.insert(0, str(V3.parent / "v2.x" / "code"))  # screen_v2x.py: ConvFrontEnd, data access
sys.dont_write_bytecode = True

from screen_v2x import ConvFrontEnd, N_MAPS, build_variant_data, get_fold, load_processed  # noqa: E402
from benchmark_config import EEGNET_CFG, RSNN_TRAIN  # noqa: E402
from training import _to_tensors, set_dropout  # noqa: E402

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

ARMS = {}  # name: (front end, unit, hidden, readout)
for front in ("raw", "conv"):
    for unit, small in (("lstm", 6), ("gru", 7)):
        for hidden in ((small, 17, 64) if front == "raw" else (17, 64)):
            ARMS[f"{front}_{unit}{hidden}"] = (front == "conv", unit, hidden, "mean")
    ARMS[f"{front}_lstm64_last"] = (front == "conv", "lstm", 64, "last")


class GatedNet(nn.Module):
    """(front end or per-channel standardization) -> one LSTM / GRU layer -> mean or last state -> dropout -> dense."""

    def __init__(self, front: bool, unit: str, hidden: int, readout: str) -> None:
        super().__init__()
        self.front = ConvFrontEnd() if front else None
        n_in = N_MAPS if front else EEGNET_CFG.n_channels
        if not front:  # fixed input standardization from the pretraining trials (the front end has its own)
            self.register_buffer("ch_mean", torch.zeros(1, n_in, 1))
            self.register_buffer("ch_std", torch.ones(1, n_in, 1))
        self.rnn = (nn.LSTM if unit == "lstm" else nn.GRU)(n_in, hidden, num_layers=1, batch_first=True)
        self.readout_kind = readout
        self.dropout = nn.Dropout(0.25)  # probability is set by the training schedule
        self.readout = nn.Linear(hidden, 4)

    @torch.no_grad()
    def set_input_stats(self, X) -> None:
        if self.front is not None:
            self.front.set_input_stats(X)
            return
        X_t = torch.as_tensor(X, dtype=torch.float32)
        self.ch_mean.copy_(X_t.mean(dim=(0, 2)).view(1, -1, 1))
        self.ch_std.copy_(X_t.std(dim=(0, 2)).clamp_min(1e-6).view(1, -1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.front(x) if self.front is not None else (x - self.ch_mean) / self.ch_std  # (B, C, T)
        h, _ = self.rnn(x.permute(0, 2, 1))  # (B, T, H); the state starts from zero in every call
        feat = h.mean(dim=1) if self.readout_kind == "mean" else h[:, -1]
        return self.readout(self.dropout(feat))


@torch.no_grad()
def evaluate(model, X, y, batch_size):
    """Mean cross-entropy and accuracy of a split, in evaluation mode."""
    model.eval()
    loss, hit = 0.0, 0
    for i in range(0, len(X), batch_size):
        out = model(X[i:i + batch_size])
        loss += F.cross_entropy(out, y[i:i + batch_size], reduction="sum").item()
        hit += (out.argmax(1) == y[i:i + batch_size]).sum().item()
    return loss / len(X), hit / len(X)


def fit(model, train, val, *, epochs, batch_size, learning_rate, dropout, seed, device, grad_clip_norm):
    """The pipeline's training.fit (same seeding, shuffling, clipping, best-validation rule) with a full history.
    On return the model holds the weights of the epoch with the lowest validation loss."""
    X_tr, y_tr = _to_tensors(train, device)
    X_va, y_va = _to_tensors(val, device)
    set_dropout(model, dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    shuffler = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    tl, ta = evaluate(model, X_tr, y_tr, batch_size)
    vl, va = evaluate(model, X_va, y_va, batch_size)
    history = [{"epoch": -1, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va}]  # before any update
    best_loss, best_state, best_epoch = float("inf"), copy.deepcopy(model.state_dict()), 0
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(X_tr), generator=shuffler).to(device)
        running, hit = 0.0, 0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            out = model(X_tr[idx])
            loss = F.cross_entropy(out, y_tr[idx])
            optimizer.zero_grad()
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            running += loss.item() * len(idx)
            hit += (out.argmax(1) == y_tr[idx]).sum().item()
        vl, va = evaluate(model, X_va, y_va, batch_size)
        history.append({"epoch": epoch, "train_loss": running / len(X_tr), "train_acc": hit / len(X_tr),
                        "val_loss": vl, "val_acc": va})  # training values: running mean of the epoch, dropout on
        if vl < best_loss:
            best_loss, best_state, best_epoch = vl, copy.deepcopy(model.state_dict()), epoch
        if epoch % 50 == 0:
            el = time.perf_counter() - t0
            print(f"  epoch {epoch}/{epochs} | val_loss {vl:.4f} val_acc {va:.3f} | elapsed {el:.0f}s", flush=True)
    model.load_state_dict(best_state)
    return history, best_epoch, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--fold", required=True, help="target:repeat")
    ap.add_argument("--out", default="results")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    target, repeat = map(int, args.fold.split(":"))
    out_dir = V3 / ("results_smoke" if args.smoke else args.out)
    out = out_dir / f"{args.arm}_s{target}_r{repeat}.json"
    if out.exists():
        print(f"skip {out.name} (done)")
        return
    cfg = replace(RSNN_TRAIN, pretrain_epochs=2, finetune_epochs=2) if args.smoke else RSNN_TRAIN
    device = torch.device("cuda")
    started = datetime.now().isoformat(timespec="seconds")
    t_start = time.perf_counter()
    processed = load_processed()
    fold = get_fold(processed, target, repeat)
    data = build_variant_data(processed, fold, "X", "v1.4")  # session 1 only
    front, unit, hidden, readout = ARMS[args.arm]
    torch.manual_seed(fold.seed)
    model = GatedNet(front, unit, hidden, readout)
    model.set_input_stats(data.pre_train.X)  # pretraining trials only
    model.to(device)
    common = dict(batch_size=cfg.batch_size, learning_rate=cfg.learning_rate, device=device, grad_clip_norm=cfg.grad_clip_norm)
    print(f"[{args.arm} s{target}_r{repeat}] pretraining", flush=True)
    pre_hist, pre_best, pre_s = fit(model, data.pre_train, data.pre_val, epochs=cfg.pretrain_epochs,
                                    dropout=cfg.pretrain_dropout, seed=fold.seed, **common)
    X_all, y_all = _to_tensors(data.target_s1, device)
    X_va, y_va = _to_tensors(data.ft_val, device)
    X_ft, y_ft = _to_tensors(data.ft_train, device)
    res = {"arm": args.arm, "front_end": front, "unit": unit, "hidden": hidden, "readout": readout,
           "steps": 64 if front else 256, "target": target, "repeat": repeat, "fold_seed": fold.seed,
           "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
           "batch_size": cfg.batch_size, "pretrain_epochs": cfg.pretrain_epochs, "finetune_epochs": cfg.finetune_epochs,
           "pre_pre_train": evaluate(model, *_to_tensors(data.pre_train, device), cfg.batch_size)[1],
           "pre_pre_val": evaluate(model, *_to_tensors(data.pre_val, device), cfg.batch_size)[1],
           "pre_target_s1": evaluate(model, X_all, y_all, cfg.batch_size)[1],
           "pre_ft_val": evaluate(model, X_va, y_va, cfg.batch_size)[1], "pretrain_best_epoch": pre_best}
    pre_state = copy.deepcopy(model.state_dict())
    print(f"[{args.arm} s{target}_r{repeat}] fine-tuning", flush=True)
    ft_hist, ft_best, ft_s = fit(model, data.ft_train, data.ft_val, epochs=cfg.finetune_epochs,
                                 dropout=cfg.finetune_dropout, seed=fold.seed + 1, **common)
    losses = [h[k] for h in pre_hist + ft_hist for k in ("train_loss", "val_loss")]
    res.update(ft_ft_train=evaluate(model, X_ft, y_ft, cfg.batch_size)[1], ft_ft_val=evaluate(model, X_va, y_va, cfg.batch_size)[1],
               finetune_best_epoch=ft_best, max_loss=max(losses) if all(math.isfinite(v) for v in losses) else float("inf"),
               started=started, finished=datetime.now().isoformat(timespec="seconds"),
               pretrain_seconds=pre_s, finetune_seconds=ft_s, seconds=time.perf_counter() - t_start,
               deterministic=True, weights_file=f"weights/{out.stem}.pt",
               environment={"python": platform.python_version(), "torch": torch.__version__,
                            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)})
    (out_dir / "histories").mkdir(parents=True, exist_ok=True)
    (out_dir / "weights").mkdir(exist_ok=True)
    (out_dir / "histories" / out.name).write_text(json.dumps({"pretrain": pre_hist, "finetune": ft_hist}))
    torch.save({"pretrained": pre_state, "finetuned": model.state_dict()}, out_dir / "weights" / f"{out.stem}.pt")
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("arm", "target", "trainable_params", "pre_target_s1", "ft_ft_val", "seconds")}))


if __name__ == "__main__":
    main()
