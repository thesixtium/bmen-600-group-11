"""v3 screen, spiking counterparts of the LSTM and GRU arms: a spiking LSTM and a spiking GRU, trained directly with
surrogate gradients. ONE arm on ONE development fold, session-1 data only. Plan and rules: README.md.

A trained LSTM or GRU cannot be converted to a spiking network with the pipeline's conversion: the gates multiply two
signals, and a rate-coded neuron only adds its inputs. These arms are trained as spiking models instead.

Arms: <front>_<unit><hidden>, front raw or conv (as screen_v3.py), unit slstm or sgru, 17 or 64 hidden units.
  slstm  snnTorch SLSTM (spiking long short-term memory): the LSTM equations; the hidden state is the membrane
         potential mem_t = o_t * tanh(syn_t); the layer emits a spike when mem_t is above the threshold.
  sgru   written here in the same way (NOT a library model): h_t = GRUCell(x_t, h_{t-1}) is the membrane potential;
         the layer emits a spike when h_t is above the threshold.
In both, the gates and the recurrence use the analog membrane potential (as SLSTM does) and only the OUTPUT of the
layer is spikes. No reset after a spike. Readout: mean spike rate over time -> dropout -> dense layer, as the RSNN.
Threshold: one learned value per layer, started at 0.05. The membrane potential lies between -1 and 1 and is small
before training: with a fixed threshold of 0.5 every neuron of the spiking LSTM and of all front-end arms was silent
at the start (smoke test), and no single fixed value gave a usable starting rate for all arms (check on unlabelled
pretraining trials of two folds: at 0.05 the median starting rate is 0.19 to 0.49 on raw EEG and 0.00 to 0.03 behind
the front end). Surrogate gradient: fast sigmoid with slope 25, as the RSNN. Both were fixed before any accuracy
existed.

Training, data, run record: identical to screen_v3.py (its fit and evaluate are imported). In addition every result
holds the firing statistics of the layer before training and after fine-tuning (median rate, share of silent and of
saturated neurons) and the gradient norm of every weight tensor before training.

    python screen_v3_spiking.py --arm conv_slstm64 --fold 1:0 [--out results_repeat]     --smoke: 2 + 2 epochs
"""
import argparse
import copy
import json
import math
import platform
import sys
import time
from dataclasses import replace
from datetime import datetime

import snntorch as snn
import torch
import torch.nn.functional as F
from snntorch import surrogate
from torch import nn

sys.dont_write_bytecode = True
from screen_v3 import V3, ConvFrontEnd, EEGNET_CFG, N_MAPS, RSNN_TRAIN, _to_tensors, build_variant_data, evaluate, fit, get_fold, load_processed  # noqa: E402

THRESHOLD, SLOPE = 0.05, 25.0  # start value of the learned threshold; surrogate slope
ARMS = {f"{front}_{unit}{hidden}": (front == "conv", unit, hidden)
        for front in ("raw", "conv") for unit in ("slstm", "sgru") for hidden in (17, 64)}


class SpikingGatedNet(nn.Module):
    """(front end or per-channel standardization) -> spiking LSTM or GRU layer -> mean spike rate -> dropout -> dense."""

    def __init__(self, front: bool, unit: str, hidden: int) -> None:
        super().__init__()
        self.front = ConvFrontEnd() if front else None
        n_in = N_MAPS if front else EEGNET_CFG.n_channels
        if not front:
            self.register_buffer("ch_mean", torch.zeros(1, n_in, 1))
            self.register_buffer("ch_std", torch.ones(1, n_in, 1))
        self.unit, self.hidden = unit, hidden
        self.spike_fn = surrogate.fast_sigmoid(slope=SLOPE)
        if unit == "slstm":
            self.cell = snn.SLSTM(n_in, hidden, threshold=THRESHOLD, learn_threshold=True, spike_grad=self.spike_fn,
                                  reset_mechanism="none")
        else:
            self.cell = nn.GRUCell(n_in, hidden)
            self.threshold = nn.Parameter(torch.tensor(THRESHOLD))  # one learned threshold for the layer
        self.dropout = nn.Dropout(0.25)
        self.readout = nn.Linear(hidden, 4)

    @torch.no_grad()
    def set_input_stats(self, X) -> None:
        if self.front is not None:
            self.front.set_input_stats(X)
            return
        X_t = torch.as_tensor(X, dtype=torch.float32)
        self.ch_mean.copy_(X_t.mean(dim=(0, 2)).view(1, -1, 1))
        self.ch_std.copy_(X_t.std(dim=(0, 2)).clamp_min(1e-6).view(1, -1, 1))

    def spike_rate(self, x: torch.Tensor) -> torch.Tensor:
        """Mean spike rate of every neuron over the trial, (B, H). The state starts from zero in every call."""
        x = self.front(x) if self.front is not None else (x - self.ch_mean) / self.ch_std
        x = x.permute(2, 0, 1)  # (T, B, C)
        b = x.shape[1]
        mem = x.new_zeros(b, self.hidden)
        syn = x.new_zeros(b, self.hidden)
        count = x.new_zeros(b, self.hidden)
        for t in range(x.shape[0]):
            if self.unit == "slstm":
                spk, syn, mem = self.cell(x[t], syn, mem)
            else:
                mem = self.cell(x[t], mem)
                spk = self.spike_fn(mem - self.threshold)
            count = count + spk
        return count / x.shape[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.readout(self.dropout(self.spike_rate(x)))


def firing(model, split, device):
    """Median rate and the share of silent (< 0.005) and saturated (> 0.5) neurons on up to 256 trials."""
    model.eval()
    with torch.no_grad():
        rate = model.spike_rate(torch.from_numpy(split.X[:256]).to(device)).mean(0)
    return {"median_rate": float(rate.median()), "frac_silent": float((rate < 0.005).float().mean()),
            "frac_saturated": float((rate > 0.5).float().mean())}


def grad_norms(model, split, device):
    X, y = torch.from_numpy(split.X[:128]).to(device), torch.from_numpy(split.y[:128]).to(device)
    model.eval()
    model.zero_grad()
    F.cross_entropy(model(X), y).backward()
    out = {n: float(p.grad.norm()) for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--fold", required=True)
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
    started, t_start = datetime.now().isoformat(timespec="seconds"), time.perf_counter()
    processed = load_processed()
    fold = get_fold(processed, target, repeat)
    data = build_variant_data(processed, fold, "X", "v1.4")  # session 1 only
    front, unit, hidden = ARMS[args.arm]
    torch.manual_seed(fold.seed)
    model = SpikingGatedNet(front, unit, hidden)
    model.set_input_stats(data.pre_train.X)
    model.to(device)
    res = {"arm": args.arm, "front_end": front, "unit": unit, "hidden": hidden, "readout": "mean spike rate",
           "threshold_start": THRESHOLD, "surrogate_slope": SLOPE, "steps": 64 if front else 256, "target": target, "repeat": repeat,
           "fold_seed": fold.seed, "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
           "batch_size": cfg.batch_size, "pretrain_epochs": cfg.pretrain_epochs, "finetune_epochs": cfg.finetune_epochs,
           "firing_at_init": firing(model, data.pre_train, device), "grad_norms_at_init": grad_norms(model, data.pre_train, device)}
    common = dict(batch_size=cfg.batch_size, learning_rate=cfg.learning_rate, device=device, grad_clip_norm=cfg.grad_clip_norm)
    print(f"[{args.arm} s{target}_r{repeat}] pretraining", flush=True)
    pre_hist, pre_best, pre_s = fit(model, data.pre_train, data.pre_val, epochs=cfg.pretrain_epochs,
                                    dropout=cfg.pretrain_dropout, seed=fold.seed, **common)
    ev = lambda split: evaluate(model, *_to_tensors(split, device), cfg.batch_size)[1]  # noqa: E731
    res.update(pre_pre_train=ev(data.pre_train), pre_pre_val=ev(data.pre_val), pre_target_s1=ev(data.target_s1),
               pre_ft_val=ev(data.ft_val), pretrain_best_epoch=pre_best)
    pre_state = copy.deepcopy(model.state_dict())
    print(f"[{args.arm} s{target}_r{repeat}] fine-tuning", flush=True)
    ft_hist, ft_best, ft_s = fit(model, data.ft_train, data.ft_val, epochs=cfg.finetune_epochs,
                                 dropout=cfg.finetune_dropout, seed=fold.seed + 1, **common)
    losses = [h[k] for h in pre_hist + ft_hist for k in ("train_loss", "val_loss")]
    res.update(ft_ft_train=ev(data.ft_train), ft_ft_val=ev(data.ft_val), finetune_best_epoch=ft_best,
               firing_after_finetuning=firing(model, data.ft_train, device),
               threshold_after_finetuning=float(model.cell.threshold if unit == "slstm" else model.threshold),
               max_loss=max(losses) if all(math.isfinite(v) for v in losses) else float("inf"),
               started=started, finished=datetime.now().isoformat(timespec="seconds"),
               pretrain_seconds=pre_s, finetune_seconds=ft_s, seconds=time.perf_counter() - t_start,
               deterministic=True, weights_file=f"weights/{out.stem}.pt",
               environment={"python": platform.python_version(), "torch": torch.__version__, "snntorch": snn.__version__,
                            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)})
    (out_dir / "histories").mkdir(parents=True, exist_ok=True)
    (out_dir / "weights").mkdir(exist_ok=True)
    (out_dir / "histories" / out.name).write_text(json.dumps({"pretrain": pre_hist, "finetune": ft_hist}))
    torch.save({"pretrained": pre_state, "finetuned": model.state_dict()}, out_dir / "weights" / f"{out.stem}.pt")
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("arm", "target", "trainable_params", "pre_target_s1", "ft_ft_val", "seconds")}))


if __name__ == "__main__":
    main()
