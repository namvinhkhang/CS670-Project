#!/usr/bin/env python3
"""Train the order-free pair MLP on frozen features: sigmoid(MLP([f(a) * f(b), |f(a) - f(b)|])).

Usage:
  python3 -I scripts/train_pair_mlp.py --pairs data/pairs.csv --features-root features --features dino \
      --seed 0 --out-preds results/preds_dino_0.csv --out-curves results/curves_dino_0.csv \
      [--hidden 256 --dropout 0.1 --lr 1e-3 --wd 1e-2 --epochs 30 --batch-size 256]

Trains on the main-set TRAIN pairs only (main=1, split=train). Features are L2-normalized per family at load time and
several families (`--features dino clip`) are concatenated after normalization (the concat model). The epoch is chosen by
val ROC-AUC only; test is logged in the curves for the overfitting check but never used for any choice. Pairs whose shots
lack features in any family (place features cover only some movies) are dropped and counted.
Outputs: --out-preds has one row per pair of pairs.csv that was scored (pair_id = 0-based row number in pairs.csv,
score = logit, higher means same scene), including the other_movie reference rows; --out-curves has per epoch and split
(train, val, test) the loss, ROC-AUC and accuracy at logit 0; a `.json` next to the preds has the epoch, timing, sizes.
Same architecture and hyperparameters must be used for every feature set, tune them on val only.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn


def load_features(root: Path, names: list[str], rows: list[dict]) -> tuple[torch.Tensor, dict[tuple[str, int], int]]:
    """Matrix [n_shots, sum of dims] of per-family L2-normalized features for every shot rows use, and (movie, shot) -> row.
    A shot missing in any family is left out of the index."""
    need: dict[str, set[int]] = {}
    for r in rows:
        for k in ("path_a", "path_b"):
            movie, name = r[k].split("/")
            need.setdefault(movie, set()).add(int(name[5:9]))
    index: dict[tuple[str, int], int] = {}
    chunks: list[np.ndarray] = []
    for movie in sorted(need):
        fams, ok = [], None
        for n in names:
            f_path, s_path = root / n / f"{movie}.npy", root / n / f"{movie}.shots.npy"
            if not (f_path.exists() and s_path.exists()):
                ok = set()
                break
            f = np.load(f_path).astype(np.float32)
            f /= np.linalg.norm(f, axis=1, keepdims=True)  # normalize at use time (features are saved raw)
            pos = {int(s): i for i, s in enumerate(np.load(s_path))}
            fams.append((f, pos))
            ok = set(pos) if ok is None else ok & set(pos)
        for shot in sorted(need[movie] & ok):
            index[(movie, shot)] = len(index)
            chunks.append(np.concatenate([f[pos[shot]] for f, pos in fams]))
    return torch.from_numpy(np.stack(chunks)), index


class PairMLP(nn.Module):
    """Symmetric in (a, b) by construction: only the product and the absolute difference enter."""

    def __init__(self, dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        # Product and |difference| of unit-norm vectors are tiny (about 1/dim), which stalls training, so they are
        # standardized with train-pair statistics (set by set_scale, fixed afterwards, still symmetric in a and b).
        self.register_buffer("mu", torch.zeros(2 * dim))
        self.register_buffer("sd", torch.ones(2 * dim))

    @staticmethod
    def pair_features(fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
        return torch.cat([fa * fb, (fa - fb).abs()], dim=1)

    def set_scale(self, x: torch.Tensor) -> None:
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-8

    def forward(self, fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
        return self.net((self.pair_features(fa, fb) - self.mu) / self.sd).squeeze(1)


@torch.no_grad()
def predict(model: PairMLP, feats: torch.Tensor, ia: torch.Tensor, ib: torch.Tensor, bs: int = 8192) -> torch.Tensor:
    model.eval()
    return torch.cat([model(feats[ia[i:i + bs]], feats[ib[i:i + bs]]) for i in range(0, len(ia), bs)])


def split_metrics(score: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    s, t = score.cpu().numpy(), y.cpu().numpy()
    loss = nn.functional.binary_cross_entropy_with_logits(score, y).item()
    return {"loss": loss, "auc": float(roc_auc_score(t, s)), "acc": float(((s >= 0) == (t == 1)).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--features-root", required=True, type=Path)
    ap.add_argument("--features", nargs="+", required=True, help="one or more families, concatenated after normalization")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--out-preds", required=True)
    ap.add_argument("--out-curves", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = list(csv.DictReader(open(a.pairs)))
    t0 = time.time()
    feats, index = load_features(a.features_root, a.features, rows)
    feats = feats.to(dev)

    keep, ia, ib = [], [], []  # pairs with features for both shots in every family
    for i, r in enumerate(rows):
        (ma, na), (mb, nb) = (r[k].split("/") for k in ("path_a", "path_b"))
        ka, kb = (ma, int(na[5:9])), (mb, int(nb[5:9]))
        if ka in index and kb in index:
            keep.append(i)
            ia.append(index[ka])
            ib.append(index[kb])
    print(f"{len(keep)}/{len(rows)} pairs have features in {a.features}, load {time.time() - t0:.1f}s", flush=True)
    keep_a = np.array(keep)
    ia, ib = torch.tensor(ia, device=dev), torch.tensor(ib, device=dev)
    y = torch.tensor([float(rows[i]["label"]) for i in keep], device=dev)
    sel = {sp: torch.tensor([j for j, i in enumerate(keep) if rows[i]["main"] == "1" and rows[i]["split"] == sp], device=dev)
           for sp in ("train", "val", "test")}
    print({sp: len(v) for sp, v in sel.items()}, "main pairs per split", flush=True)

    model = PairMLP(feats.shape[1], a.hidden, a.dropout).to(dev)
    tr = sel["train"]
    model.set_scale(model.pair_features(feats[ia[tr]], feats[ib[tr]]))  # train pairs only, never val or test
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    gen = torch.Generator(device="cpu").manual_seed(a.seed)
    curves, best = [], {"auc": -1.0, "epoch": -1, "state": None}
    t_train = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = sel["train"][torch.randperm(len(sel["train"]), generator=gen).to(dev)]
        for k in range(0, len(perm), a.batch_size):
            b = perm[k:k + a.batch_size]
            loss = nn.functional.binary_cross_entropy_with_logits(model(feats[ia[b]], feats[ib[b]]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        line = [f"ep {ep:3d}"]
        for sp, idx in sel.items():
            m = split_metrics(predict(model, feats, ia[idx], ib[idx]), y[idx])
            curves.append({"epoch": ep, "split": sp, **m})
            line.append(f"{sp} loss {m['loss']:.3f} auc {m['auc']:.3f} acc {m['acc']:.3f}")
            if sp == "val" and m["auc"] > best["auc"]:  # choose the epoch on val only
                best = {"auc": m["auc"], "epoch": ep, "state": {k: v.clone() for k, v in model.state_dict().items()}}
        print(" | ".join(line), flush=True)
    train_s = time.time() - t_train

    model.load_state_dict(best["state"])
    score = predict(model, feats, ia, ib).cpu().numpy()
    with open(a.out_preds, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "score"])
        w.writerows(zip(keep_a.tolist(), [f"{s:.5f}" for s in score]))
    with open(a.out_curves, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "split", "loss", "auc", "acc"])
        w.writeheader()
        w.writerows(curves)
    info = {"features": a.features, "seed": a.seed, "best_epoch": best["epoch"], "best_val_auc": round(best["auc"], 4),
            "train_s": round(train_s, 1), "epochs": a.epochs, "hidden": a.hidden, "dropout": a.dropout, "lr": a.lr,
            "wd": a.wd, "batch_size": a.batch_size, "pairs_scored": len(keep), "train_pairs": len(sel["train"])}
    Path(a.out_preds).with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
