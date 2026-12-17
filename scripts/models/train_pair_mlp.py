#!/usr/bin/env python3
"""Train the order-free pair MLP on frozen features: sigmoid(MLP([f(a) * f(b), |f(a) - f(b)|])).

Usage:
  python3 -I scripts/models/train_pair_mlp.py --pairs data/pairs.csv --features-root features --features dino --name dino \
      --seeds 0 1 2 3 4 --out-dir results [--hidden 256 --dropout 0.5 --lr 1e-4 --wd 0.1 --epochs 20 --batch-size 256
      --noise 0.5 --in-drop 0.2 --fresh-pairs --center]   (the last four are the task 6 fallbacks (a), (b), (c))
(writes <out-dir>/preds_<name>_<seed>.csv, with --save-model also model_<name>_<seed>.pt, curves_<name>_<seed>.csv and preds_<name>_<seed>.json for every seed;
 --hidden 0 is a logistic regression on the same standardized pair features.)

Trains on the main-set TRAIN pairs only (main=1, split=train). Features are L2-normalized per family at load time and
several families (`--features dino clip`) are concatenated after normalization (the concat model). The epoch is chosen by
val ROC-AUC only; test is logged in the curves for the overfitting check but never used for any choice. Pairs whose shots
lack features in any family (place features cover only some movies) are dropped and counted.
Outputs: preds has one row per pair of pairs.csv that was scored (pair_id = 0-based row number in pairs.csv,
score = logit, higher means same scene), including the other_movie reference rows; curves has per epoch and split
(train, val, test) the loss, ROC-AUC and accuracy at logit 0; a `.json` next to the preds has the epoch, timing, sizes.
Same architecture and hyperparameters must be used for every feature set, tune them on val only.
"""
import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn


def load_features(root: Path, names: list[str], rows: list[dict], center: bool = False) -> tuple[torch.Tensor, dict[tuple[str, int], int]]:
    """Matrix [n_shots, sum of dims] of per-family L2-normalized features for every shot rows use, and (movie, shot) -> row.
    A shot missing in any family is left out of the index. center=True is fallback (c): subtract the movie's mean feature
    (over all shots of that movie in the cache, test movies included, so it is transductive) and renormalize."""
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
            if center:
                f -= f.mean(0, keepdims=True)
                f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-8
            pos ={int(s): i for i, s in enumerate(np.load(s_path))}
            fams.append((f, pos))
            ok = set(pos) if ok is None else ok & set(pos)
        for shot in sorted(need[movie] & ok):
            index[(movie, shot)] = len(index)
            chunks.append(np.concatenate([f[pos[shot]] for f, pos in fams]))
    return torch.from_numpy(np.stack(chunks)), index


CHANNELS = ("both", "product", "diff")


class PairMLP(nn.Module):
    """Symmetric in (a, b) by construction: only the product and the absolute difference enter."""

    def __init__(self, dim: int, hidden: int, dropout: float, noise: float = 0.0, in_drop: float = 0.0, channels: str = "both") -> None:
        super().__init__()
        assert channels in CHANNELS, channels
        self.noise, self.in_drop = noise, in_drop  # fallback (a): corruption of the standardized pair features, train only
        self.channels = channels  # task 13 A2: keep only the product or only the |difference| half of the pair features
        width = dim * (2 if channels == "both" else 1)
        self.net = (nn.Linear(width, 1) if hidden == 0 else  # hidden 0 = logistic regression floor
                    nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)))
        # Product and |difference| of unit-norm vectors are tiny (about 1/dim), which stalls training, so they are
        # standardized with train-pair statistics (set by set_scale, fixed afterwards, still symmetric in a and b).
        self.register_buffer("mu", torch.zeros(width))
        self.register_buffer("sd", torch.ones(width))

    def pair_features(self, fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
        if self.channels == "product":
            return fa * fb
        if self.channels == "diff":
            return (fa - fb).abs()
        return torch.cat([fa * fb, (fa - fb).abs()], dim=1)

    @torch.no_grad()
    def set_scale(self, feats: torch.Tensor, ia: torch.Tensor, ib: torch.Tensor, bs: int = 8192) -> None:
        # column mean and std of the pair features in chunks, float64 sums: the full n x 2*dim matrix of the train pairs went over
        # the 8 GiB cap with Qwen on all train shots; same values as x.mean(0), x.std(0) up to float32 rounding (selfcheck 6)
        def chunks():
            return (self.pair_features(feats[ia[i:i + bs]], feats[ib[i:i + bs]]).double() for i in range(0, len(ia), bs))
        mu = sum(c.sum(0) for c in chunks()) / len(ia)
        var = sum(((c - mu) ** 2).sum(0) for c in chunks()) / (len(ia) - 1)
        self.mu, self.sd = mu.float(), var.sqrt().float() + 1e-8

    def forward(self, fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
        x = (self.pair_features(fa, fb) - self.mu) / self.sd
        if self.training:  # nn.Module.eval() switches this off, so scoring is never corrupted
            if self.in_drop > 0:
                x = nn.functional.dropout(x, self.in_drop)
            if self.noise > 0:
                x = x + self.noise * torch.randn_like(x)
        return self.net(x).squeeze(1)


@torch.no_grad()
def predict(model: PairMLP, feats: torch.Tensor, ia: torch.Tensor, ib: torch.Tensor, bs: int = 8192) -> torch.Tensor:
    model.eval()
    return torch.cat([model(feats[ia[i:i + bs]], feats[ib[i:i + bs]]) for i in range(0, len(ia), bs)])


def split_metrics(score: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    s, t = score.cpu().numpy(), y.cpu().numpy()
    loss = nn.functional.binary_cross_entropy_with_logits(score, y).item()
    return {"loss": loss, "auc": float(roc_auc_score(t, s)), "acc": float(((s >= 0) == (t == 1)).mean())}


@dataclass(frozen=True)
class Data:
    """Everything training needs, on the device: features, pair index tensors, labels, main-set row ids per split."""
    feats: torch.Tensor
    ia: torch.Tensor
    ib: torch.Tensor
    y: torch.Tensor
    keep: np.ndarray  # pairs.csv row number of each scored pair
    sel: dict[str, torch.Tensor]
    pool: tuple = ()  # train movies for fallback (b), see MoviePool


@dataclass(frozen=True)
class MoviePool:
    """The shots of one train movie that have features, grouped by scene, for resampling pairs every epoch."""
    shots: np.ndarray  # feature rows of every shot
    sid: np.ndarray  # scene index of each shot
    scenes: dict  # scene index -> feature rows of its shots


def sample_fresh(pool: tuple, rng: np.random.Generator, max_scene: int = 4, max_movie: int = 300):
    """Fallback (b): new training pairs, built like build_pairs.py (up to max_scene positives per scene, each with one
    negative from a neighbor or far scene, up to max_movie groups per movie) but only from shots that have features."""
    ia, ib, y = [], [], []
    for mp in pool:
        groups = []
        for i, shots in mp.scenes.items():
            if len(shots) < 2:
                continue
            chosen: set[tuple[int, int]] = set()
            while len(chosen) < min(max_scene, len(shots) * (len(shots) - 1) // 2):  # distinct unordered positive pairs
                a, b = rng.choice(len(shots), 2, replace=False)
                chosen.add((min(a, b), max(a, b)))
            near = np.concatenate([mp.scenes[j] for j in (i - 1, i + 1) if j in mp.scenes] or [np.empty(0, dtype=int)])
            for a, b in chosen:
                if rng.random() < 0.5:
                    a, b = b, a
                c = None
                for tier in (("near", "far") if rng.random() < 0.5 else ("far", "near")):
                    if tier == "near" and len(near):
                        c = near[rng.integers(len(near))]
                    elif tier == "far":
                        for _ in range(30):  # rejection sampling: any shot of a non-adjacent scene
                            k = rng.integers(len(mp.shots))
                            if abs(mp.sid[k] - i) > 1:
                                c = mp.shots[k]
                                break
                    if c is not None:
                        break
                if c is not None:
                    groups.append((shots[a], shots[b], c))
        rng.shuffle(groups)
        for a, b, c in groups[:max_movie]:
            ia += [a, a]
            ib += [b, c]
            y += [1.0, 0.0]
    return np.array(ia), np.array(ib), np.array(y, dtype=np.float32)


VRAM_FRACTION = 0.5  # about 8 GiB of the 16 GB card; the desktop needs the rest (a full card gave a grey screen before)


def build_pool(rows: list[dict], index: dict[tuple[str, int], int], shot_rows: list[dict] | None = None) -> tuple:
    """Per train movie: its shots with features and their scenes, read from the main train pairs (scene_a/shot_a, scene_b/shot_b),
    or, with shot_rows (task 11, rows movie/scene/shot of build_retrieval_pool.py), from every listed shot of the train movies."""
    if shot_rows is not None:
        train = {r["movie"] for r in rows if r["split"] == "train" and r["main"] == "1"}
        triples = [(r["movie"], r["scene"], r["shot"]) for r in shot_rows if r["movie"] in train]
    else:
        triples = [t for r in rows if r["split"] == "train" and r["main"] == "1"
                   for t in ((r["movie"], r["scene_a"], r["shot_a"]), (r["movie_b"], r["scene_b"], r["shot_b"]))]
    per: dict[str, dict[int, set[int]]] = {}
    for m, sc, sh in triples:
        if (m, int(sh)) in index:
            per.setdefault(m, {}).setdefault(int(sc), set()).add(index[(m, int(sh))])
    pool = []
    for m in sorted(per):
        scenes = {i: np.array(sorted(s)) for i, s in per[m].items()}
        pool.append(MoviePool(np.concatenate(list(scenes.values())),
                              np.concatenate([np.full(len(v), i) for i, v in scenes.items()]), scenes))
    return tuple(pool)


def train_subset(rows: list[dict], frac: float, seed: int) -> set[str]:
    """Learning curve: the first round(frac * n) train movies of one fixed permutation, so smaller subsets nest in larger ones."""
    movies = sorted({r["movie"] for r in rows if r["split"] == "train"})
    order = np.random.default_rng(seed).permutation(len(movies))
    return {movies[i] for i in order[: round(frac * len(movies))]}


def prepare(pairs: str, root: Path, names: list[str], dev: str, center: bool = False, train_frac: float = 1.0,
            subset_seed: int = 0, pool_shots: str | None = None, vram_frac: float = VRAM_FRACTION) -> Data:
    if dev == "cuda":  # over the cap PyTorch raises OOM in Python instead of starving the display
        torch.cuda.set_per_process_memory_fraction(vram_frac)
    rows = list(csv.DictReader(open(pairs)))
    if train_frac < 1.0:  # pairs of the left-out train movies get split `train_unused`: row numbers (pair_id) stay the same
        movies = train_subset(rows, train_frac, subset_seed)
        rows = [{**r, "split": "train_unused"} if r["split"] == "train" and r["movie"] not in movies else r for r in rows]
        print(f"learning curve: {len(movies)} train movies (fraction {train_frac}, subset seed {subset_seed})", flush=True)
    t0 = time.time()
    shot_rows = list(csv.DictReader(open(pool_shots))) if pool_shots else None  # extra shots only feed the fresh-pair pool
    feats, index = load_features(root, names, rows + (shot_rows or []), center)
    keep, ia, ib = [], [], []  # pairs with features for both shots in every family
    for i, r in enumerate(rows):
        (ma, na), (mb, nb) = (r[k].split("/") for k in ("path_a", "path_b"))
        ka, kb = (ma, int(na[5:9])), (mb, int(nb[5:9]))
        if ka in index and kb in index:
            keep.append(i)
            ia.append(index[ka])
            ib.append(index[kb])
    print(f"{len(keep)}/{len(rows)} pairs have features in {names}, load {time.time() - t0:.1f}s", flush=True)
    sel = {sp: torch.tensor([j for j, i in enumerate(keep) if rows[i]["main"] == "1" and rows[i]["split"] == sp], device=dev)
           for sp in ("train", "val", "test")}
    print({sp: len(v) for sp, v in sel.items()}, "main pairs per split", flush=True)
    return Data(feats.to(dev), torch.tensor(ia, device=dev), torch.tensor(ib, device=dev),
                torch.tensor([float(rows[i]["label"]) for i in keep], device=dev), np.array(keep), sel, build_pool(rows, index, shot_rows))


def fit(d: Data, hidden: int, dropout: float, lr: float, wd: float, epochs: int, batch_size: int, seed: int,
        eval_splits: tuple[str, ...] = ("train", "val", "test"), verbose: bool = True,
        noise: float = 0.0, in_drop: float = 0.0, fresh: bool = False, channels: str = "both"):
    """Train on the train pairs; the epoch is chosen by val ROC-AUC. Returns (best-epoch model, curves, best dict).
    Pass eval_splits=("train", "val") during tuning so test is never even scored. noise / in_drop are fallback (a),
    fresh=True is fallback (b): new train pairs every epoch instead of the fixed pairs.csv ones."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = PairMLP(d.feats.shape[1], hidden, dropout, noise, in_drop, channels).to(d.feats.device)
    tr = d.sel["train"]
    model.set_scale(d.feats, d.ia[tr], d.ib[tr])  # train pairs only, never val or test
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    curves, best = [], {"auc": -1.0, "epoch": -1, "state": None}
    for ep in range(1, epochs + 1):
        model.train()
        if fresh:
            fa, fb, fy = (torch.as_tensor(v, device=tr.device) for v in sample_fresh(d.pool, rng))
        else:
            fa, fb, fy = d.ia[tr], d.ib[tr], d.y[tr]
        perm = torch.randperm(len(fa), generator=gen).to(tr.device)
        for k in range(0, len(perm), batch_size):
            b = perm[k:k + batch_size]
            loss = nn.functional.binary_cross_entropy_with_logits(model(d.feats[fa[b]], d.feats[fb[b]]), fy[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        line = [f"ep {ep:3d}"]
        for sp in eval_splits:
            idx = d.sel[sp]
            m = split_metrics(predict(model, d.feats, d.ia[idx], d.ib[idx]), d.y[idx])
            curves.append({"epoch": ep, "split": sp, **m})
            line.append(f"{sp} loss {m['loss']:.3f} auc {m['auc']:.3f} acc {m['acc']:.3f}")
            if sp == "val" and m["auc"] > best["auc"]:  # choose the epoch on val only
                best = {"auc": m["auc"], "epoch": ep, "state": {k: v.clone() for k, v in model.state_dict().items()}}
        if verbose:
            print(" | ".join(line), flush=True)
    model.load_state_dict(best["state"])
    return model, curves, best


def write_preds(model: PairMLP, d: Data, others: dict, out_dir: Path, name: str, seed: int, dev: str) -> None:
    """preds_<name>[_on_<tag>]_<seed>.csv: the model scored on its own features and on every --score-on root, same pair rows."""
    for tag, dd in {"": d, **{f"_on_{t}": v for t, v in others.items()}}.items():
        score = predict(model, dd.feats.to(dev), dd.ia.to(dev), dd.ib.to(dev)).cpu().numpy()
        with open(f"{out_dir}/preds_{name}{tag}_{seed}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pair_id", "score"])
            w.writerows(zip(dd.keep.tolist(), [f"{s:.5f}" for s in score]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--features-root", required=True, type=Path)
    ap.add_argument("--features", nargs="+", required=True, help="one or more families, concatenated after normalization")
    ap.add_argument("--name", required=True, help="model name used in output file names, e.g. dino or dino_clip")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--vram-frac", type=float, default=VRAM_FRACTION, help="per-process GPU cap (task 16 raises it for the 8B, see CLAUDE.md)")
    ap.add_argument("--hidden", type=int, default=256)  # defaults = the frozen task 6 setting
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--noise", type=float, default=0.0, help="fallback (a): Gaussian noise (std) on the standardized pair features, train only")
    ap.add_argument("--in-drop", type=float, default=0.0, help="fallback (a): dropout rate on the standardized pair features, train only")
    ap.add_argument("--fresh-pairs", action="store_true", help="fallback (b): resample the train pairs every epoch")
    ap.add_argument("--center", action="store_true", help="fallback (c), ablation: per-movie feature centering (uses unlabeled test-movie shots)")
    ap.add_argument("--score-on", nargs="*", default=[], metavar="TAG=ROOT",
                    help="task 8: after training also score the trained model on the same pairs from another features root "
                         "(e.g. person=features_person), written as preds_<name>_on_<tag>_<seed>.csv; nothing is retrained or re-chosen")
    ap.add_argument("--train-frac", type=float, default=1.0, help="task 11 learning curve: train on this fraction of the train movies")
    ap.add_argument("--subset-seed", type=int, default=0, help="permutation of the train movies for --train-frac (nested subsets)")
    ap.add_argument("--pool-shots", help="task 11: shot list (build_retrieval_pool.py --split train) for the --fresh-pairs pool; "
                    "the features root must hold features for those shots")
    ap.add_argument("--channels", default="both", choices=CHANNELS, help="task 13 A2: pair features fed to the MLP (product, |difference| or both)")
    ap.add_argument("--save-model", action="store_true", help="task 9: also write model_<name>_<seed>.pt (best-epoch weights, for scoring new pairs)")
    ap.add_argument("--eval-splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"],
                    help="splits scored every epoch (val picks the epoch); leave out test while its features do not exist yet")
    ap.add_argument("--score-saved", action="store_true", help="no training: load model_<name>_<seed>.pt from --out-dir and rewrite "
                    "preds_<name>_<seed>.csv for every pair that has features (e.g. test, once its features exist)")
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert not a.pool_shots or a.fresh_pairs, "--pool-shots only changes the --fresh-pairs pool"
    d = prepare(a.pairs, a.features_root, a.features, dev, a.center, a.train_frac, a.subset_seed, a.pool_shots, a.vram_frac)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    others = {}
    for spec in a.score_on:
        tag, root = spec.split("=", 1)
        # extra feature sets stay on the CPU (six dino+clip sets would not fit the 50% VRAM cap) and visit the GPU one at a time
        d2 = prepare(a.pairs, Path(root), a.features, "cpu", a.center)
        assert np.array_equal(d2.keep, d.keep), f"{tag}: other root covers different pairs"  # same shots, same pair rows
        others[tag] = d2
    assert "val" in a.eval_splits, "val picks the epoch"
    for seed in a.seeds:
        if a.score_saved:  # the val-chosen weights of an earlier run, scored on pairs whose features appeared since
            ck = torch.load(f"{a.out_dir}/model_{a.name}_{seed}.pt", map_location=dev, weights_only=True)
            assert ck["features"] == a.features and ck["dim"] == d.feats.shape[1], (ck["features"], ck["dim"])
            model = PairMLP(ck["dim"], ck["hidden"], 0.0, channels=ck.get("channels", "both")).to(dev)
            model.load_state_dict(ck["state"])
            write_preds(model, d, others, a.out_dir, a.name, seed, dev)
            print(f"seed {seed}: rescored {len(d.keep)} pairs with the saved epoch-{ck['epoch']} model", flush=True)
            continue
        t_train = time.time()
        model, curves, best = fit(d, a.hidden, a.dropout, a.lr, a.wd, a.epochs, a.batch_size, seed, eval_splits=tuple(a.eval_splits),
                                  noise=a.noise, in_drop=a.in_drop, fresh=a.fresh_pairs, channels=a.channels)
        train_s = time.time() - t_train
        if a.save_model:  # state holds the train-pair standardization (mu, sd), so the file alone reproduces the scores
            torch.save({"state": model.state_dict(), "dim": d.feats.shape[1], "hidden": a.hidden, "features": a.features, "channels": a.channels,
                        "epoch": best["epoch"]}, f"{a.out_dir}/model_{a.name}_{seed}.pt")
        write_preds(model, d, others, a.out_dir, a.name, seed, dev)
        with open(f"{a.out_dir}/curves_{a.name}_{seed}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["epoch", "split", "loss", "auc", "acc"])
            w.writeheader()
            w.writerows(curves)
        info = {"features": a.features, "seed": seed, "best_epoch": best["epoch"], "best_val_auc": round(best["auc"], 4),
                "train_s": round(train_s, 1), "epochs": a.epochs, "hidden": a.hidden, "dropout": a.dropout, "lr": a.lr,
                "wd": a.wd, "batch_size": a.batch_size, "noise": a.noise, "in_drop": a.in_drop,
                "fresh_pairs": a.fresh_pairs, "center": a.center, "channels": a.channels, "pairs_scored": len(d.keep), "train_pairs": len(d.sel["train"]),
                "train_frac": a.train_frac, "subset_seed": a.subset_seed,
                "pool_shots": a.pool_shots, "pool_size": sum(len(mp.shots) for mp in d.pool)}
        Path(f"{a.out_dir}/preds_{a.name}_{seed}.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
