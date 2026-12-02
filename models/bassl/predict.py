#!/usr/bin/env python3
"""
Scene-boundary prediction with the Scene-by-Scene BaSSL checkpoint.

Input: per-shot BaSSL features, as written by upstream BaSSL's
pretrain/extract_shot_repr.py with the bassl_40epoch encoder
(<bassl>/data/movienet/features/bassl_40epoch/{imdb_id}/shot_XXXX.npy); see README.md.
Output: one {imdb_id}.txt per film in the label format, scored by tools/eval_sbs.py,
and optionally per-shot probabilities for AP.

Inference follows the code that produced the reported results exactly:
  * shot i is scored from a window of 17 shot features, i-8 .. i+8, with indices
    clipped to the film (edge shots repeat the first or last shot);
  * the CRN (trn.py, unchanged from the training code) pools the centre token and a
    linear head gives P(shot i is the last shot of a scene);
  * a shot is a boundary if P >= threshold (stored with the checkpoint, tuned on the
    validation split);
  * the last shot of a film gets no prediction (BaSSL scores N-1 of N shots), so the
    files have N-1 lines. tools/eval_sbs.py handles this; it is how the reported
    numbers were produced.

    python models/bassl/predict.py \\
        --checkpoint sbs_bassl.safetensors \\
        --features <bassl>/data/movienet/features/bassl_40epoch \\
        --split test_human --out preds/bassl
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trn import TransformerCRN  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


class _Cfg(dict):
    """trn.py reads its config both as a mapping and by attribute."""
    __getattr__ = dict.__getitem__


class BaSSLBoundary(nn.Module):
    def __init__(self, crn_cfg):
        super().__init__()
        self.crn = TransformerCRN(_Cfg(crn_cfg))
        self.head_sbd = nn.Linear(crn_cfg["hidden_size"], 2)

    @torch.no_grad()
    def forward(self, windows):
        _, pooled = self.crn(windows, mask=None)
        return torch.softmax(self.head_sbd(pooled), dim=1)[:, 1]


def load_model(path, device):
    meta = json.loads(Path(path).with_suffix(".json").read_text())
    model = BaSSLBoundary(meta["crn"])
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.to(device).eval(), meta


def film_probs(model, feat_dir, n_shots, half, device, batch_size):
    feats = []
    for sid in range(n_shots):
        f = np.load(feat_dir / f"shot_{sid:04d}.npy")
        feats.append(f.mean(0) if f.ndim > 1 else f)
    feats = torch.from_numpy(np.stack(feats)).float()
    last = n_shots - 1                       # windows clip to the film's last shot
    sids = list(range(n_shots - 1))          # the last shot itself is not scored
    probs = []
    for i in range(0, len(sids), batch_size):
        idx = [np.clip(np.arange(s - half, s + half + 1), 0, last) for s in sids[i:i + batch_size]]
        probs.append(model(feats[np.stack(idx)].to(device)).cpu())
    return sids, torch.cat(probs).numpy() if probs else np.zeros(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True,
                    help="sbs_bassl.safetensors (its .json must sit next to it)")
    ap.add_argument("--features", required=True,
                    help="directory with {imdb_id}/shot_XXXX.npy BaSSL features")
    ap.add_argument("--split", default="test_human", help="split of splits/sbs.json")
    ap.add_argument("--ids", nargs="+", help="score these films instead of a split")
    ap.add_argument("--out", required=True, help="output directory for {imdb_id}.txt")
    ap.add_argument("--prob-out", help="also write per-shot probabilities here (for AP)")
    ap.add_argument("--threshold", type=float,
                    help="override the checkpoint's tuned threshold")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, meta = load_model(args.checkpoint, args.device)
    thr = meta["threshold"] if args.threshold is None else args.threshold
    half = meta["neighbor_size"]
    films = args.ids or json.loads((REPO / "splits/sbs.json").read_text())[args.split]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pout = Path(args.prob_out) if args.prob_out else None
    if pout:
        pout.mkdir(parents=True, exist_ok=True)
    for mid in films:
        n = sum(1 for l in open(REPO / "shots" / f"{mid}.txt") if l.strip())
        sids, probs = film_probs(model, Path(args.features) / mid, n, half,
                                 args.device, args.batch_size)
        (out / f"{mid}.txt").write_text(
            "".join(f"{s:04d} {int(p >= thr)}\n" for s, p in zip(sids, probs)))
        if pout:
            (pout / f"{mid}.txt").write_text(
                "".join(f"{s:04d} {p:.6f}\n" for s, p in zip(sids, probs)))
    print(f"{len(films)} films -> {out}  (threshold {thr:.4f})")


if __name__ == "__main__":
    main()
