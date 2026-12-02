#!/usr/bin/env python3
"""
Write the annotation file upstream BaSSL needs to extract features for Scene-by-Scene
films.

Upstream BaSSL's pretrain/extract_shot_repr.py extracts one feature per record of
<bassl>/data/movienet/anno/anno.trainvaltest.ndjson, one record per shot:
    {"video_id": "tt0047396", "shot_id": "0000", "num_shot": 792}
This script writes that file for the chosen films from shots/, listing EVERY shot:
predict.py scores shots 0..N-2 but its windows read shot N-1's feature too.
Labels are not needed for extraction and are not written.

    python models/bassl/make_anno.py --bassl-root <path-to-bassl-clone>/bassl --split test
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bassl-root", required=True,
                    help="the bassl/ directory of an upstream BaSSL clone")
    ap.add_argument("--split", default="test", help="split of splits/sbs.json (default: test)")
    ap.add_argument("--ids", nargs="+", help="these films instead of a split")
    args = ap.parse_args()

    films = args.ids or json.loads((REPO / "splits/sbs.json").read_text())[args.split]
    out = Path(args.bassl_root) / "data/movienet/anno/anno.trainvaltest.ndjson"
    out.parent.mkdir(parents=True, exist_ok=True)
    n_rec = 0
    with open(out, "w") as f:
        for mid in films:
            n = sum(1 for l in open(REPO / "shots" / f"{mid}.txt") if l.strip())
            for sid in range(n):
                f.write(json.dumps({"video_id": mid, "shot_id": f"{sid:04d}", "num_shot": n}) + "\n")
            n_rec += n
    print(f"{len(films)} films, {n_rec} shots -> {out}")


if __name__ == "__main__":
    main()
