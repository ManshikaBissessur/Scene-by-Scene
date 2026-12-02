#!/usr/bin/env python3
"""
Decode the three key-frames of every shot from your copy of a film.

Reads shots/{imdb_id}.txt ("start end kf0 kf1 kf2", 0-based decoded-frame indices)
and writes
    <out>/{imdb_id}/shot_XXXX_img_{0,1,2}.jpg
the layout BaSSL (IMG_PATH) and other MovieNet-style models read. Frames are resized
to a height of 240 px keeping the aspect ratio, JPEG quality 95 -- the size of
MovieNet's released key-frames and of the key-frames used for Scene-by-Scene.

Check your copy first (tools/check_video.py): the frame indices refer to the
reference copy, so on a different cut they point at the wrong frames. Note that for
films taken from MovieNet the models were trained on MovieNet's released key-frame
JPEGs; key-frames decoded from video match them in content but not bit-for-bit.

    python tools/extract_keyframes.py my_copy.mp4 tt0047396 --out keyframes/
    python tools/extract_keyframes.py my_copy.mp4 tt0047396 --out <bassl>/data/movienet/240P_frames
"""
import argparse
import shutil
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
HEIGHT = 240


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("video")
    ap.add_argument("imdb_id")
    ap.add_argument("--out", required=True, help="root directory; {imdb_id}/ is created in it")
    args = ap.parse_args()

    shots = [[int(x) for x in l.split()[:5]]
             for l in open(REPO / "shots" / f"{args.imdb_id}.txt") if l.strip()]
    wanted = {}                                   # frame index -> [(shot, j), ...]
    for sid, (_s, _e, *kfs) in enumerate(shots):
        for j, kf in enumerate(kfs):
            wanted.setdefault(kf, []).append((sid, j))

    out_dir = Path(args.out) / args.imdb_id
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    cap = cv2.VideoCapture(args.video)
    frame_no, last, written = 0, max(wanted), 0
    while frame_no <= last:                       # one sequential pass, no seeking
        ok, img = cap.read()
        if not ok:
            break
        if frame_no in wanted:
            h, w = img.shape[:2]
            img = cv2.resize(img, (int(round(w * HEIGHT / h)), HEIGHT), interpolation=cv2.INTER_AREA)
            for sid, j in wanted[frame_no]:
                cv2.imwrite(str(tmp / f"shot_{sid:04d}_img_{j}.jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                written += 1
        frame_no += 1
    cap.release()

    if written != 3 * len(shots):
        shutil.rmtree(tmp)
        raise SystemExit(f"video ended at frame {frame_no}, before frame {last}: wrote "
                         f"{written} of {3 * len(shots)} key-frames. Is this the matching "
                         f"copy? (tools/check_video.py)")
    shutil.rmtree(out_dir, ignore_errors=True)
    tmp.rename(out_dir)
    print(f"{args.imdb_id}: {written} key-frames for {len(shots)} shots -> {out_dir}")


if __name__ == "__main__":
    main()
