#!/usr/bin/env python3
"""
Shot detection exactly as used to build shots/{imdb_id}.txt.

You do NOT need to run this to use the dataset: the labels index into the shot lists
shipped in shots/, and re-detecting on your copy of a film will not reproduce them
unless your copy is frame-identical to ours (tools/check_video.py). It is here so the
shot lists are reproducible and so new films can be cut the same way.

Two detectors, chosen per film by films.tsv's shot_detector column:

  movienet_tools_hsv   (--detector movienet) movienet-tools' ShotDetector with its
                       defaults, as MovieNet ran it, so new films get the same notion of
                       "shot" as MovieNet's. Needs a clone of
                       https://github.com/movienet/movienet-tools (pass --movienet-tools).
  pyscenedetect_luma   (--detector luma) for black-and-white films. The HSV detector
                       scores mean(|dH|,|dS|,|dV|) and H = S = 0 on grayscale frames, so it
                       only cuts on fades and returns 1-3 shots per film. PySceneDetect's
                       ContentDetector(luma_only=True) scores |dV| alone; library defaults
                       (threshold 27, min length 15 frames), nothing tuned.
  movienet_318         MovieNet's released shot lists for its 318 annotated films,
                       re-indexed onto our frames. Not produced by this script.

Output format (MovieNet's shot_txt): one line per shot, "start end kf0 kf1 kf2",
0-based frame indices of the decoded video, end inclusive, kf_k the key-frame
positions start + k * int(((end_excl - 1) - start) / 4). Frame i is the i-th decoded
frame, so the input should be constant frame rate.

    python detect_shots.py film.mp4 out.txt --detector luma
    python detect_shots.py film.mp4 out.txt --detector movienet --movienet-tools ~/movienet-tools
"""
import argparse
import os
import shutil
import sys
import tempfile


def detect_movienet(video, movienet_tools):
    import cv2
    # movienet-tools predates cv2.split returning a tuple
    _split = cv2.split
    cv2.split = lambda m, mv=None: list(_split(m) if mv is None else _split(m, mv))
    # import shotdetect directly: movienet/tools/__init__ pulls in its crawler deps
    sys.path.insert(0, os.path.join(os.path.abspath(movienet_tools), "movienet", "tools"))
    from shotdetect import ShotDetector
    work = tempfile.mkdtemp()
    try:
        ShotDetector(print_list=False, save_keyf=False, save_keyf_txt=True,
                     split_video=False, begin_frame=None, end_frame=None).shotdetect(video, work)
        name = os.path.splitext(os.path.basename(video))[0]
        with open(os.path.join(work, "shot_txt", f"{name}.txt")) as f:
            return [[int(x) for x in l.split()[:5]] for l in f if l.strip()]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def detect_luma(video):
    from scenedetect import ContentDetector, SceneManager, open_video
    v = open_video(video, backend="opencv")
    sm = SceneManager()
    sm.add_detector(ContentDetector(luma_only=True))
    sm.detect_scenes(v, show_progress=False)
    shots = []
    for start, end in sm.get_scene_list(start_in_scene=True):   # end is exclusive
        s, e = start.get_frames(), end.get_frames()
        inc = int(((e - 1) - s) / 4)
        shots.append([s, e - 1, s + inc, s + 2 * inc, s + 3 * inc])
    return shots


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("video")
    ap.add_argument("out", help="shot list to write")
    ap.add_argument("--detector", choices=["movienet", "luma"], required=True)
    ap.add_argument("--movienet-tools", help="path to a movienet-tools clone (--detector movienet)")
    args = ap.parse_args()
    if args.detector == "movienet":
        if not args.movienet_tools:
            ap.error("--detector movienet needs --movienet-tools")
        shots = detect_movienet(args.video, args.movienet_tools)
    else:
        shots = detect_luma(args.video)
    with open(args.out, "w") as f:
        f.writelines(" ".join(map(str, s)) + "\n" for s in shots)
    print(f"{len(shots)} shots -> {args.out}")


if __name__ == "__main__":
    main()
