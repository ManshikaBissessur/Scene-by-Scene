#!/usr/bin/env python3
"""
Check whether your copy of a film is the version the labels were made on.

Labels are per shot, and shots (shots/{imdb_id}.txt) are ranges of decoded frame
indices of our copy. They only line up with your copy if it has the same frame rate
and the same frames. This compares your file's fps, frame count and duration (ffprobe)
with ours in films.tsv:

  MATCH      same fps, frame count within 2 frames of ours (either the container's
             count or the number of frames our shot list covers -- for a few films the
             two differ by up to ~40 frames, because container frame counts are not
             always exact)
  CLOSE      same fps, length within --tolerance seconds (default 2) -- probably the
             same cut with different trailing frames; shot ranges should hold, but
             spot-check a few boundaries
  MISMATCH   different fps or a different length: a different cut, edition or
             conversion. Shot indices will NOT line up; find another copy.

It cannot detect a copy that has the same length but a shifted start (e.g. a different
studio logo of equal length) -- spot-check the first few shot boundaries.

    python tools/check_video.py my_copy.mp4 tt0110912
    python tools/check_video.py my_copy.mkv tt0110912 --count-frames   # no frame count in header
"""
import argparse
import csv
import json
import subprocess
from fractions import Fraction
from pathlib import Path

FILMS = Path(__file__).resolve().parent.parent / "films.tsv"


def probe(path, count_frames):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames"
           ":format=duration", "-of", "json", str(path)]
    if count_frames:
        cmd.insert(1, "-count_frames")
    j = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    st = j["streams"][0]
    n = st.get("nb_read_frames") if count_frames else st.get("nb_frames")
    return (Fraction(st["r_frame_rate"]), Fraction(st.get("avg_frame_rate") or "0/1"),
            int(n) if n not in (None, "N/A") else None, float(j["format"]["duration"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("video")
    ap.add_argument("imdb_id")
    ap.add_argument("--films", default=str(FILMS), help="films.tsv (default: the repo's)")
    ap.add_argument("--count-frames", action="store_true",
                    help="decode the whole file to count frames (slow; use when the "
                         "container does not record a frame count, e.g. mkv)")
    ap.add_argument("--tolerance", type=float, default=2.0,
                    help="length difference in seconds still reported as CLOSE (default 2)")
    args = ap.parse_args()

    rows = {r["imdb_id"]: r for r in csv.DictReader(open(args.films), delimiter="\t")}
    if args.imdb_id not in rows:
        ap.error(f"{args.imdb_id} is not in {args.films}")
    ref = rows[args.imdb_id]
    fps, avg_fps, nb, dur = probe(args.video, args.count_frames)

    print(f"{args.imdb_id}  {ref['title']}")
    print(f"  ours : fps {ref['fps'] or '?':>11}  frames {ref['nb_frames'] or '?':>7}  "
          f"duration {ref['duration_s'] or '?'} s")
    print(f"  yours: fps {f'{fps.numerator}/{fps.denominator}':>11}  frames "
          f"{nb if nb is not None else '?':>7}  duration {dur:.3f} s")
    if avg_fps and abs(float(avg_fps) - float(fps)) > 0.01:
        print(f"  note : average fps {float(avg_fps):.3f} != nominal {float(fps):.3f}: variable "
              f"frame rate. Convert to constant frame rate first, or frame indices will drift.")

    if ref["shot_frames"] == "movienet_copy":
        need = int(ref["last_shot_end_frame"]) + 1
        print(f"  This film's shots are numbered on MovieNet's copy, for which we have no "
              f"fps/duration. Its shots cover frames 0-{need - 1} ({need} frames).")
        print("VERDICT: UNKNOWN (compare your frame count with the number above)")
        return

    ref_fps, ref_dur = Fraction(ref["fps"]), float(ref["duration_s"])
    ref_counts = {int(ref["nb_frames"]), int(ref["last_shot_end_frame"]) + 1}
    if fps != ref_fps:
        verdict = "MISMATCH (frame rate differs)"
    elif nb is not None and min(abs(nb - r) for r in ref_counts) <= 2:
        verdict = "MATCH"
    elif abs(dur - ref_dur) <= args.tolerance:
        verdict = (f"CLOSE (same fps, length within {args.tolerance:g} s; "
                   f"spot-check a few shot boundaries)")
    else:
        diff = dur - ref_dur
        verdict = f"MISMATCH (length differs by {diff:+.1f} s, {100 * diff / ref_dur:+.1f}%)"
    if nb is None and verdict != "MATCH":
        verdict += "  [no frame count in header; rerun with --count-frames]"
    print("VERDICT:", verdict)


if __name__ == "__main__":
    main()
