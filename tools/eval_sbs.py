"""
Score shot-level scene-boundary predictions against Scene-by-Scene ground truth.

Release copy of the evaluator behind the paper's numbers; only paths, the --gt/--split
choices and this docstring differ from the original, the scoring code does not.

Predictions: a directory of {imdb_id}.txt files, one line per shot, "SHOT LABEL",
LABEL 1 = last shot of a scene. The movie's last shot is inferred from the highest
index present, so write every shot. For AP, add --prob-dir with "{shot} {probability}"
files for the same films.

    python tools/eval_sbs.py --pred-dir my_preds/ --gt reconciled --split test_human
    python tools/eval_sbs.py --pred-dir my_preds/ --gt sbs        --split test_imsdb
    python tools/eval_sbs.py --pred-dir my_preds/ --prob-dir my_probs/ --gt reconciled --split test_human

The run errors out if any film of the split lacks a prediction or GT file; a mean over
a subset is not comparable to a full-split one (--allow-partial overrides). --gt-dir
scores against any other directory of label files. The --seg-exp/--align-exp options
are not used in this release.

Results go to results/{tag}/{gt}/tol{tolerance}/miou_{label_mode}_{matching}.json.
"""
import json
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

_EVAL_DIR     = Path(__file__).resolve().parent
_ROOT         = _EVAL_DIR.parent
_SBS_DIR = _ROOT / "labels" / "sbs"
_RESULTS_DIR  = _ROOT / "results"
_SPLITS_FILE  = _ROOT / "splits" / "sbs.json"

GT_DIRS = {
    "reconciled": _ROOT / "labels" / "human" / "reconciled",
    "sbs":        _SBS_DIR,
}

# ---------------------------------------------------------------------------
# Boundary files
# ---------------------------------------------------------------------------

def load_ambiguous_shots(gt_path: Path) -> set[int]:
    """Return shot indices labelled -1 (ambiguous) in the GT file."""
    ignore: set[int] = set()
    for line in gt_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if int(parts[1]) == -1:
            ignore.add(int(parts[0]))
    return ignore


def load_boundary_scenes(path: Path, soft: bool = False) -> list[tuple[int, int]]:
    """
    Parse a boundary file into a list of (start_shot, end_shot) scene ranges.
    Lines: "shot_idx label"  — label 1 = last shot of scene, 0 = not, -1 = ambiguous.
    hard (soft=False): -1 treated as 0 (not a boundary)
    soft (soft=True):  -1 treated as 1 (is a boundary)

    Used for both GT files and prediction files -- they share this format, and
    predictions only ever contain 0/1.
    """
    boundaries = []
    max_shot = 0
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        shot, label = int(parts[0]), int(parts[1])
        max_shot = max(max_shot, shot)
        if label == 1 or (soft and label == -1):
            boundaries.append(shot)

    boundaries.sort()

    scenes = []
    start = 0
    for end in boundaries:
        scenes.append((start, end))
        start = end + 1
    if start <= max_shot:
        scenes.append((start, max_shot))
    return scenes


def scenes_to_boundaries(scenes: list[tuple[int, int]]) -> list[int]:
    """
    Inverse of load_boundary_scenes: the end shot of every scene except the last,
    matching the GT label=1 convention.
    """
    return sorted(e for _, e in scenes[:-1])


def load_predicted_scenes(pred_path: Path) -> list[tuple[int, int]]:
    """
    (start_shot, end_shot) for each predicted scene. Predictions never carry -1,
    so the hard reading is always the right one.
    """
    return load_boundary_scenes(pred_path, soft=False)


# Backwards-compatible alias -- other eval scripts import this name.
load_gt_scenes = load_boundary_scenes

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union if union > 0 else 0.0


def merge_at_ambiguous(pred: list[tuple[int, int]],
                       ignore_shots: set[int],
                       tolerance: int = 0) -> list[tuple[int, int]]:
    """
    Merge adjacent predicted scenes whose shared boundary is at an ambiguous GT shot.

    The boundary between two scenes is the earlier scene's END shot (label 1 = last
    shot of a scene), i.e. scene[0] - 1, and it must equal the ambiguous shot exactly.
    `tolerance` is accepted for call compatibility but deliberately unused. The old
    rule, abs(scene[0] - igs) <= tolerance, was off by one and, at the F1 tolerance
    of 1, merged away predicted boundaries at igs-2..igs -- deleting correct
    boundaries that sit next to an ambiguous shot. That made a label set score
    < 1 mIoU against itself and made mIoU fall as -1 marks were added to the GT.
    The GT side reads -1 as 0 (no boundary), so exact-shot merging puts prediction
    and GT on the same footing at that shot and nowhere else.
    """
    merged = [pred[0]]
    for scene in pred[1:]:
        if scene[0] - 1 in ignore_shots:
            merged[-1] = (merged[-1][0], scene[1])
        else:
            merged.append(scene)
    return merged


def compute_miou_parts(pred: list[tuple[int, int]], gt: list[tuple[int, int]],
                       ignore_shots: set[int] | None = None,
                       tolerance: int = 0,
                       matching: str = "max") -> tuple[float, int, float, int]:
    """
    (sum_gt_iou, n_gt, sum_pred_iou, n_pred) -- the unaveraged parts of compute_miou.

    Exposed so a caller can pool them across movies for a MICRO mIoU, which weights
    every scene equally rather than every movie equally. compute_miou divides these
    same numbers per movie, so the two cannot drift apart.
    """
    if ignore_shots:
        pred = merge_at_ambiguous(pred, ignore_shots, tolerance)
    if not pred or not gt:
        return 0.0, len(gt), 0.0, len(pred)

    iou_matrix = np.array([[iou(p, g) for p in pred] for g in gt])  # (n_gt, n_pred)

    if matching == "hungarian":
        gt_idx, pred_idx = linear_sum_assignment(-iou_matrix)
        matched = iou_matrix[gt_idx, pred_idx]
        # unmatched scenes contribute IoU=0, so one sum serves both directions
        return float(matched.sum()), len(gt), float(matched.sum()), len(pred)

    return (float(iou_matrix.max(axis=1).sum()), len(gt),    # each GT   → best pred
            float(iou_matrix.max(axis=0).sum()), len(pred))  # each pred → best GT


def compute_miou(pred: list[tuple[int, int]], gt: list[tuple[int, int]],
                 ignore_shots: set[int] | None = None,
                 tolerance: int = 0,
                 matching: str = "max") -> float:
    """
    Symmetric mIoU: average of recall-mIoU (GT→pred) and precision-mIoU (pred→GT).
    matching="max":      each scene picks its best partner independently (allows many-to-one).
    matching="hungarian": one-to-one optimal assignment; unmatched scenes contribute IoU=0.
    Predicted scenes split by an ambiguous (-1) boundary are merged before scoring.
    """
    sum_gt, n_gt, sum_pred, n_pred = compute_miou_parts(
        pred, gt, ignore_shots=ignore_shots, tolerance=tolerance, matching=matching)
    if n_gt == 0 or n_pred == 0:
        return 0.0
    return (sum_gt / n_gt + sum_pred / n_pred) / 2


def load_shot_probs(path: Path) -> dict[int, float]:
    """Parse a "<shot_id> <prob>" file into {shot: probability}."""
    probs = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        probs[int(parts[0])] = float(parts[1])
    return probs


def load_shot_labels(gt_path: Path) -> dict[int, int]:
    """Parse a GT boundary file into {shot: label}, keeping -1 as -1."""
    labels = {}
    for line in gt_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        labels[int(parts[0])] = int(parts[1])
    return labels


def compute_ap(pairs: list[tuple[int, float]]) -> float:
    """
    Average precision over (label, probability) pairs pooled across movies.

    sklearn's average_precision_score on one pooled array, matching how the
    baselines report their own AP (bassl/finetune/utils/metric.py concatenates
    every batch of the split before scoring), so these numbers sit on the same
    scale as the published ones.

    AP ranks shots by score, so it is threshold-independent: a model's facevalue
    and maxF1 variants share one AP. Ambiguous (-1) shots must be dropped by the
    caller -- scoring them as negatives would penalise a model for firing on a
    boundary the annotators could not decide, which is the opposite of what the
    -1 masking is for.
    """
    if not pairs:
        return float("nan")
    labels = np.asarray([lab for lab, _ in pairs], dtype=np.int64)
    scores = np.asarray([p for _, p in pairs], dtype=np.float64)
    if labels.max() == labels.min():          # one class only: AP is undefined
        return float("nan")

    # sklearn.metrics.average_precision_score, reimplemented so this module keeps
    # its numpy/scipy-only dependencies (the repo's eval venv has no sklearn).
    # Verified equal to sklearn's to ~1e-15 on every run in run_all_evals.sh.
    # Samples sharing a score collapse into one threshold point, as sklearn's
    # _binary_clf_curve does -- otherwise ties would be scored in whatever order
    # they happened to be read in.
    order  = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    scores = scores[order]

    distinct       = np.where(np.diff(scores))[0]
    threshold_idxs = np.r_[distinct, labels.size - 1]
    tps = np.cumsum(labels)[threshold_idxs]
    fps = 1 + threshold_idxs - tps

    precision = tps / (tps + fps)
    recall    = tps / tps[-1]
    # AP = sum_n (R_n - R_{n-1}) * P_n, with R_-1 = 0. No interpolation.
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def compute_f1_counts(pred: list[tuple[int, int]], gt: list[tuple[int, int]],
                      tolerance: int = 0,
                      ignore_shots: set[int] | None = None) -> tuple[int, int, int]:
    """
    (tp, effective_pred, n_gt) -- the raw counts behind compute_f1.

    Exposed so a caller can pool them across movies for a MICRO F1, which weights
    every boundary equally rather than every movie equally. compute_f1 divides these
    same numbers per movie, so the two cannot drift apart.
    """
    pred_bounds = scenes_to_boundaries(pred)
    gt_bounds   = scenes_to_boundaries(gt)

    if not pred_bounds or not gt_bounds:
        # Still report the denominators: a movie the model gave no boundaries for
        # must contribute its GT boundaries to a pooled recall, not vanish from it.
        return 0, len(pred_bounds), len(gt_bounds)

    matched_gt   = set()
    matched_pred = set()
    tp = 0
    for pi, pb in enumerate(pred_bounds):
        best_dist, best_gi = float("inf"), -1
        for gi, gb in enumerate(gt_bounds):
            if gi in matched_gt:
                continue
            d = abs(pb - gb)
            if d <= tolerance and d < best_dist:
                best_dist, best_gi = d, gi
        if best_gi >= 0:
            matched_gt.add(best_gi)
            matched_pred.add(pi)
            tp += 1

    # unmatched predictions that fall on an ambiguous shot are neutral (not FP)
    neutral = 0
    if ignore_shots:
        for pi, pb in enumerate(pred_bounds):
            if pi not in matched_pred:
                if any(abs(pb - igs) <= tolerance for igs in ignore_shots):
                    neutral += 1

    effective_pred = len(pred_bounds) - neutral
    return tp, effective_pred, len(gt_bounds)


def prf_from_counts(tp: int, effective_pred: int, n_gt: int) -> tuple[float, float, float]:
    """(precision, recall, f1) from pooled or per-movie counts -- one formula, both scopes."""
    precision = tp / effective_pred if effective_pred > 0 else 0.0
    recall    = tp / n_gt if n_gt > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def compute_f1(pred: list[tuple[int, int]], gt: list[tuple[int, int]],
               tolerance: int = 0,
               ignore_shots: set[int] | None = None) -> tuple[float, float, float]:
    """
    Boundary-level F1 with a shot-level tolerance window.
    A predicted boundary is a TP if it falls within ±tolerance shots of an
    unmatched GT boundary (greedy, closest-first matching).
    Predicted boundaries that land within ±tolerance of an ambiguous (-1) GT
    shot are neither TP nor FP and are excluded from the precision denominator.
    Returns (precision, recall, f1).
    """
    return prf_from_counts(*compute_f1_counts(
        pred, gt, tolerance=tolerance, ignore_shots=ignore_shots))


# ---------------------------------------------------------------------------
# Movie selection
# ---------------------------------------------------------------------------

def load_split(name: str) -> set[str]:
    """
    Movie IDs in one split (train/val/test/test_human/test_imsdb/all) of
    splits/sbs.json.

    Keys starting with "_" are metadata, not splits. JSON cannot carry comments,
    so the manifest records things like which movies test24 drops as such a key;
    they are not selectable and are excluded from the breakdown.
    """
    if not _SPLITS_FILE.exists():
        raise ValueError(f"split manifest not found: {_SPLITS_FILE}")
    splits = json.loads(_SPLITS_FILE.read_text())
    if name.startswith("_") or name not in splits:
        selectable = sorted(k for k in splits if not k.startswith("_"))
        raise ValueError(f"unknown split {name!r}; available: {', '.join(selectable)}")
    return set(splits[name])


def split_breakdown(ids) -> dict[str, int]:
    """
    How many of `ids` fall in each named split, so a result file states on its face
    whether it mixed train and test. "all" is skipped since it subsumes the others,
    and so are the "_"-prefixed metadata keys.
    """
    if not _SPLITS_FILE.exists():
        return {}
    splits = json.loads(_SPLITS_FILE.read_text())
    ids = set(ids)
    out = {k: len(ids & set(v)) for k, v in splits.items()
           if k != "all" and not k.startswith("_")}
    out = {k: n for k, n in out.items() if n}
    unlisted = ids - {m for v in splits.values() for m in v}
    if unlisted:
        out["unlisted"] = len(unlisted)
    return out


def _fmt(ids: list[str], limit: int = 5) -> str:
    shown = ", ".join(ids[:limit])
    return shown + (f", ... (+{len(ids) - limit})" if len(ids) > limit else "")


def select_movies(pred_dir: Path, gt_dir: Path,
                  split: str | None = None,
                  ids: list[str] | None = None,
                  allow_partial: bool = False) -> tuple[list[str], dict]:
    """
    Decide which movies a run covers, and record why.

    With a split (the default is "test") the manifest's list is the *required*
    set: every movie in it must have both a prediction and a GT file, else we
    refuse rather than quietly report a mean over a subset -- means over different
    movie sets are not comparable, so a partial run must never be mistaken for a
    full one. allow_partial scores what is present and marks the result
    incomplete. split=None falls back to plain pred ∩ gt.

    Raises ValueError on an incomplete split; the caller turns that into a CLI error.
    """
    pred_ids = {p.stem for p in pred_dir.glob("tt*.txt")}
    gt_ids   = {p.stem for p in gt_dir.glob("tt*.txt")}

    info: dict = {
        "split":        split,
        "split_size":   None,
        "complete":     True,
        "missing_pred": [],
        "missing_gt":   [],
        "skipped":      [],
    }

    if split:
        required = load_split(split)
        missing_pred = sorted(required - pred_ids)
        missing_gt   = sorted(required - gt_ids)
        selected     = required & pred_ids & gt_ids
        info.update(split_size=len(required),
                    missing_pred=missing_pred,
                    missing_gt=missing_gt)

        if missing_pred or missing_gt:
            info["complete"] = False
            if not allow_partial:
                bits = []
                if missing_pred:
                    bits.append(f"no prediction for {len(missing_pred)} ({_fmt(missing_pred)})")
                if missing_gt:
                    bits.append(f"no GT for {len(missing_gt)} ({_fmt(missing_gt)})")
                raise ValueError(
                    f"{split} split has {len(required)} movies but " + "; ".join(bits) +
                    f".\nPass --allow-partial to score the {len(selected)} present anyway."
                )
    else:
        selected = pred_ids & gt_ids
        info["skipped"] = sorted(pred_ids - gt_ids)

    if ids:
        want    = set(ids)
        unknown = sorted(want - selected)
        if unknown:
            print(f"WARNING: --ids missing from prediction and/or GT dir, ignoring: {_fmt(unknown)}")
        selected = selected & want

    return sorted(selected), info

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(pred_dir: Path, gt_dir: Path, ids: list[str],
             soft: bool = False,
             tolerance: int = 1,
             matching: str = "max",
             prob_dir: Path | None = None,
             verbose: bool = True) -> dict:
    """
    Score one prediction directory against one GT directory over `ids`.
    Returns {"movies": {mid: {...}}, "mean_miou": float, "mean_f1": float, "ap": ...}.

    BOTH AVERAGINGS ARE REPORTED, because they answer different questions and can
    rank models differently when movie lengths vary a lot:
      mean_miou / mean_f1   MACRO -- every movie counts once, so a 12-shot clip
                            weighs the same as a 300-shot one.
      micro_miou / micro_f1 MICRO -- counts are pooled first, so every scene (mIoU)
                            or boundary (F1) counts once and long movies dominate.
    Per-movie entries are unchanged and always macro-style ratios.

    AP is only computed when `prob_dir` is given, because it needs the per-shot
    score rather than the binarised boundary file. Like the micro figures it is
    pooled over every shot of every movie -- that is the convention the baselines
    report their own AP under. It is also threshold-independent, so a model's
    facevalue and maxF1 runs share one AP.
    """
    per_movie = {}
    ap_pairs: list[tuple[int, float]] = []
    ap_missing: list[str] = []
    ap_n_ambiguous = 0     # shots dropped from AP for being labelled -1
    ap_n_unscored  = 0     # shots dropped because the model gave them no score

    # Pooled numerators/denominators for the micro figures.
    m_tp = m_pred = m_gt = 0                      # boundaries, for micro F1
    m_sum_gt = m_sum_pred = 0.0                   # scene IoU mass, for micro mIoU
    m_n_gt = m_n_pred = 0                         # scene counts, for micro mIoU

    for mid in ids:
        gt_path   = gt_dir   / f"{mid}.txt"
        pred_path = pred_dir / f"{mid}.txt"

        gt_scenes    = load_boundary_scenes(gt_path, soft=soft)
        ignore_shots = load_ambiguous_shots(gt_path)
        pred_scenes  = load_predicted_scenes(pred_path)

        # Compute the parts once, then derive the per-movie ratios from them and
        # pool the same numbers for the micro figures -- macro and micro can then
        # never disagree about what was counted.
        sum_gt, n_gt, sum_pred, n_pred = compute_miou_parts(
            pred_scenes, gt_scenes, ignore_shots=ignore_shots,
            tolerance=tolerance, matching=matching)
        miou = 0.0 if (n_gt == 0 or n_pred == 0) else \
            (sum_gt / n_gt + sum_pred / n_pred) / 2
        m_sum_gt += sum_gt; m_n_gt += n_gt
        m_sum_pred += sum_pred; m_n_pred += n_pred

        tp, eff_pred, gt_n = compute_f1_counts(
            pred_scenes, gt_scenes, tolerance=tolerance, ignore_shots=ignore_shots)
        p, r, f1 = prf_from_counts(tp, eff_pred, gt_n)
        m_tp += tp; m_pred += eff_pred; m_gt += gt_n

        movie_ap = None
        if prob_dir is not None:
            prob_path = prob_dir / f"{mid}.txt"
            if not prob_path.exists():
                ap_missing.append(mid)
            else:
                probs  = load_shot_probs(prob_path)
                labels = load_shot_labels(gt_path)
                # A film's final shot is not a candidate boundary: there is no next
                # shot to split from, and label sets disagree on how to mark it
                # (SbS files say 1, the reannotated ones 0). Most models never
                # score it, but those that do (MEGA, Scene-VLM) would otherwise get
                # one fake positive per film against SbS labels.
                final_shot = max(labels, default=None)
                labels = {s: y for s, y in labels.items() if s != final_shot}
                # Only shots the GT labels 0 or 1 and the model scored. -1 shots
                # are dropped outright: counting them as negatives would punish a
                # model for firing on a boundary the annotators could not decide.
                pairs = [(labels[s], probs[s]) for s in sorted(labels)
                         if labels[s] != -1 and s in probs]
                ap_n_ambiguous += sum(1 for s in labels if labels[s] == -1)
                ap_n_unscored  += sum(1 for s in labels
                                      if labels[s] != -1 and s not in probs)
                ap_pairs += pairs
                movie_ap = compute_ap(pairs)

        if verbose:
            extra = f"  AP={movie_ap:.4f}" if movie_ap == movie_ap and movie_ap is not None else ""
            print(f"{mid}:  pred={len(pred_scenes):3d}  gt={len(gt_scenes):3d}  "
                  f"mIoU={miou:.4f}  P={p:.4f}  R={r:.4f}  F1={f1:.4f}{extra}")
        per_movie[mid] = {
            "n_pred_scenes": len(pred_scenes),
            "n_gt_scenes":   len(gt_scenes),
            "miou":          round(miou, 6),
            "precision":     round(p,    6),
            "recall":        round(r,    6),
            "f1":            round(f1,   6),
        }
        if movie_ap is not None and movie_ap == movie_ap:
            per_movie[mid]["ap"] = round(movie_ap, 6)

    if per_movie:
        mean_miou = sum(v["miou"] for v in per_movie.values()) / len(per_movie)
        mean_f1   = sum(v["f1"]   for v in per_movie.values()) / len(per_movie)
    else:
        mean_miou, mean_f1 = 0.0, 0.0

    micro_p, micro_r, micro_f1 = prf_from_counts(m_tp, m_pred, m_gt)
    micro_miou = 0.0 if (m_n_gt == 0 or m_n_pred == 0) else \
        (m_sum_gt / m_n_gt + m_sum_pred / m_n_pred) / 2

    out = {"movies": per_movie,
           # macro: one vote per movie
           "mean_miou": mean_miou,
           "mean_f1":   mean_f1,
           # micro: one vote per scene (mIoU) / per boundary (F1)
           "micro_miou":      micro_miou,
           "micro_f1":        micro_f1,
           "micro_precision": micro_p,
           "micro_recall":    micro_r,
           # the pooled denominators, so a micro figure can be checked by hand
           "micro_n_gt_boundaries":   m_gt,
           "micro_n_pred_boundaries": m_pred,
           "micro_n_gt_scenes":       m_n_gt,
           "micro_n_pred_scenes":     m_n_pred}

    if prob_dir is not None:
        ap = compute_ap(ap_pairs)
        out["ap"]          = None if ap != ap else round(ap, 6)   # NaN -> null
        out["ap_n_shots"]  = len(ap_pairs)
        # Spelled out so a reader can tell an unmasked GT (0 ambiguous) from a
        # masked one without recomputing it from the GT files.
        out["ap_n_ambiguous_excluded"] = ap_n_ambiguous
        out["ap_n_unscored_excluded"]  = ap_n_unscored
        out["ap_missing"]  = sorted(ap_missing)
        if ap_missing:
            print(f"WARNING: no probability file for {len(ap_missing)} movie(s) "
                  f"({_fmt(sorted(ap_missing))}); they are excluded from AP but "
                  f"still scored for mIoU and F1.")
    return out

# ---------------------------------------------------------------------------
# Output layout
# ---------------------------------------------------------------------------

def derive_tag(pred_dir: Path) -> Path:
    """
    Output subpath under eval/results/ mirroring where the predictions came from.

    Inside this repo we mirror the path relative to the repo root, so SbS
    predictions land under SbS/seg-X_align-Y/. Elsewhere we keep the last
    three components -- a bare leaf name is far too collision-prone (plenty of
    pipelines end in .../facevalue or .../preds) and would let one baseline
    silently overwrite another's scores.
    """
    try:
        return pred_dir.relative_to(_ROOT)
    except ValueError:
        return Path(*pred_dir.parts[-3:])


def result_path(tag: Path, gt_name: Path, tolerance: int,
                label_mode: str, matching: str) -> Path:
    """
    The one definition of the results layout:
        eval/results/{tag}/{gt}/tol{N}/miou_{label_mode}_{matching}.json
    Every knob that changes the numbers appears in the path, so runs that differ
    never overwrite each other.
    """
    return (_RESULTS_DIR / tag / gt_name / f"tol{tolerance}"
            / f"miou_{label_mode}_{matching}.json")


def build_result(scores: dict, info: dict, *, tag: Path, pred_dir: Path,
                 gt_name: Path, gt_dir: Path, args) -> dict:
    """Assemble the JSON payload: the scores plus everything needed to reproduce them."""
    movies = scores["movies"]
    return {
        "tag":             str(tag),
        "pred_dir":        str(pred_dir),
        "gt":              str(gt_name),
        "gt_dir":          str(gt_dir),
        "label_mode":      args.label_mode,
        "tolerance":       args.tolerance,
        "matching":        args.matching,
        "seg_exp":         args.seg_exp,
        "align_exp":       args.align_exp,
        "split":           info["split"],
        "split_size":      info["split_size"],
        "split_breakdown": split_breakdown(movies),
        "complete":        info["complete"],
        "n_movies":        len(movies),
        "missing_pred":    info["missing_pred"],
        "missing_gt":      info["missing_gt"],
        "skipped":         info["skipped"],
        "mean_miou":       round(scores["mean_miou"], 6),
        "mean_f1":         round(scores["mean_f1"],   6),
        "prob_dir":        str(args.prob_dir) if args.prob_dir else None,
        "ap":              scores.get("ap"),
        "ap_n_shots":      scores.get("ap_n_shots"),
        "ap_missing":      scores.get("ap_missing", []),
        "movies":          movies,
    }

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def resolve_dirs(args, ap) -> tuple[Path, Path, Path, Path]:
    """
    Turn the CLI's directory arguments into (pred_dir, gt_dir, gt_name, tag).
    Everything is validated before it is used to derive a name.
    """
    if args.gt_dir:
        gt_dir = Path(args.gt_dir).resolve()
        if not gt_dir.is_dir():
            ap.error(f"--gt-dir not found: {gt_dir}")
        gt_name = derive_tag(gt_dir)
    else:
        gt_dir  = GT_DIRS[args.gt]
        gt_name = Path(args.gt)

    if args.pred_dir:
        pred_dir = Path(args.pred_dir).resolve()
    else:
        if not (args.seg_exp and args.align_exp):
            ap.error("provide either --pred-dir, or both --seg-exp and --align-exp")
        pred_dir = _SBS_DIR / f"seg-{args.seg_exp}_align-{args.align_exp}"
    if not pred_dir.is_dir():
        ap.error(f"prediction directory not found: {pred_dir}\n"
                 f"Run scene_generation/generate_scenes.py first.")

    # strip a leading "/" so --tag can never escape eval/results/
    tag = Path(args.tag.strip("/")) if args.tag else derive_tag(pred_dir)
    return pred_dir, gt_dir, gt_name, tag


def main():
    ap = argparse.ArgumentParser(description="Score scene boundary predictions against GT.")
    ap.add_argument("--seg-exp",       default=None,
                    help="Segmentation experiment name used when generate_scenes.py ran")
    ap.add_argument("--align-exp",     default=None,
                    help="Alignment experiment name used when generate_scenes.py ran")
    ap.add_argument("--pred-dir",      default=None,
                    help="Directory of {movie_id}.txt boundary files, overriding --seg-exp/--align-exp. "
                         "Any source works, not just SbS, as long as the format matches.")
    ap.add_argument("--prob-dir",      default=None,
                    help="Directory of \"{shot_id} {probability}\" files for the same movies. "
                         "Supplying it adds AP to the result. AP needs the per-shot score, so it "
                         "cannot be derived from the binary boundary files; the baselines write "
                         "these alongside their predictions as <variant>_prob/.")
    ap.add_argument("--tag",           default=None,
                    help="Output subpath under eval/results/, before the {gt} subfolder "
                         "(default: derived from the prediction directory's path)")
    ap.add_argument("--gt",            choices=["reconciled", "sbs"], default="reconciled",
                    help="Ground-truth source: reconciled human labels (test_human only) or Scene-by-Scene labels (default: reconciled)")
    ap.add_argument("--gt-dir",        default=None,
                    help="Directory of {movie_id}.txt boundary files to use as GT, overriding --gt "
                         "(e.g. an SbS seg-*_align-* dir, to score baselines against it)")
    ap.add_argument("--split",         choices=["train", "val", "test", "test_human", "test_imsdb", "all", "none"], default="test_human",
                    help="Score exactly the movies in this split of splits/sbs.json "
                         "(default: test_human). Errors if any of them lack a prediction or GT file, so a "
                         "partial run is never mistaken for a full one; see --allow-partial. "
                         "'none' falls back to whatever the two directories have in common.")
    ap.add_argument("--allow-partial", action="store_true",
                    help="Score the movies that are present instead of erroring when the split is "
                         "not fully covered; the result is marked incomplete.")
    ap.add_argument("--ids",           nargs="+", default=None,
                    help="Restrict to these movie IDs (intersected with the selection above)")
    ap.add_argument("--label-mode",    choices=["hard", "soft"], default="hard",
                    help="How to treat -1 labels: hard=treat as 0, soft=treat as 1 (default: hard)")
    ap.add_argument("--tolerance",     type=int, default=1,
                    help="Shot tolerance window for F1 boundary matching (default: 1)")
    ap.add_argument("--matching",      choices=["max", "hungarian"], default="max",
                    help="mIoU matching strategy: max (default) or hungarian (one-to-one)")
    args = ap.parse_args()

    pred_dir, gt_dir, gt_name, tag = resolve_dirs(args, ap)

    split = None if args.split == "none" else args.split
    try:
        ids, info = select_movies(pred_dir, gt_dir,
                                  split=split,
                                  ids=args.ids,
                                  allow_partial=args.allow_partial)
    except ValueError as e:
        ap.error(str(e))

    if not ids:
        ap.error(f"no movies to evaluate: {pred_dir} and {gt_dir} share no "
                 f"{'movie in the ' + split + ' split' if split else 'movie'}")

    breakdown = split_breakdown(ids)
    if info["skipped"]:
        print(f"skipping {len(info['skipped'])} movies with no GT file: {_fmt(info['skipped'])}")
    if not info["complete"]:
        missing = info["missing_pred"] + info["missing_gt"]
        print(f"WARNING: {split} split is incomplete — scoring {len(ids)} of "
              f"{info['split_size']} movies, missing {_fmt(sorted(set(missing)))}. "
              f"This mean is NOT comparable to a full-{split} run.")
    if not split and len(breakdown) > 1:
        print(f"WARNING: the scored set spans {len(breakdown)} splits "
              f"({', '.join(f'{n} {k}' for k, n in sorted(breakdown.items()))}); "
              f"pass --split to restrict to one")
    print(f"evaluating {len(ids)} movies: {', '.join(ids)}")

    prob_dir = None
    if args.prob_dir:
        prob_dir = Path(args.prob_dir).resolve()
        if not prob_dir.is_dir():
            ap.error(f"--prob-dir not found: {prob_dir}")

    scores = evaluate(pred_dir, gt_dir, ids,
                      soft=args.label_mode == "soft",
                      tolerance=args.tolerance,
                      matching=args.matching,
                      prob_dir=prob_dir)

    ap_txt = ""
    if scores.get("ap") is not None:
        ap_txt = (f"  AP={scores['ap']:.4f} (pooled over {scores['ap_n_shots']} shots; "
                  f"{scores['ap_n_ambiguous_excluded']} ambiguous, "
                  f"{scores['ap_n_unscored_excluded']} unscored excluded)")
    print(f"\nmean mIoU={scores['mean_miou']:.4f}  mean F1={scores['mean_f1']:.4f}{ap_txt}  "
          f"({gt_name}, {args.label_mode}, tol={args.tolerance}, {args.matching}, "
          f"n={len(ids)}{' ' + str(breakdown) if breakdown else ''})")

    out_path = result_path(tag, gt_name, args.tolerance, args.label_mode, args.matching)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        build_result(scores, info, tag=tag, pred_dir=pred_dir,
                     gt_name=gt_name, gt_dir=gt_dir, args=args), indent=2))
    print(f"results written to {out_path}")


if __name__ == "__main__":
    main()
