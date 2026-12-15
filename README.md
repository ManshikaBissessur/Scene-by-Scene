# Scene-by-Scene

**Scene-by-Scene (SbS)** is a dataset of shot-level scene-boundary annotations for
**460 feature films**. The labels are derived from the films' screenplays. A test subset
of 24 films is additionally annotated by three human annotators, whose labels are
provided both individually and reconciled by majority vote.

## Data availability

Because the films are protected by copyright, this release contains **annotations
only**: no video, frames, audio, subtitles or screenplay text is redistributed. Users
obtain the films independently, through legitimate sources and under the
corresponding terms of use.

Annotations are defined over shots, and shots over the frames of the video copy used
when constructing the dataset. For each film we therefore also release the shot
segmentation and the frame rate, frame count and duration of that copy, together with a
tool to check whether a user's copy corresponds to it (see
[Obtaining matching video](#obtaining-matching-video)).

## Contents

```
labels/sbs/{imdb_id}.txt                 SbS labels, all 460 films
labels/human/reconciled/{imdb_id}.txt    reconciled human labels, 24 test_human films
labels/human/annotator{1,2,3}/           individual annotators, same 24 films
labels/human/reconciled_manifest.json    reconciliation rule and per-film vote counts
shots/{imdb_id}.txt                      shot segmentation each film's labels refer to
splits/sbs.json                          SbS split: train / val / test (= test_human + test_imsdb) / all
splits/sbs100.json                       SbS-100 split (see below)
films.tsv                                per-film metadata (see below)
tools/check_video.py                     verifies a video copy against films.tsv
tools/extract_keyframes.py               decodes the three key-frames of every shot from a video
tools/detect_shots.py                    shot detectors used to produce shots/
tools/eval_sbs.py                        evaluation script used for the reported results
models/                                  fine-tuned baselines (see Baselines)
```

## Splits

**SbS** (`splits/sbs.json`), all 460 films:

| Split | Films | Ground truth |
|---|--:|---|
| train | 335 | SbS |
| val | 50 | SbS |
| test | 75 | SbS |
| test_human | 24 of the 75 test films | additionally, reconciled human labels |

`test_imsdb` lists the remaining 51 test films, which have SbS labels only.

We report results under two protocols:

- **SbS**: all 75 test films, scored against SbS labels;
- **Human**: the 24 `test_human` films, scored against the reconciled human labels.

Since the 24 `test_human` films carry both kinds of labels, the SbS labels themselves can
also be compared directly with the human annotations.

**SbS-100** (`splits/sbs100.json`) is a subset of SbS restricted to films that are also
among MovieNet's 318 scene-annotated films, so that models can be trained on the same
films with either MovieNet's labels or SbS labels and the effect of the labels can be
isolated. It comprises 60 training, 15 validation and the same 24 human-annotated test
films as `test_human`. It uses the labels in `labels/sbs/`; one validation film used in
our experiments is not part of the released labels and is listed under `_excluded`.

## Annotation format

**Labels.** One line per shot, `<shot_idx> <label>`, with 0-based shot indices:

- `1`: the shot is the last shot of a scene
- `0`: the scene continues into the next shot
- `-1`: ambiguous; occurs only in the human labels. In the individual annotators' files
  it marks a shot the annotator flagged as uncertain. In the reconciled labels it marks
  a shot at which exactly one of the three annotators placed a boundary; annotators'
  own `-1` marks count as no boundary in the vote (see `reconciled_manifest.json`).

**Shots.** One line per shot, `start end kf0 kf1 kf2`: 0-based indices of decoded
frames, with `end` inclusive, followed by three key-frame indices. This is the
`shot_txt` format of MovieNet. Line *i* defines shot *i* of the label files.

**films.tsv.**

| Column | Description |
|---|---|
| `imdb_id`, `title`, `split` | film identifier, title and SbS split |
| `fps`, `nb_frames`, `duration_s` | frame rate, frame count and duration of the reference copy |
| `n_shots`, `last_shot_end_frame` | number of shots and the last frame they cover |
| `shot_frames` | `our_mp4`: shots index the reference copy. `movienet_copy`: shots index MovieNet's copy of the film, whose properties are not available; video columns are left empty |
| `shot_detector` | how the shots were obtained (see [Shot segmentation](#shot-segmentation)) |

## Obtaining matching video

Because shots are frame ranges, any difference between a user's copy and the reference
copy (an additional studio logo, an alternative cut, a 25 fps PAL transfer) shifts
every shot and therefore every scene boundary. We recommend the following procedure:

1. Obtain the film identified by `imdb_id` and consult its entry in `films.tsv`.
2. Convert it to a constant frame rate if necessary. Frame *i* in `shots/` denotes the
   *i*-th decoded frame.
3. Run

   ```bash
   python tools/check_video.py <video_file> <imdb_id>
   ```

   This compares the frame rate, frame count and duration of the file (via `ffprobe`,
   part of FFmpeg) with the reference copy and reports `MATCH`, `CLOSE` or `MISMATCH`.
   Since a copy of identical length may still be offset, we additionally recommend
   inspecting a few shot boundaries from `shots/` to confirm that they coincide with
   cuts.

## Evaluation

`tools/eval_sbs.py` reproduces the evaluation protocol of the paper. Predictions are a
directory containing one `{imdb_id}.txt` file per film, in the label format above.

```bash
pip install numpy scipy
python tools/eval_sbs.py --pred-dir <pred_dir> --gt sbs        --split test         # SbS protocol
python tools/eval_sbs.py --pred-dir <pred_dir> --gt reconciled --split test_human   # Human protocol
# AP additionally requires per-shot scores, "{shot_idx} {probability}" per line
python tools/eval_sbs.py --pred-dir <pred_dir> --prob-dir <prob_dir> --gt reconciled --split test_human
```

The SbS-100 test set is identical to `test_human`, so the Human protocol command also
evaluates SbS-100.

The script reports:

- **mIoU**: symmetric scene-level IoU, macro-averaged over films;
- **boundary F1**: greedy one-to-one matching of boundaries within a tolerance of
  `--tolerance` shots (default 1);
- **AP**: average precision pooled over all shots.

**Ambiguous shots.** When the ground truth contains `-1` shots (the human label sets;
see [Annotation format](#annotation-format)), predictions at such shots are neither
rewarded nor penalised:

- in the ground truth, the shot is not a boundary (`-1` is read as `0`);
- a predicted boundary there that matches no ground-truth boundary is excluded from
  the F1 computation rather than counted as a false positive (within the same
  `--tolerance`);
- for mIoU, two predicted scenes separated exactly at such a shot are merged before
  scoring.

With `--label-mode soft`, `-1` is instead read as `1`, i.e. ambiguous shots count as
ground-truth boundaries. Results are written to `results/`.

## Baselines

We release checkpoints of baselines fine-tuned on the SbS training split, together with
the code to run them on the test films and reproduce the reported results.

| Model | SbS protocol (75 films)<br>mIoU / F1 / AP | Human protocol (24 films)<br>mIoU / F1 / AP | Instructions |
|---|---|---|---|
| BaSSL | 59.4 / 59.3 / 52.0 | 64.5 / 67.8 / 65.9 | [models/bassl](models/bassl/README.md) |

Every baseline consumes the films through the shot segmentation in `shots/`, so the
same three steps apply to each; the model-specific commands are in its folder.

1. **Prepare the video.** Obtain each test film, check it against the reference copy
   ([Obtaining matching video](#obtaining-matching-video)), and decode the key-frames
   of every shot:

   ```bash
   python tools/extract_keyframes.py <video_file> <imdb_id> --out <keyframe_dir>
   ```

   This writes `<keyframe_dir>/{imdb_id}/shot_XXXX_img_{0,1,2}.jpg`, the MovieNet
   key-frame layout that the models read.
2. **Run the model.** Follow the instructions in the model's folder: download its
   checkpoint, compute its inputs from the key-frames, and run its `predict.py`. This
   writes one `{imdb_id}.txt` per film in the label format, and optionally per-shot
   probabilities for AP.
3. **Evaluate** the predictions with `tools/eval_sbs.py` under both protocols, as in
   [Evaluation](#evaluation).

The decision threshold of each model was tuned on the validation split and is stored
with its checkpoint, so the results above are reproduced without the validation films.

## Shot segmentation

The shot lists in `shots/` are part of the release; reproducing them is not required to
use the dataset. `tools/detect_shots.py` documents how they were obtained. The
`shot_detector` column of `films.tsv` records the method used for each film:

- `movienet_318`: films among MovieNet's 318 scene-annotated films use MovieNet's
  released shot segmentation, re-indexed onto the frames of the reference copy.
- `movienet_tools_hsv`: all other films were segmented with the shot detector of
  [movienet-tools](https://github.com/movienet/movienet-tools) at its default settings,
  matching the definition of a shot used by MovieNet.
- `pyscenedetect_luma`: black-and-white films. The HSV-based detector above relies on
  hue and saturation and fails on grayscale video, returning one to three shots per film.
  These films were instead segmented with PySceneDetect's
  `ContentDetector(luma_only=True)` at default settings. Since this detector differs
  from the one used for the other films, comparisons of shot statistics across films
  should take it into account.

## License

The annotations, shot segmentations and model checkpoints are released under
[CC BY-NC 4.0](LICENSE), and the code in `tools/` and `models/` under the
[MIT License](LICENSE-CODE), except for code adapted from the original baselines, which
keeps its license (noted in each model's folder).
The films remain the property of their respective copyright holders and are not part
of this release.

## Citation

## Citation

If you find our dataset or work useful in your research, please cite our paper:

```bibtex
@article{bissessur2026scenebyscene,
  title   = {Scene by Scene: A Dataset and Novel Multimodal Models for Movie Scene Segmentation},
  author  = {Bissessur, Manshika Charvi and Prakash, Mangal and Zhang, Cheng and Zisserman, Andrew},
  journal = {arXiv preprint arXiv:2612.22523},
  year    = {2026}
}
```
