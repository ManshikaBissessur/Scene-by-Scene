# BaSSL on Scene-by-Scene

[BaSSL](https://github.com/kakaobrain/bassl) (Mun et al., ACCV 2022) fine-tuned on the
Scene-by-Scene training split. The shot encoder is BaSSL's released `bassl_40epoch`
model, unchanged; the contextual relation network (CRN) and boundary head were
fine-tuned on SbS labels for 20 epochs, and the checkpoint is the final epoch.

| Protocol | Test films | Ground truth | mIoU | F1 | AP |
|---|--:|---|--:|--:|--:|
| SbS | 75 | SbS labels | 59.4 | 59.3 | 52.0 |
| Human | 24 | reconciled human labels | 64.5 | 67.8 | 65.9 |

Threshold 0.8826 (maximum F1 on the validation split), tolerance 1 shot.

## Files

| File | Description |
|---|---|
| `predict.py` | shot features → boundary predictions, in the label format |
| `trn.py` | BaSSL's CRN, as used for training (Apache 2.0, see `LICENSE-BASSL`) |
| `make_anno.py` | writes the annotation file upstream BaSSL needs for feature extraction |
| `requirements.txt` | dependencies of `predict.py` |
| `sbs_bassl.safetensors`, `sbs_bassl.json` | checkpoint (CRN + head, 63 MB) and its configuration and threshold; [download](#checkpoint) |

## Reproducing the results

Shot features are extracted with the upstream BaSSL code; prediction and evaluation run
from this repository. Prediction does not require a GPU.

**1. Video and key-frames.** For each test film, obtain a copy matching the reference
(see the [main README](../../README.md#obtaining-matching-video)) and decode its key-frames
into the directory BaSSL reads them from:

```bash
python tools/check_video.py <video_file> <imdb_id>
python tools/extract_keyframes.py <video_file> <imdb_id> --out <bassl>/data/movienet/240P_frames
```

where `<bassl>` is the `bassl/` directory of a clone of
[kakaobrain/bassl](https://github.com/kakaobrain/bassl).

**2. Shot features (upstream BaSSL).** Set up BaSSL's environment as described in its
README, and place its released `bassl_40epoch` checkpoint
([download](https://arena.kakaocdn.net/brainrepo/bassl/checkpoints/bassl_40epoch.tar.gz))
in `<bassl>/pretrain/ckpt/`. Then write the annotation file and extract:

```bash
python models/bassl/make_anno.py --bassl-root <bassl> --split test

cd <bassl>
PYTHONPATH=$(pwd) python3 pretrain/extract_shot_repr.py \
    config.DISTRIBUTED.NUM_NODES=1 config.DISTRIBUTED.NUM_PROC_PER_NODE=1 \
    +config.LOAD_FROM=bassl_40epoch
```

Features are written to `<bassl>/data/movienet/features/bassl_40epoch/{imdb_id}/shot_XXXX.npy`.

**3. Prediction and evaluation.**

```bash
pip install -r models/bassl/requirements.txt
python models/bassl/predict.py --checkpoint sbs_bassl.safetensors \
    --features <bassl>/data/movienet/features/bassl_40epoch \
    --split test --out preds/bassl --prob-out probs/bassl

python tools/eval_sbs.py --pred-dir preds/bassl --prob-dir probs/bassl --gt sbs --split test
python tools/eval_sbs.py --pred-dir preds/bassl --prob-dir probs/bassl --gt reconciled --split test_human
```

## Notes

- **Inference.** Shot *i* is scored from the features of shots *i*−8 … *i*+8, with indices
  clipped to the film. The last shot of a film is not scored, so prediction files have
  one line fewer than the film has shots; the evaluator handles this, and the results
  above were computed this way.
- **Exactness.** On the reference key-frames, `predict.py` reproduces the predictions
  behind the table above exactly (identical label files for all 75 test films;
  probabilities within 4·10⁻⁶, run on CPU against the original GPU run).
  `tools/extract_keyframes.py` uses the same decoding and resizing as the reference
  key-frames (byte-identical output in our test). The exception is films from MovieNet,
  whose reference key-frames are MovieNet's released JPEGs: frames decoded from video
  match them in content but not bit for bit, so results on those films can differ
  slightly.
- **Threshold.** The tuned threshold is stored in `sbs_bassl.json`; `--threshold`
  overrides it.

## Checkpoint

Both files are attached to the [v1.0 release](https://github.com/ManshikaBissessur/Scene-by-Scene/releases/tag/v1.0):

```bash
BASE=https://github.com/ManshikaBissessur/Scene-by-Scene/releases/download/v1.0
wget $BASE/sbs_bassl.safetensors $BASE/sbs_bassl.json
```

`predict.py` expects `sbs_bassl.json` next to `sbs_bassl.safetensors`. Verify the
download against the `sha256` in `sbs_bassl.json`.
The checkpoint is released under CC BY-NC 4.0; `trn.py` under the Apache License 2.0.
