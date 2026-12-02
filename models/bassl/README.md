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
| `extract_features.py` | key-frames → one 2048-d feature per shot (BaSSL's `bassl_40epoch` encoder) |
| `predict.py` | shot features → boundary predictions, in the label format |
| `resnet.py`, `resized_center_crop.py`, `to_tensor.py`, `trn.py` | BaSSL's encoder, test transforms and CRN, copied unchanged (Apache 2.0, see `LICENSE-BASSL`) |
| `requirements.txt` | dependencies |
| `sbs_bassl.safetensors`, `sbs_bassl.json` | checkpoint (CRN + head, 63 MB) and its configuration and threshold; [download](#checkpoint) |

## Reproducing the results

**1. Setup.**

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r models/bassl/requirements.txt

# BaSSL's released encoder
wget https://arena.kakaocdn.net/brainrepo/bassl/checkpoints/bassl_40epoch.tar.gz
tar -xzf bassl_40epoch.tar.gz            # -> bassl_40epoch/model-v1.ckpt
# our checkpoint: see "Checkpoint" below
```

**2. Key-frames.** For each test film, obtain a copy matching the reference (see the
[main README](../../README.md#obtaining-matching-video)) and decode its key-frames:

```bash
python tools/check_video.py <video_file> <imdb_id>
python tools/extract_keyframes.py <video_file> <imdb_id> --out keyframes/
```

**3. Features, prediction and evaluation.** Feature extraction runs best on a GPU;
prediction does not need one.

```bash
python models/bassl/extract_features.py --encoder bassl_40epoch/model-v1.ckpt \
    --keyframes keyframes/ --out features/bassl --split test
python models/bassl/predict.py --checkpoint sbs_bassl.safetensors \
    --features features/bassl --split test --out preds/bassl --prob-out probs/bassl

python tools/eval_sbs.py --pred-dir preds/bassl --prob-dir probs/bassl --gt sbs --split test
python tools/eval_sbs.py --pred-dir preds/bassl --prob-dir probs/bassl --gt reconciled --split test_human
```

## Checkpoint

Both files are attached to the [v1.0 release](https://github.com/ManshikaBissessur/Scene-by-Scene/releases/tag/v1.0):

```bash
BASE=https://github.com/ManshikaBissessur/Scene-by-Scene/releases/download/v1.0
wget $BASE/sbs_bassl.safetensors $BASE/sbs_bassl.json
```

`predict.py` expects `sbs_bassl.json` next to `sbs_bassl.safetensors`. Verify the
download against the `sha256` in `sbs_bassl.json`.
The checkpoint is released under CC BY-NC 4.0; the files copied from BaSSL under the
Apache License 2.0.
