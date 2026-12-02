#!/usr/bin/env python3
"""
Shot features for BaSSL, computed as in the code that produced the reported results.

Reads the key-frames written by tools/extract_keyframes.py,
    <keyframes>/{imdb_id}/shot_XXXX_img_{0,1,2}.jpg
and writes one 2048-d feature per shot,
    <out>/{imdb_id}/shot_XXXX.npy
which models/bassl/predict.py reads (--features <out>).

The encoder is BaSSL's released bassl_40epoch model (download link in README.md),
loaded into BaSSL's own ResNet-50 (resnet.py). Pre-processing is BaSSL's test
transform (resized_center_crop.py, to_tensor.py): resize to 256, centre crop 224,
ImageNet normalisation. The three key-frames of a shot are encoded separately and
averaged (extract_shot_representation below). resnet.py and the two transforms are
unchanged copies of BaSSL's files; extract_shot_representation is copied from
BaSSL's pretrain/pretrain_wrapper.py.

The reported features were computed on GPU with fp16 mixed precision, as BaSSL's
extraction runs; on a GPU this script does the same. On CPU it runs in fp32, which
gives very slightly different features.

    python models/bassl/extract_features.py --encoder bassl_40epoch/model-v1.ckpt \\
        --keyframes keyframes/ --out features/ --split test
"""
import argparse
import json
import sys
from pathlib import Path

import einops
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets.folder import pil_loader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resized_center_crop import VideoResizedCenterCrop  # noqa: E402
from resnet import resnet50  # noqa: E402
from to_tensor import VideoToTensor  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
NUM_KEYFRAME = 3
# BaSSL's TEST.TRANSFORM (pretrain/cfg/default.yaml)
TRANSFORMS = [VideoResizedCenterCrop(image_size=256, crop_size=224),
              VideoToTensor(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]


class Shots(Dataset):
    def __init__(self, keyframes, films):
        self.items = []
        for mid in films:
            n = sum(1 for l in open(REPO / "shots" / f"{mid}.txt") if l.strip())
            self.items += [(mid, sid) for sid in range(n)]
        self.keyframes = Path(keyframes)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        mid, sid = self.items[i]
        video = [pil_loader(str(self.keyframes / mid / f"shot_{sid:04d}_img_{k}.jpg"))
                 for k in range(NUM_KEYFRAME)]
        for t in TRANSFORMS:
            video = t(video)
        video = torch.stack(video, dim=0)                       # [k c h w]
        return mid, sid, video[None]                            # [s=1 k c h w]


# --- copied from BaSSL pretrain/pretrain_wrapper.py, PretrainingWrapper ---------------
def extract_shot_representation(self, inputs, is_train=True):
    """
    if is_train == True:
        inputs [b s k c h w] -> output [b s d]
    elif is_train == False:
        inputs [b s k c h w] -> output [b d]
    """

    if is_train:
        b, s, k, c, h, w = inputs.shape
        assert k == 1  # we sample one key-frame during pre-training
        assert c == 3  # RGB channels
        inputs = einops.rearrange(inputs, "b s k c h w -> (b s) (k c) h w", s=s)
        x = self.shot_encoder(inputs)

        # reshape output to [b s d]
        x = einops.rearrange(x, "(b s) d -> b s d", s=s, b=b)

    else:  # is_train == False
        b, s, k, c, h, w = inputs.shape

        # we extract feature of each key-frame and average them
        inputs = einops.rearrange(inputs, "b s k c h w -> (b s) k c h w", s=s)
        keyframe_repr = [self.shot_encoder(inputs[:, _k]) for _k in range(k)]
        x = torch.stack(keyframe_repr).mean(dim=0)  # [k (b s) d] -> [(b s) d]

    return x
# ---------------------------------------------------------------------------------------


class Encoder(torch.nn.Module):
    def __init__(self, ckpt):
        super().__init__()
        self.shot_encoder = resnet50(pretrained=False, zero_init_residual=True, in_channel_dim=3)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
        sd = {k[len("shot_encoder."):]: v for k, v in sd.items() if k.startswith("shot_encoder.")}
        self.shot_encoder.load_state_dict(sd, strict=True)

    extract_shot_representation = extract_shot_representation


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--encoder", required=True, help="bassl_40epoch/model-v1.ckpt")
    ap.add_argument("--keyframes", required=True, help="directory with {imdb_id}/shot_XXXX_img_K.jpg")
    ap.add_argument("--out", required=True, help="output directory for {imdb_id}/shot_XXXX.npy")
    ap.add_argument("--split", default="test", help="split of splits/sbs.json (default: test)")
    ap.add_argument("--ids", nargs="+", help="these films instead of a split")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    films = args.ids or json.loads((REPO / "splits/sbs.json").read_text())[args.split]
    model = Encoder(args.encoder).to(args.device).eval()
    loader = DataLoader(Shots(args.keyframes, films), batch_size=args.batch_size,
                        num_workers=args.workers, shuffle=False)
    out = Path(args.out)
    for mid in films:
        (out / mid).mkdir(parents=True, exist_ok=True)
    cuda = args.device.startswith("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
        for mids, sids, video in loader:
            feats = model.extract_shot_representation(video.to(args.device), is_train=False)
            for mid, sid, f in zip(mids, sids.tolist(), feats.float().cpu().numpy()):
                np.save(out / mid / f"shot_{sid:04d}.npy", f)
    print(f"{len(loader.dataset)} shots of {len(films)} films -> {out}")


if __name__ == "__main__":
    main()
