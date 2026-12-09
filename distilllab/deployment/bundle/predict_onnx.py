#!/usr/bin/env python
"""Classify images with a DistillLab ONNX model. Needs only numpy, pillow and onnxruntime.

  pip install -r requirements.txt
  python predict_onnx.py vit-s-d6_teacherinit_kd-t4_imagenette10_s0/vit-s-d6_teacherinit_kd-t4_imagenette10_s0.onnx photo.jpg
  python predict_onnx.py vit-s-d6_teacherinit_kd-t4_imagenette10_s0 photo1.jpg photo2.jpg --top 3   # a folder works too
  python predict_onnx.py some_model.onnx --info                                                    # describe the model

Everything needed (class names, preprocessing, description) is stored inside the .onnx file (metadata_props).
Preprocessing reproduces the evaluation transform used in training (resize shorter side, bicubic, center crop,
normalize).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

_INTERP = {"bicubic": Image.BICUBIC, "bilinear": Image.BILINEAR, "nearest": Image.NEAREST}


def preprocess(path: str | Path, pp: dict) -> np.ndarray:
    """Return a float32 [3, H, W] array. Same arithmetic as torchvision Resize(int) + CenterCrop + Normalize."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    short = pp["resize_shorter_side"]
    if w <= h:
        nw, nh = short, int(short * h / w)
    else:
        nw, nh = int(short * w / h), short
    img = img.resize((nw, nh), _INTERP[pp["interpolation"]])
    c = pp["center_crop"]
    top, left = int(round((nh - c) / 2.0)), int(round((nw - c) / 2.0))
    img = img.crop((left, top, left + c, top + c))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.asarray(pp["mean"], np.float32)) / np.asarray(pp["std"], np.float32)
    return x.transpose(2, 0, 1).copy()


def load_metadata(sess: ort.InferenceSession) -> dict:
    out = {}
    for k, v in sess.get_modelmeta().custom_metadata_map.items():
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="a .onnx file, or a folder containing exactly one")
    ap.add_argument("images", nargs="*")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--info", action="store_true", help="print the model description stored in the file")
    a = ap.parse_args()
    path = Path(a.model)
    if path.is_dir():
        found = sorted(path.glob("*.onnx"))
        if len(found) != 1:
            raise SystemExit(f"{path}: expected exactly one .onnx file, found {len(found)}")
        path = found[0]
    sess = ort.InferenceSession(str(path), providers=ort.get_available_providers())
    meta = load_metadata(sess)
    if a.info or not a.images:
        print(meta.get("description", "(no description stored)"))
        for k in ("depth", "embed_dim", "num_heads", "parameters", "gmacs", "initialization", "teacher",
                  "dataset", "test_top1_pytorch", "source_run"):
            if k in meta:
                print(f"  {k}: {meta[k]}")
        if not a.images:
            return
    x = np.stack([preprocess(p, meta["preprocessing"]) for p in a.images])
    logits = sess.run([sess.get_outputs()[0].name], {sess.get_inputs()[0].name: x})[0]
    probs = softmax(logits)
    names = meta.get("class_names") or [str(i) for i in range(logits.shape[1])]
    for path, p in zip(a.images, probs):
        best = np.argsort(-p)[: a.top]
        print(path)
        for i in best:
            print(f"  {p[i] * 100:6.2f} %  {names[i]}")


if __name__ == "__main__":
    main()
