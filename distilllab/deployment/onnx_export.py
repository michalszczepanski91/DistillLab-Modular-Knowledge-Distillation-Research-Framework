"""Export trained students to ONNX and verify the exported graph against PyTorch.

Contract of an exported model:
  input  ``pixel_values``: float32 [N, 3, H, W], RGB, already resized, center-cropped and normalized
                           (the preprocessing is stored in the file's metadata_props)
  output ``logits``:       float32 [N, num_classes], un-normalized scores in the order of metadata "class_names"
The batch dimension N is dynamic. File name: model_name(), e.g. vit-s-d6_teacherinit_kd-t4_imagenette10_s0.onnx. Export is always fp32; precision changes are the job of the runtime (TensorRT, M6).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

INPUT_NAME = "pixel_values"
OUTPUT_NAME = "logits"


def export_onnx(model: nn.Module, path: str | Path, image_size: int, in_chans: int = 3, opset: int = 18) -> Path:
    """Export ``model`` (eval mode, fp32, CPU) with a dynamic batch dimension. Refuses to overwrite ``path``."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; refusing to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval().float().cpu()
    example = torch.randn(2, in_chans, image_size, image_size)
    batch = torch.export.Dim("batch", min=1, max=4096)
    with torch.no_grad():
        prog = torch.onnx.export(
            model, (example,), dynamo=True, opset_version=opset, input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME], dynamic_shapes=({0: batch},), external_data=False, verify=False)
    prog.save(str(path))
    import onnx

    onnx.checker.check_model(str(path), full_check=True)
    return path


def ort_session(path: str | Path, threads: int | None = None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


@dataclass
class Verification:
    max_abs_diff: float
    max_rel_diff: float
    argmax_equal: bool
    batch_sizes: list[int]

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def verify_onnx(model: nn.Module, path: str | Path, inputs: torch.Tensor, batch_sizes=(1, 7)) -> Verification:
    """Run the same inputs through PyTorch (fp32, CPU) and onnxruntime (CPU); compare logits.

    Uses several batch sizes, so the dynamic batch dimension is checked too.
    """
    model = model.eval().float().cpu()
    sess = ort_session(path)
    max_abs, max_rel, same = 0.0, 0.0, True
    for bs in batch_sizes:
        x = inputs[:bs].float().cpu()
        with torch.no_grad():
            ref = model(x).numpy()
        out = sess.run([OUTPUT_NAME], {INPUT_NAME: x.numpy()})[0]
        if out.shape != ref.shape:
            raise AssertionError(f"ONNX output shape {out.shape} != PyTorch {ref.shape} at batch {bs}")
        d = np.abs(out - ref)
        max_abs = max(max_abs, float(d.max()))
        max_rel = max(max_rel, float((d / (np.abs(ref) + 1e-6)).max()))
        same &= bool((out.argmax(1) == ref.argmax(1)).all())
    return Verification(max_abs, max_rel, same, list(batch_sizes))


def evaluate_onnx(path: str | Path, loader, threads: int | None = None) -> dict[str, Any]:
    """Top-1 (and top-5 if > 5 classes) of the ONNX model with onnxruntime on a labelled loader."""
    sess = ort_session(path, threads)
    correct1 = correct5 = n = 0
    num_classes = None
    for x, y in loader:
        logits = sess.run([OUTPUT_NAME], {INPUT_NAME: x.float().numpy()})[0]
        y = y.numpy()
        num_classes = logits.shape[1]
        correct1 += int((logits.argmax(1) == y).sum())
        if num_classes > 5:
            top5 = np.argsort(-logits, axis=1)[:, :5]
            correct5 += int((top5 == y[:, None]).any(1).sum())
        n += len(y)
    res = {"top1": 100.0 * correct1 / n, "n": n, "runtime": "onnxruntime-cpu"}
    if num_classes and num_classes > 5:
        res["top5"] = 100.0 * correct5 / n
    return res


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, data: Any) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists; refusing to overwrite")
    path.write_text(json.dumps(data, indent=2) + "\n")


# ----------------------------------------------------------------------------------------------- naming / metadata
_WIDTH_NAMES = {192: "ti", 384: "s", 768: "b", 1024: "l"}  # ViT-Tiny/Small/Base/Large widths
_INIT_NAMES = {"random": "scratch", "uniform_teacher_blocks": "teacherinit", "first_k": "teacherfirst",
               "last_k": "teacherlast", "explicit": "teachermap",
               "checkpoint": "ckptinit"}


def objectives_short(objectives: list[dict]) -> str:
    """'ce' for plain cross-entropy, 'kd-t4' for CE + logit KD at T=4, else the objective types joined."""
    types = sorted(o["type"] for o in objectives)
    if types == ["cross_entropy"]:
        return "ce"
    if types == ["cross_entropy", "logit_kl"]:
        t = next(o for o in objectives if o["type"] == "logit_kl").get("params", {}).get("temperature", 1.0)
        return f"kd-t{t:g}"
    return "+".join(t.replace("_", "") for t in types)


def model_name(arch: dict, training: dict, num_classes: int) -> str:
    """Self-describing model name, e.g. ``vit-s-d6_teacherinit_kd-t4_imagenette10_s0``.

    vit-<width>-d<depth> : architecture (s = ViT-Small width 384) and the number of transformer blocks
    <init>               : scratch (random) or teacherinit (blocks copied from the teacher)
    <objectives>         : ce (labels only) or kd-t<T> (labels + teacher logits at temperature T)
    <dataset><classes>   : training data and number of output classes
    s<seed>              : training seed
    """
    w = _WIDTH_NAMES.get(arch["embed_dim"], f"w{arch['embed_dim']}")
    init = _INIT_NAMES.get(training["initialization"], training["initialization"])
    return (f"vit-{w}-d{arch['depth']}_{init}_{objectives_short(training['objectives'])}_"
            f"{training['dataset']}{num_classes}_s{training['seed']}")


def embed_metadata(path: str | Path, name: str, description: str, props: dict[str, Any]) -> None:
    """Write metadata into the ONNX file itself (visible in Netron, readable with onnxruntime's
    ``get_modelmeta().custom_metadata_map``). Non-string values are stored as JSON."""
    import onnx

    m = onnx.load(str(path))
    m.producer_name = "DistillLab"
    m.doc_string = description
    m.graph.name = name
    m.graph.doc_string = description
    del m.metadata_props[:]
    for k, v in props.items():
        e = m.metadata_props.add()
        e.key = k
        e.value = v if isinstance(v, str) else json.dumps(v)
    onnx.save(m, str(path))
    onnx.checker.check_model(str(path), full_check=True)


def read_metadata(path: str | Path) -> dict[str, Any]:
    """Inverse of embed_metadata (via onnxruntime, so it works without the onnx package)."""
    meta = ort_session(path).get_modelmeta().custom_metadata_map
    out = {}
    for k, v in meta.items():
        try:
            out[k] = json.loads(v)
        except (ValueError, TypeError):
            out[k] = v
    return out
