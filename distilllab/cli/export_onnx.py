"""Export trained students to ONNX as a shareable bundle.

  # every completed run whose experiment name contains "imagenette_d", best-on-val checkpoint
  python scripts/export_onnx.py --root experiments --filter imagenette_d --eval-test --archive
  # specific runs
  python scripts/export_onnx.py --runs experiments/<name>/<run_id> [...]

For each run: rebuild the student from config.resolved.yaml, load checkpoints/<best|last>.pt, export fp32 ONNX
(dynamic batch), check it with onnx.checker, compare onnxruntime against PyTorch on real images, and
(--eval-test) measure the ONNX model's test top-1 with onnxruntime. The bundle directory (default
exports/onnx/<timestamp>) must not exist. Run directories are only read.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import tarfile
from pathlib import Path

BUNDLE_FILES = Path(__file__).resolve().parents[1] / "deployment" / "bundle"


def _runs(a) -> list[Path]:
    if a.runs:
        return [Path(r) for r in a.runs]
    out = []
    for st in sorted(Path(a.root).glob("*/*/status.json")):
        run = st.parent
        if run.parent.name.startswith("_") or (a.filter and a.filter not in run.parent.name):
            continue
        if json.loads(st.read_text()).get("status") == "completed":
            out.append(run)
    return out


def export_run(run: Path, out_dir: Path, checkpoint: str, eval_test: bool, opset: int, threads: int | None,
               dataset_root: str | None = None) -> dict:
    import torch

    from distilllab.config import load_config
    from distilllab.datasets import build_dataset
    from distilllab.deployment.onnx_export import (embed_metadata, evaluate_onnx, export_onnx, model_name,
                                                    sha256_file, verify_onnx, write_json)
    from distilllab.models.vit import build_student, count_parameters
    from distilllab.runner import make_loader
    from distilllab.training.checkpoint import load_checkpoint

    cfg = load_config(run / "config.resolved.yaml")
    if dataset_root:  # the data may live elsewhere on this machine than on the one that trained
        cfg.dataset.root = dataset_root
    ckpt_path = run / "checkpoints" / f"{checkpoint}.pt"
    ckpt = load_checkpoint(ckpt_path)
    model = build_student(cfg.student)
    model.load_state_dict(ckpt["model"])  # strict: every tensor must match
    model.eval()

    fin = json.loads((run / "final_metrics.json").read_text()) if (run / "final_metrics.json").exists() else {}
    prov = json.loads((run / "provenance.json").read_text())
    dsj = json.loads((run / "dataset.json").read_text()) if (run / "dataset.json").exists() else {}
    pp = cfg.dataset.preprocessing
    arch = {"family": "ViT (timm VisionTransformer)", "depth": cfg.student.depth,
            "embed_dim": cfg.student.embed_dim, "num_heads": cfg.student.num_heads,
            "mlp_ratio": cfg.student.mlp_ratio, "patch_size": cfg.student.patch_size,
            "image_size": cfg.student.image_size, "parameters": count_parameters(model),
            "gmacs": (fin.get("student_complexity") or {}).get("gmacs")}
    training = {"dataset": cfg.dataset.name, "initialization": cfg.student.initialization.strategy,
                "objectives": [{"type": o.type, "weight": o.weight, "params": o.params}
                               for o in cfg.distillation.objectives],
                "teacher": f"{cfg.teacher.architecture}.{cfg.teacher.pretrained_tag}" if cfg.teacher else None,
                "epochs": cfg.training.epochs, "seed": cfg.experiment.seed}
    name = model_name(arch, training, cfg.student.num_classes)
    classes = [{"index": i, "id": wnid, "name": nm} for i, (wnid, nm) in
               enumerate(zip(dsj.get("class_folders", [None] * cfg.student.num_classes),
                             dsj.get("class_names", [None] * cfg.student.num_classes)))]
    preprocessing = {"resize_shorter_side": int(cfg.student.image_size / pp.crop_pct),
                     "interpolation": pp.interpolation, "center_crop": cfg.student.image_size,
                     "scale": "pixel / 255", "mean": pp.mean, "std": pp.std}
    pt_metrics = (fin.get("evaluation") or {}).get(checkpoint)
    test_top1 = ((pt_metrics or {}).get("test") or {}).get("top1")
    kd = [o for o in training["objectives"] if o["type"] == "logit_kl"]
    description = (
        f"{name}: Vision Transformer student, {arch['depth']} blocks (width {arch['embed_dim']}, "
        f"{arch['num_heads']} heads, {arch['parameters'] / 1e6:.2f} M params"
        + (f", {arch['gmacs']:.2f} GMACs" if arch["gmacs"] else "") + "). "
        + ("Initialized from teacher blocks. " if training["initialization"] != "random" else "Random initialization. ")
        + (f"Trained with labels + logit distillation (T={kd[0]['params'].get('temperature')}) "
           if kd else "Trained with labels only (cross-entropy) ")
        + f"from teacher {training['teacher']} on {training['dataset']} ({cfg.student.num_classes} classes)."
        + (f" Test top-1 {test_top1:.2f} %." if test_top1 is not None else "")
        + " Input pixel_values float32 [N,3,224,224] normalized RGB; output logits [N,classes].")

    mdir = out_dir / name
    mdir.mkdir(parents=True, exist_ok=False)
    onnx_path = export_onnx(model, mdir / f"{name}.onnx", cfg.student.image_size, cfg.student.in_chans, opset)
    embed_metadata(onnx_path, name, description, {
        "name": name, "description": description,
        "depth": str(arch["depth"]), "embed_dim": str(arch["embed_dim"]), "num_heads": str(arch["num_heads"]),
        "parameters": str(arch["parameters"]), "gmacs": f"{arch['gmacs']:.3f}" if arch["gmacs"] else "",
        "initialization": training["initialization"], "objectives": training["objectives"],
        "teacher": training["teacher"] or "", "dataset": training["dataset"],
        "test_top1_pytorch": f"{test_top1:.2f}" if test_top1 is not None else "",
        "class_names": [c["name"] for c in classes], "classes": classes,
        "preprocessing": preprocessing, "input": "pixel_values float32 [N,3,H,W]", "output": "logits float32 [N,C]",
        "architecture": arch, "training": training,
        "source_run": f"{run.parent.name}/{run.name}", "source_checkpoint": checkpoint,
        "source_sha256": prov.get("source_sha256") or "",
        "license_note": license_note(training),
    })

    # Verification inputs: real, preprocessed test images when the dataset is available, else random.
    data = None
    try:
        data = build_dataset(cfg.dataset, cfg.student.image_size)
        xs = torch.stack([data.test[i][0] for i in range(8)])
        input_kind = "test images (eval transform)"
    except Exception as e:  # dataset not mounted: still verify, but say so
        xs = torch.randn(8, cfg.student.in_chans, cfg.student.image_size, cfg.student.image_size)
        input_kind = f"random normal (dataset unavailable: {type(e).__name__})"
    ver = verify_onnx(model, onnx_path, xs, batch_sizes=(1, 8))

    meta = {
        "name": name,
        "file": onnx_path.name,
        "description": description,
        "format": "onnx",
        "opset": opset,
        "onnx_sha256": sha256_file(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "input": {"name": "pixel_values", "dtype": "float32",
                  "shape": ["batch", cfg.student.in_chans, cfg.student.image_size, cfg.student.image_size],
                  "layout": "NCHW, RGB"},
        "output": {"name": "logits", "dtype": "float32", "shape": ["batch", cfg.student.num_classes],
                   "meaning": "un-normalized class scores; softmax gives probabilities"},
        "preprocessing": preprocessing,
        "classes": classes,
        "architecture": arch,
        "training": training,
        "source": {"run": f"{run.parent.name}/{run.name}", "checkpoint": checkpoint,
                   "checkpoint_epoch": ckpt.get("epoch"), "source_sha256": prov.get("source_sha256")},
        "metrics_pytorch_measured": pt_metrics,
        "verification": {**ver.as_dict(), "inputs": input_kind, "reference": "PyTorch fp32 CPU",
                         "runtime": "onnxruntime CPU"},
        "exported": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "software": {"torch": torch.__version__, "onnx": __import__("onnx").__version__,
                     "onnxruntime": __import__("onnxruntime").__version__},
        "license_note": license_note(training),
    }
    if eval_test:
        if data is None or data.test is None:
            raise RuntimeError(f"{run}: --eval-test needs the dataset (DATASET_ROOT)")
        ld = make_loader(data.test, cfg.training.eval_batch_size or cfg.training.batch_size,
                         cfg.dataset.num_workers, torch.device("cpu"), train=False)
        meta["metrics_onnx_measured"] = {"test": evaluate_onnx(onnx_path, ld, threads)}
    write_json(mdir / f"{name}.json", meta)
    return meta


_TEACHER_LABELS = {"deit_tiny_patch16_224": "DeiT-Tiny", "deit_small_patch16_224": "DeiT-Small",
                   "deit_base_patch16_224": "DeiT-Base"}


# Dataset-specific wording for the bundle README and the license note in each model's metadata.
_DATASETS = {
    "imagenette": {
        "label": "Imagenette (fast.ai)",
        "intro": "These are image classifiers for the **10 Imagenette classes**: tench, English springer, cassette "
                 "player, chain saw, church, French horn, garbage truck, gas pump, golf ball, parachute. They do not "
                 "recognize other objects: any image gets one of these 10 labels.",
        "test_set": "the 3,925-image Imagenette validation set (used as the test set). A single training run varies "
                    "by about ±0.1–0.7 % between seeds, so differences smaller than that are not meaningful.",
        "data_license": "The training data is Imagenette (fast.ai), a subset of ImageNet. ImageNet's terms restrict "
                        "it to non-commercial research use, so treat these models the same way unless you check otherwise.",
    },
    "imagenet1k": {
        "label": "ImageNet-1k (ILSVRC-2012)",
        "intro": "These are image classifiers for the **1000 ImageNet-1k classes** (ILSVRC-2012). The class names "
                 "and their order are in each model's metadata (`class_names`).",
        "test_set": "the 50,000-image ImageNet-1k validation set (used as the test set; it was never used for "
                    "training or model selection).",
        "data_license": "The training data is ImageNet-1k (ILSVRC-2012). ImageNet's terms of access restrict it to "
                        "non-commercial research and educational use, so treat these models the same way unless you "
                        "check otherwise.",
    },
}


def dataset_text(name: str) -> dict:
    """README wording for a dataset; a dataset without its own wording gets a neutral one."""
    return _DATASETS.get(name, {
        "label": name, "intro": f"These are image classifiers trained on `{name}`.",
        "test_set": f"the test split of `{name}`.",
        "data_license": f"Check the terms of the `{name}` dataset before using these models.",
    })


def license_note(training: dict) -> str:
    return (f"Student trained by DistillLab from {teacher_label(training['teacher'])} (Apache-2.0) on "
            f"{dataset_text(training['dataset'])['label']}. Check the dataset terms before any commercial use.")


def teacher_label(teacher: str | None) -> str:
    """Readable teacher name for texts: deit_small_patch16_224.fb_in1k -> DeiT-Small."""
    if not teacher:
        return "no teacher"
    return _TEACHER_LABELS.get(teacher.split(".")[0], teacher)


def write_readme(out_dir: Path, metas: list[dict], note: str = "") -> None:
    rows = ["| model | depth | init | objectives | params (M) | GMACs | test top-1 PyTorch | test top-1 ONNX | max abs diff |",
            "|---|---|---|---|---|---|---|---|---|"]
    for m in metas:
        objs = " + ".join(f"{o['type']}:{o['weight']:g}" for o in m["training"]["objectives"])
        pt = ((m.get("metrics_pytorch_measured") or {}).get("test") or {}).get("top1")
        ox = ((m.get("metrics_onnx_measured") or {}).get("test") or {}).get("top1")
        f = lambda v: f"{v:.2f}" if v is not None else "-"
        rows.append(f"| `{m['name']}/{m['file']}` | {m['architecture']['depth']} | {m['training']['initialization']} | "
                    f"{objs} | {m['architecture']['parameters'] / 1e6:.2f} | {f(m['architecture']['gmacs'])} | "
                    f"{f(pt)} | {f(ox)} | {m['verification']['max_abs_diff']:.1e} |")
    example = next((m for m in metas if m["training"]["initialization"] != "random"), metas[0])["name"]
    teachers = sorted({teacher_label(m["training"].get("teacher")) for m in metas
                       if m["training"].get("teacher")}) or ["a teacher"]
    datasets = {(m["training"]["dataset"], m["output"]["shape"][1]) for m in metas}
    if len(datasets) != 1:
        raise ValueError(f"one bundle must hold models of one dataset and class count, got {sorted(datasets)}")
    (dataset, num_classes), = datasets
    ds = dataset_text(dataset)
    tpl = (BUNDLE_FILES / "README.template.md").read_text()
    (out_dir / "README.md").write_text(tpl.replace("{{MODEL_TABLE}}", "\n".join(rows))
                                       .replace("{{DATASET_INTRO}}", ds["intro"])
                                       .replace("{{DATASET_TAG}}", f"{dataset}{num_classes}")
                                       .replace("{{DATASET_LABEL}}", ds["label"])
                                       .replace("{{NUM_CLASSES}}", str(num_classes))
                                       .replace("{{TEST_SET}}", ds["test_set"])
                                       .replace("{{DATA_LICENSE}}", ds["data_license"])
                                       .replace("{{TEACHER}}", " / ".join(teachers))
                                       .replace("{{EXAMPLE}}", example)
                                       .replace("{{NOTE}}", note.strip() + "\n" if note.strip() else "")
                                       .replace("{{EXPORTED}}", dt.date.today().isoformat()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--runs", nargs="+", help="run directories")
    src.add_argument("--root", help="experiments root; exports every completed run (see --filter)")
    ap.add_argument("--filter", help="substring of experiment names (with --root)")
    ap.add_argument("--checkpoint", choices=["best", "last"], default="best")
    ap.add_argument("--out", help="bundle directory (must not exist); default exports/onnx/<timestamp>")
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--eval-test", action="store_true", help="measure ONNX test top-1 with onnxruntime")
    ap.add_argument("--threads", type=int, default=None, help="onnxruntime intra-op threads")
    ap.add_argument("--note", default="", help="text for the bundle README (how the models were chosen, where results are)")
    ap.add_argument("--archive", action="store_true", help="also write <bundle>.tar.gz for sharing")
    ap.add_argument("--dataset-root", help="dataset location on this machine, if it differs from the run's config "
                                           "(e.g. /data/imagenet for runs trained with dataset.root=/data)")
    a = ap.parse_args(argv)

    runs = _runs(a)
    if not runs:
        print("no completed runs found", file=sys.stderr)
        return 1
    out = Path(a.out) if a.out else Path("exports/onnx") / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    if out.exists():
        print(f"error: {out} exists; refusing to overwrite", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    metas = []
    for run in runs:
        print(f"exporting {run} ...", flush=True)
        m = export_run(run, out, a.checkpoint, a.eval_test, a.opset, a.threads, a.dataset_root)
        v = m["verification"]
        print(f"  max_abs_diff={v['max_abs_diff']:.2e} argmax_equal={v['argmax_equal']} "
              f"onnx_test_top1={((m.get('metrics_onnx_measured') or {}).get('test') or {}).get('top1')}", flush=True)
        metas.append(m)
    shutil.copy(BUNDLE_FILES / "predict_onnx.py", out / "predict_onnx.py")
    shutil.copy(BUNDLE_FILES / "requirements.txt", out / "requirements.txt")
    write_readme(out, metas, a.note)
    (out / "manifest.json").write_text(json.dumps(
        [{"name": m["name"], "onnx_sha256": m["onnx_sha256"], "source": m["source"]} for m in metas], indent=2) + "\n")
    print(f"bundle written to {out}")
    if a.archive:
        arc = out.with_suffix(".tar.gz")
        if arc.exists():
            print(f"error: {arc} exists; refusing to overwrite", file=sys.stderr)
            return 2
        with tarfile.open(arc, "w:gz") as tf:
            tf.add(out, arcname=out.name)
        print(f"archive written to {arc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
