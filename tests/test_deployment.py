"""ONNX export: numerical equivalence with PyTorch, dynamic batch, bundle CLI, standalone preprocessing."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from distilllab.config import StudentConfig, to_dict  # noqa: E402
from distilllab.deployment.onnx_export import export_onnx, ort_session, verify_onnx  # noqa: E402
from distilllab.models.vit import build_student  # noqa: E402
from distilllab.runner import run_experiment  # noqa: E402
from distilllab.tracking.run import Run  # noqa: E402

BUNDLE = Path(__file__).resolve().parents[1] / "distilllab" / "deployment" / "bundle"


def _tiny_student():
    torch.manual_seed(0)
    return build_student(StudentConfig(image_size=32, patch_size=8, embed_dim=64, depth=2, num_heads=2,
                                       num_classes=10)).eval()


def test_onnx_export_matches_pytorch_with_dynamic_batch(tmp_path):
    model = _tiny_student()
    path = export_onnx(model, tmp_path / "m.onnx", image_size=32)
    x = torch.randn(9, 3, 32, 32, generator=torch.Generator().manual_seed(1))
    v = verify_onnx(model, path, x, batch_sizes=(1, 4, 9))
    assert v.max_abs_diff < 1e-4
    assert v.argmax_equal
    sess = ort_session(path)
    assert [i.name for i in sess.get_inputs()] == ["pixel_values"]
    assert [o.name for o in sess.get_outputs()] == ["logits"]
    assert sess.run(["logits"], {"pixel_values": x[:3].numpy()})[0].shape == (3, 10)


def test_onnx_export_refuses_overwrite(tmp_path):
    model = _tiny_student()
    p = export_onnx(model, tmp_path / "m.onnx", image_size=32)
    with pytest.raises(FileExistsError):
        export_onnx(model, p, image_size=32)


def test_export_cli_bundle_from_run(tiny_cfg_factory, tmp_path):
    from distilllab.cli.export_onnx import main

    cfg = tiny_cfg_factory(training={"epochs": 1})
    run = Run.create(cfg, to_dict(cfg), [])
    final = run_experiment(cfg, run)
    run.set_status("completed")
    out = tmp_path / "bundle"
    assert main(["--runs", str(run.path), "--out", str(out), "--eval-test"]) == 0
    # tiny student: width 64, depth 2, random init, CE only, synthetic data with 10 classes, seed 0
    name = "vit-w64-d2_scratch_ce_synthetic10_s0"
    mdir = out / name
    meta = json.loads((mdir / f"{name}.json").read_text())
    # the .onnx file describes itself, without the .json
    from distilllab.deployment.onnx_export import read_metadata

    emb = read_metadata(mdir / f"{name}.onnx")
    assert emb["name"] == name and emb["depth"] == 2 and emb["embed_dim"] == 64
    assert emb["initialization"] == "random" and emb["objectives"][0]["type"] == "cross_entropy"
    assert emb["class_names"] == [f"class_{i}" for i in range(10)]
    assert emb["preprocessing"]["center_crop"] == 32
    assert "2 blocks" in emb["description"]
    assert meta["verification"]["max_abs_diff"] < 1e-4 and meta["verification"]["argmax_equal"]
    # ONNX on the test set reproduces the PyTorch fp32 measurement of the same checkpoint (CPU run).
    assert meta["metrics_onnx_measured"]["test"]["top1"] == pytest.approx(final["evaluation"]["best"]["test"]["top1"])
    assert meta["source"]["run"].endswith(run.path.name)
    readme = (out / "README.md").read_text()
    assert "{{" not in readme and f"predict_onnx.py {name} --info" in readme
    assert (out / "predict_onnx.py").exists()
    assert main(["--runs", str(run.path), "--out", str(out)]) == 2  # never overwrite


def test_model_names_are_self_describing():
    from distilllab.deployment.onnx_export import model_name

    arch = {"embed_dim": 384, "depth": 6}
    kd = [{"type": "cross_entropy", "weight": 0.5}, {"type": "logit_kl", "weight": 0.5, "params": {"temperature": 4.0}}]
    tr = {"initialization": "uniform_teacher_blocks", "objectives": kd, "dataset": "imagenette", "seed": 0}
    assert model_name(arch, tr, 10) == "vit-s-d6_teacherinit_kd-t4_imagenette10_s0"
    tr = {"initialization": "random", "objectives": [{"type": "cross_entropy", "weight": 1.0}],
          "dataset": "imagenette", "seed": 2}
    assert model_name({"embed_dim": 384, "depth": 12}, tr, 10) == "vit-s-d12_scratch_ce_imagenette10_s2"


def test_bundle_preprocessing_matches_training_eval_transform(tmp_path):
    """predict_onnx.py (numpy + PIL only) must produce exactly the tensor the eval pipeline produced."""
    from PIL import Image
    from timm.data import create_transform

    spec = importlib.util.spec_from_file_location("predict_onnx", BUNDLE / "predict_onnx.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(0)
    pp = {"resize_shorter_side": 248, "interpolation": "bicubic", "center_crop": 224,
          "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
    tf = create_transform(input_size=(3, 224, 224), is_training=False, interpolation="bicubic", crop_pct=0.9,
                          mean=pp["mean"], std=pp["std"])
    for size in [(320, 426), (500, 333), (300, 300)]:
        p = tmp_path / f"img_{size[0]}x{size[1]}.png"
        Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(p)
        ours = mod.preprocess(p, pp)
        ref = tf(Image.open(p).convert("RGB")).numpy()
        assert ours.shape == ref.shape == (3, 224, 224)
        assert np.abs(ours - ref).max() < 1e-5


def test_teacher_label_is_readable():
    from distilllab.cli.export_onnx import teacher_label

    assert teacher_label("deit_tiny_patch16_224.fb_in1k") == "DeiT-Tiny"
    assert teacher_label("deit_small_patch16_224.fb_in1k") == "DeiT-Small"
    assert teacher_label("vit_base_patch16_224.augreg_in21k") == "vit_base_patch16_224.augreg_in21k"
    assert teacher_label(None) == "no teacher"


def _bundle_meta(dataset: str, num_classes: int, objectives: list) -> dict:
    return {"name": f"vit-ti-d4_teacherinit_x_{dataset}{num_classes}_s0", "file": "m.onnx",
            "architecture": {"depth": 4, "parameters": 2_158_504, "gmacs": 0.437},
            "training": {"initialization": "uniform_teacher_blocks", "objectives": objectives,
                         "teacher": "deit_tiny_patch16_224.fb_in1k", "dataset": dataset},
            "output": {"shape": ["batch", num_classes]},
            "metrics_pytorch_measured": {"test": {"top1": 56.6}}, "verification": {"max_abs_diff": 1e-5}}


def test_bundle_readme_follows_the_dataset(tmp_path):
    from distilllab.cli.export_onnx import license_note, write_readme

    ce = [{"type": "cross_entropy", "weight": 1.0}]
    write_readme(tmp_path, [_bundle_meta("imagenet1k", 1000, ce)])
    text = (tmp_path / "README.md").read_text()
    assert "{{" not in text
    assert "1000 ImageNet-1k classes" in text and "`imagenet1k1000`" in text and "[batch, 1000]" in text
    assert "50,000-image ImageNet-1k validation set" in text and "Imagenette" not in text
    assert "ImageNet-1k (ILSVRC-2012)" in license_note({"teacher": "deit_tiny_patch16_224.fb_in1k",
                                                        "dataset": "imagenet1k"})
    nette = tmp_path / "nette"
    nette.mkdir()
    write_readme(nette, [_bundle_meta("imagenette", 10, ce)])
    assert "10 Imagenette classes" in (nette / "README.md").read_text()


def test_bundle_refuses_mixed_datasets(tmp_path):
    import pytest

    from distilllab.cli.export_onnx import write_readme

    ce = [{"type": "cross_entropy", "weight": 1.0}]
    with pytest.raises(ValueError, match="one dataset"):
        write_readme(tmp_path, [_bundle_meta("imagenet1k", 1000, ce), _bundle_meta("imagenette", 10, ce)])

