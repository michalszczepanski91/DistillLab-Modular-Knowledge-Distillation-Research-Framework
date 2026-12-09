import json
import shutil

import pytest
import torch

from distilllab.adapters import OutputRequest
from distilllab.config import load_config, to_dict
from distilllab.runner import build_components, run_experiment
from distilllab.tracking.run import Run
from distilllab.training.checkpoint import load_checkpoint

KD = {"objectives": [{"type": "cross_entropy", "weight": 0.5},
                     {"type": "logit_kl", "weight": 0.5, "params": {"temperature": 4.0}}]}


def _run(cfg, tmp_path=None):
    run = Run.create(cfg, to_dict(cfg), [])
    final = run_experiment(cfg, run)
    run.set_status("completed")
    return run, final


def _epochs(run):
    return [json.loads(l) for l in (run.metrics_dir / "epochs.jsonl").read_text().splitlines()]


def test_teacher_frozen_no_grad_no_update(tiny_cfg_factory):
    cfg = tiny_cfg_factory(distillation=KD)
    c = build_components(cfg)
    t_before = {k: v.clone() for k, v in c.teacher.state_dict().items()}
    s_before = {k: v.clone() for k, v in c.student.state_dict().items()}
    assert not any(p.requires_grad for p in c.teacher.parameters())
    c.teacher.train()  # must be ignored
    assert not c.teacher.training and not c.teacher.adapter.model.training

    from distilllab.training.optim import build_optimizer

    opt = build_optimizer([c.student, c.criterion], cfg.training.optimizer)
    x, y = next(iter(torch.utils.data.DataLoader(c.data.train, batch_size=8)))
    c.student.train()
    s = c.student(x, c.criterion.student_request())
    t = c.teacher(x, c.criterion.teacher_request())
    assert not t.logits.requires_grad and t.logits.grad_fn is None  # no graph built for the teacher
    loss, comps = c.criterion(s, t, y)
    loss.backward()
    assert all(p.grad is None for p in c.teacher.parameters())
    grads = [p.grad for p in c.student.parameters()]
    assert all(g is not None for g in grads) and sum(g.abs().sum() for g in grads) > 0
    opt.step()
    for k, v in c.teacher.state_dict().items():
        assert torch.equal(v, t_before[k]), k
    assert any(not torch.equal(v, s_before[k]) for k, v in c.student.state_dict().items())


def test_kd_gradient_reaches_student_only_through_kl(tiny_cfg_factory):
    cfg = tiny_cfg_factory(distillation={"objectives": [{"type": "logit_kl", "weight": 1.0}]})
    c = build_components(cfg)
    x, y = next(iter(torch.utils.data.DataLoader(c.data.train, batch_size=8)))
    loss, _ = c.criterion(c.student(x), c.teacher(x), y)
    loss.backward()
    assert c.student.model.head.weight.grad.abs().sum() > 0


def test_overfit_tiny_random_label_dataset(tiny_cfg_factory):
    """Memorize 32 noise images with random labels: requires correct forward/backward/optimizer wiring."""
    cfg = tiny_cfg_factory(
        teacher=None,
        dataset={"synthetic": {"num_classes": 10, "train_size": 32, "mode": "random_labels"}},
        training={"epochs": 60, "batch_size": 32, "device": "cpu", "log_every": 50,
                  "optimizer": {"learning_rate": 3e-3, "weight_decay": 0.0},
                  "scheduler": {"type": "constant", "warmup_epochs": 0}},
        evaluation={"complexity": False, "evaluate_teacher": False, "teacher_agreement": False},
    )
    run, final = _run(cfg)
    ev = final["evaluation"]["last"]["val"]  # random_labels: val == train samples, eval mode
    assert ev["top1"] == 100.0
    assert ev["loss"] < 0.05
    ep = _epochs(run)
    assert ep[0]["train_loss_total"] > 2.0  # ~ln(10) at start


SYNTH = {"num_classes": 10, "train_size": 512, "val_size": 128, "test_size": 256, "mode": "class_patterns",
         "noise_std": 1.0}
TEACHER_ARCH = {"image_size": 32, "patch_size": 8, "embed_dim": 64, "depth": 4, "num_heads": 2, "num_classes": 10}


@pytest.fixture(scope="module")
def trained_tiny_teacher(tmp_path_factory):
    """Supervised training of a tiny 4-block ViT; its best checkpoint becomes a KD teacher."""
    from distilllab.config import config_from_dict
    from tests.conftest import tiny_raw

    root = tmp_path_factory.mktemp("teacher")
    raw = tiny_raw(teacher=None, student=dict(TEACHER_ARCH), dataset={"synthetic": dict(SYNTH)},
                   training={"epochs": 5, "batch_size": 32, "device": "cpu", "optimizer": {"learning_rate": 1e-3}},
                   output={"root": str(root), "tensorboard": False})
    cfg = config_from_dict(raw)
    run, final = _run(cfg)
    return run, final


def test_supervised_training_learns_patterns(trained_tiny_teacher):
    run, final = trained_tiny_teacher
    assert final["evaluation"]["best"]["test"]["top1"] >= 95.0  # chance = 10 %
    assert (run.ckpt_dir / "last.pt").exists() and (run.ckpt_dir / "best.pt").exists()
    ep = _epochs(run)
    assert ep[-1]["train_loss_total"] < 0.5 * ep[0]["train_loss_total"]


def test_kd_without_labels_transfers_teacher_knowledge(trained_tiny_teacher, tiny_cfg_factory):
    """Pure KD (weight 0 on labels): a random-init student must learn the teacher's function and,
    through it, the true labels it never sees."""
    from distilllab.evaluation.metrics import evaluate
    from distilllab.runner import make_loader

    t_run, t_final = trained_tiny_teacher
    teacher_cfg = {"provider": "timm", "architecture": "vit_tiny_patch16_224", "pretrained": False,
                   "num_classes": 10, "checkpoint": str(t_run.ckpt_dir / "best.pt"),
                   "model_kwargs": {"img_size": 32, "patch_size": 8, "embed_dim": 64, "depth": 4, "num_heads": 2}}
    cfg = tiny_cfg_factory(
        teacher=teacher_cfg,
        distillation={"objectives": [{"type": "logit_kl", "weight": 1.0, "params": {"temperature": 2.0}}]},
        student={"initialization": {"strategy": "random"}},
        dataset={"synthetic": dict(SYNTH)},
        training={"epochs": 5, "batch_size": 32, "device": "cpu", "optimizer": {"learning_rate": 1e-3}},
    )
    c = build_components(cfg)
    ld = make_loader(c.data.test, 64, 0, c.device, train=False)
    teacher_acc = evaluate(c.teacher, ld, c.device)["top1"]
    assert teacher_acc == pytest.approx(t_final["evaluation"]["best"]["test"]["top1"])  # checkpoint loaded exactly
    init_agree = evaluate(c.student, ld, c.device, teacher=c.teacher)["teacher_agreement"]

    run, final = _run(cfg)
    ep = _epochs(run)
    test = final["evaluation"]["last"]["test"]
    assert init_agree < 40.0
    assert test["teacher_agreement"] >= 90.0
    assert test["top1"] >= 85.0  # labels never used in the loss
    assert ep[-1]["train_loss_logit_kl"] < 0.25 * ep[0]["train_loss_logit_kl"]


def test_resume_reproduces_uninterrupted_run(tiny_cfg_factory, monkeypatch):
    """Interrupt after epoch 2 of 4, resume from last.pt: weights, steps and metrics must equal an
    uninterrupted run (CPU, bit-exact). Covers optimizer, scheduler, grad-scaler and RNG state."""
    import distilllab.training.engine as eng

    cfg = tiny_cfg_factory(distillation=KD, student={"drop_path_rate": 0.1, "proj_drop_rate": 0.1},
                           training={"epochs": 4, "batch_size": 16, "device": "cpu", "grad_accum_steps": 2,
                                     "clip_grad_norm": 1.0, "optimizer": {"learning_rate": 1e-3},
                                     "scheduler": {"type": "cosine", "warmup_epochs": 1}})
    full_run, full = _run(cfg)

    interrupted = Run.create(cfg, to_dict(cfg), [])
    orig = eng.Trainer.train_one_epoch

    def interrupt_at_epoch_3(self, epoch):
        if epoch == 2:
            raise KeyboardInterrupt("simulated interruption")
        return orig(self, epoch)

    monkeypatch.setattr(eng.Trainer, "train_one_epoch", interrupt_at_epoch_3)
    with pytest.raises(KeyboardInterrupt):
        run_experiment(cfg, interrupted)
    monkeypatch.setattr(eng.Trainer, "train_one_epoch", orig)
    assert load_checkpoint(interrupted.ckpt_dir / "last.pt")["epoch"] == 2

    resumed_final = run_experiment(cfg, interrupted, resume=True)
    a = load_checkpoint(full_run.ckpt_dir / "last.pt")
    b = load_checkpoint(interrupted.ckpt_dir / "last.pt")
    assert a["epoch"] == b["epoch"] == 4 and a["global_step"] == b["global_step"]
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert full["evaluation"] == resumed_final["evaluation"]
    # epoch rows 1-2 (before interruption) and 3-4 (after resume) are logged exactly once each
    assert [r["epoch"] for r in _epochs(interrupted)] == [1, 2, 3, 4]
    for ra, rb in zip(_epochs(full_run), _epochs(interrupted)):
        assert ra["train_loss_total"] == rb["train_loss_total"]


def test_reproducible_from_resolved_config(tiny_cfg_factory):
    cfg = tiny_cfg_factory(distillation=KD)
    r1, f1 = _run(cfg)
    cfg_again = load_config(r1.path / "config.resolved.yaml")
    assert to_dict(cfg_again) == to_dict(cfg)
    r2, f2 = _run(cfg_again)
    assert r1.path != r2.path  # never overwritten
    assert f1["evaluation"] == f2["evaluation"]
    w1, w2 = load_checkpoint(r1.ckpt_dir / "last.pt")["model"], load_checkpoint(r2.ckpt_dir / "last.pt")["model"]
    assert all(torch.equal(w1[k], w2[k]) for k in w1)
    assert (r1.metrics_dir / "train_steps.csv").read_text() .count("\n") == (r2.metrics_dir / "train_steps.csv").read_text().count("\n")


def test_failed_run_is_recorded(tiny_cfg_factory, tmp_path):
    from distilllab.cli.train import main
    import yaml

    raw = to_dict(tiny_cfg_factory())
    raw["training"]["optimizer"]["learning_rate"] = 1e30  # diverges -> non-finite loss
    raw["training"]["epochs"] = 3
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(Exception):
        main(["--config", str(p)])
    runs = list((tmp_path / "experiments" / "test").iterdir())
    st = json.loads((runs[0] / "status.json").read_text())
    assert st["status"] == "failed" and "NonFinite" in st["error"]
    assert (runs[0] / "error.log").read_text()


def test_hidden_state_request_only_when_needed(tiny_cfg_factory):
    c = build_components(tiny_cfg_factory(distillation=KD))
    assert c.criterion.student_request() == OutputRequest(logits=True)
    assert c.criterion.teacher_request() == OutputRequest(logits=True)
