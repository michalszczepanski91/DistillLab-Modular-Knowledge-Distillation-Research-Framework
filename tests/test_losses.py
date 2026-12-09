import math

import pytest
import torch
import torch.nn.functional as F

from distilllab.adapters import ModelOutput
from distilllab.config import ObjectiveConfig
from distilllab.losses import DistillationCriterion
from distilllab.losses.logit import kd_kl_div


def manual_kd(s, t, T):
    """Reference: T^2 * mean_i sum_c p_t log(p_t / p_s), in float64 with explicit formulas."""
    s, t = s.double(), t.double()
    pt = torch.exp(t / T) / torch.exp(t / T).sum(-1, keepdim=True)
    ps = torch.exp(s / T) / torch.exp(s / T).sum(-1, keepdim=True)
    return (T * T) * (pt * (pt.log() - ps.log())).sum(-1).mean()


@pytest.mark.parametrize("T", [1.0, 2.0, 4.0, 10.0])
def test_kd_matches_manual(T):
    torch.manual_seed(0)
    s, t = torch.randn(16, 10) * 3, torch.randn(16, 10) * 3
    torch.testing.assert_close(kd_kl_div(s, t, T).double(), manual_kd(s, t, T), rtol=1e-5, atol=1e-6)


def test_kd_hand_computed_value():
    # Two classes, T=1: p_t = [0.5, 0.5], p_s = softmax([0, ln 3]) = [0.25, 0.75]
    # KL = 0.5 ln(0.5/0.25) + 0.5 ln(0.5/0.75) = 0.5 ln 2 + 0.5 ln(2/3)
    s = torch.tensor([[0.0, math.log(3.0)]])
    t = torch.tensor([[0.0, 0.0]])
    expected = 0.5 * math.log(2) + 0.5 * math.log(2 / 3)
    assert kd_kl_div(s, t, 1.0).item() == pytest.approx(expected, rel=1e-6)
    # T^2 scaling with T=2 on scaled logits gives the same distributions -> 4x the value.
    assert kd_kl_div(2 * s, 2 * t, 2.0).item() == pytest.approx(4 * expected, rel=1e-6)
    assert kd_kl_div(2 * s, 2 * t, 2.0, scale_by_t2=False).item() == pytest.approx(expected, rel=1e-6)


def test_kd_zero_for_identical_and_nonnegative():
    torch.manual_seed(1)
    x = torch.randn(8, 100)
    assert kd_kl_div(x, x.clone(), 4.0).item() == pytest.approx(0.0, abs=1e-6)
    assert kd_kl_div(torch.randn(8, 100), x, 4.0).item() > 0


def test_kd_batchmean_not_classmean():
    torch.manual_seed(2)
    s, t = torch.randn(4, 1000), torch.randn(4, 1000)
    per_sample = F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1), reduction="none", log_target=True).sum(-1)
    assert kd_kl_div(s, t, 1.0).item() == pytest.approx(per_sample.mean().item(), rel=1e-5)


def test_kd_numerically_stable_for_extreme_logits():
    s = torch.tensor([[1000.0, -1000.0, 0.0]])
    t = torch.tensor([[-1000.0, 1000.0, 0.0]])
    v = kd_kl_div(s, t, 1.0)
    assert torch.isfinite(v)
    assert kd_kl_div(s.half(), t.half(), 1.0).dtype == torch.float32


def test_kd_gradient_matches_analytic():
    # d/ds [T^2 KL] = T (p_s - p_t) / B
    torch.manual_seed(3)
    T, B = 3.0, 5
    s = torch.randn(B, 7, requires_grad=True)
    t = torch.randn(B, 7)
    kd_kl_div(s, t, T).backward()
    expected = T * (F.softmax(s.detach() / T, -1) - F.softmax(t / T, -1)) / B
    torch.testing.assert_close(s.grad, expected, rtol=1e-5, atol=1e-6)


def test_criterion_weighting_and_components():
    crit = DistillationCriterion.from_config([
        ObjectiveConfig(type="cross_entropy", weight=0.3),
        ObjectiveConfig(type="logit_kl", weight=0.7, params={"temperature": 2.0}),
    ])
    torch.manual_seed(4)
    s, t, y = torch.randn(6, 10), torch.randn(6, 10), torch.randint(0, 10, (6,))
    total, comps = crit(ModelOutput(logits=s), ModelOutput(logits=t), y)
    ce = F.cross_entropy(s, y)
    kd = manual_kd(s, t, 2.0).float()
    torch.testing.assert_close(comps["cross_entropy"], ce)
    torch.testing.assert_close(comps["logit_kl"], kd, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(total, 0.3 * ce + 0.7 * kd, rtol=1e-5, atol=1e-6)
    assert crit.requires_teacher
    assert crit.names == ["cross_entropy", "logit_kl"]


def test_supervised_criterion_needs_no_teacher():
    crit = DistillationCriterion.from_config([ObjectiveConfig(type="cross_entropy")])
    assert not crit.requires_teacher and crit.teacher_request() is None
    total, _ = crit(ModelOutput(logits=torch.randn(3, 5)), None, torch.tensor([0, 1, 2]))
    assert torch.isfinite(total)


def test_label_space_mismatch_rejected():
    from distilllab.adapters import TimmViTAdapter
    from distilllab.config import ConfigError, StudentConfig
    from distilllab.models.vit import build_student

    small = dict(image_size=32, patch_size=8, embed_dim=64, depth=1, num_heads=2)
    st = TimmViTAdapter(build_student(StudentConfig(num_classes=10, **small)))
    te = TimmViTAdapter(build_student(StudentConfig(num_classes=1000, **small)))
    crit = DistillationCriterion.from_config([ObjectiveConfig(type="logit_kl")])
    with pytest.raises(ConfigError, match="label spaces"):
        crit.check_compatibility(st, te)
    te_subset = TimmViTAdapter(build_student(StudentConfig(num_classes=1000, **small)), class_indices=list(range(10)))
    crit.check_compatibility(st, te_subset)
