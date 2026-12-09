import pytest
import torch

from distilllab.config import ConfigError, StudentConfig
from distilllab.evaluation.complexity import analytic_vit_macs, count_macs
from distilllab.models.vit import build_student, count_parameters, describe_vit


def expected_vit_params(d, depth, patch=16, chans=3, img=224, mlp_ratio=4.0, classes=1000):
    h = int(d * mlp_ratio)
    n_patches = (img // patch) ** 2
    embed = chans * patch * patch * d + d + d + (n_patches + 1) * d  # conv w+b, cls, pos
    block = 2 * 2 * d + (3 * d * d + 3 * d) + (d * d + d) + (d * h + h) + (h * d + d)
    final = 2 * d + d * classes + classes
    return embed + depth * block + final


@pytest.mark.parametrize("depth", [12, 8, 6, 4])
def test_students_construct_and_shapes(depth):
    m = build_student(StudentConfig(depth=depth)).eval()
    assert len(m.blocks) == depth
    with torch.no_grad():
        y = m(torch.randn(2, 3, 224, 224))
    assert y.shape == (2, 1000)
    assert count_parameters(m) == expected_vit_params(384, depth)
    desc = describe_vit(m)
    assert desc["depth"] == depth and desc["embed_dim"] == 384 and desc["num_heads"] == 6
    assert desc["mlp_hidden_dim"] == 1536 and desc["num_patches"] == 196


def test_depth12_matches_deit_small_param_count():
    # DeiT-Small has 22,050,664 parameters (timm, 1000 classes).
    assert count_parameters(build_student(StudentConfig(depth=12))) == 22_050_664


@pytest.mark.parametrize("kwargs,match", [
    ({"embed_dim": 384, "num_heads": 5}, "divisible"),
    ({"image_size": 225}, "divisible"),
    ({"depth": 0}, "depth"),
    ({"drop_path_rate": 1.0}, "drop_path_rate"),
    ({"class_token": False, "global_pool": "token"}, "class_token"),
])
def test_invalid_architectures_rejected(kwargs, match):
    with pytest.raises(ConfigError, match=match):
        build_student(StudentConfig(**kwargs))


@pytest.mark.parametrize("depth", [12, 4])
def test_mac_counter_matches_analytic_formula(depth):
    m = build_student(StudentConfig(depth=depth))
    counted = count_macs(m, (3, 224, 224))["macs"]
    analytic = analytic_vit_macs(224, 16, 384, depth, 4.0, 1000)
    assert counted == analytic


def test_mac_counter_restores_fused_attention():
    m = build_student(StudentConfig(depth=2))
    before = [b.attn.fused_attn for b in m.blocks]
    count_macs(m, (3, 224, 224))
    assert [b.attn.fused_attn for b in m.blocks] == before
