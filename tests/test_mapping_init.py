import pytest
import timm
import torch

from distilllab.adapters import OutputRequest, TimmViTAdapter
from distilllab.config import ConfigError, InitializationConfig, StudentConfig
from distilllab.initialization import IncompatibleWeightsError, initialize_student, resolve_block_mapping
from distilllab.mapping import first_k_mapping, last_k_mapping, uniform_mapping
from distilllab.models.vit import build_student


@pytest.mark.parametrize("mode,k,expected", [
    ("linspace", 12, list(range(12))),
    ("linspace", 8, [0, 2, 3, 5, 6, 8, 9, 11]),
    ("linspace", 6, [0, 2, 4, 7, 9, 11]),
    ("linspace", 4, [0, 4, 7, 11]),
    ("linspace", 1, [11]),
    ("end_aligned", 6, [1, 3, 5, 7, 9, 11]),
    ("end_aligned", 4, [2, 5, 8, 11]),
    ("start_aligned", 6, [0, 2, 4, 6, 8, 10]),
    ("start_aligned", 4, [0, 3, 6, 9]),
])
def test_uniform_mapping(mode, k, expected):
    assert uniform_mapping(12, k, mode) == expected


def test_first_last_k():
    assert first_k_mapping(12, 4) == [0, 1, 2, 3]
    assert last_k_mapping(12, 4) == [8, 9, 10, 11]
    with pytest.raises(ValueError):
        uniform_mapping(4, 6)


def test_explicit_mapping_out_of_range():
    with pytest.raises(ConfigError, match="out of range"):
        resolve_block_mapping(InitializationConfig(strategy="explicit", block_mapping=[0, 12]), 12, 2)


def _teacher(depth=12, embed=384, heads=6, classes=1000):
    torch.manual_seed(123)
    return timm.create_model("deit_small_patch16_224", pretrained=False, depth=depth, embed_dim=embed,
                             num_heads=heads, num_classes=classes).eval()


@pytest.mark.parametrize("strategy,mapping", [
    ("uniform_teacher_blocks", [0, 2, 4, 7, 9, 11]),
    ("first_k", [0, 1, 2, 3, 4, 5]),
    ("last_k", [6, 7, 8, 9, 10, 11]),
    ("explicit", [11, 0, 5, 5, 3, 1]),
])
def test_exact_block_transfer(strategy, mapping):
    teacher = _teacher()
    cfg = InitializationConfig(strategy=strategy, block_mapping=mapping if strategy == "explicit" else None)
    torch.manual_seed(0)
    student = build_student(StudentConfig(depth=6))
    rep = initialize_student(student, cfg, teacher)
    assert rep.block_mapping == mapping
    ts, ss = teacher.state_dict(), student.state_dict()
    for s_idx, t_idx in enumerate(mapping):
        for k, v in ss.items():
            if k.startswith(f"blocks.{s_idx}."):
                assert torch.equal(v, ts[k.replace(f"blocks.{s_idx}.", f"blocks.{t_idx}.", 1)]), k
    for k in ("patch_embed.proj.weight", "cls_token", "pos_embed", "norm.weight", "head.weight", "head.bias"):
        assert torch.equal(ss[k], ts[k])
    s = rep.summary()
    assert s["by_status"] == {"transferred": {"tensors": len(ss), "numel": sum(v.numel() for v in ss.values())}}
    unused_blocks = {int(k.split(".")[1]) for k in rep.unused_teacher_tensors}
    assert unused_blocks == set(range(12)) - set(mapping)


def test_disabled_groups_are_reported_random():
    teacher = _teacher()
    torch.manual_seed(0)
    student = build_student(StudentConfig(depth=4))
    head_before = student.head.weight.clone()
    rep = initialize_student(student, InitializationConfig(strategy="first_k", transfer_head=False), teacher)
    assert torch.equal(student.head.weight, head_before)
    assert rep.entries["head.weight"]["status"] == "random"
    assert "disabled" in rep.entries["head.weight"]["reason"]


def test_width_mismatch_raises_unless_explicitly_allowed():
    teacher = _teacher()
    student = build_student(StudentConfig(depth=4, embed_dim=192, num_heads=3))
    with pytest.raises(IncompatibleWeightsError, match="shape"):
        initialize_student(student, InitializationConfig(strategy="first_k"), teacher)
    rep = initialize_student(student, InitializationConfig(strategy="first_k", on_incompatible="random"), teacher)
    # Only head.bias (shape [1000], width-independent) is shape-compatible and transferred;
    # every other tensor is reported as random with the incompatibility reason.
    transferred = {k for k, e in rep.entries.items() if e["status"] == "transferred"}
    assert transferred == {"head.bias"}
    assert all("incompatible" in e["reason"] for k, e in rep.entries.items() if k != "head.bias")


def test_class_subset_head_transfer():
    teacher = _teacher()
    idx = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]
    student = build_student(StudentConfig(depth=12, num_classes=10))
    rep = initialize_student(student, InitializationConfig(strategy="uniform_teacher_blocks"), teacher, idx)
    assert torch.equal(student.head.weight, teacher.head.weight[idx])
    assert rep.entries["head.weight"]["transform"] == "row_subset(class_indices)"
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        s = TimmViTAdapter(student.eval())(x).logits
        t = TimmViTAdapter(teacher, idx)(x).logits
    torch.testing.assert_close(s, t, rtol=0, atol=1e-5)


def test_head_class_mismatch_without_subset_raises():
    teacher = _teacher()
    student = build_student(StudentConfig(depth=12, num_classes=10))
    with pytest.raises(IncompatibleWeightsError, match="head"):
        initialize_student(student, InitializationConfig(strategy="first_k"), teacher)


def test_depth12_equivalence_random_teacher():
    """Exact equivalence (fp32) of a 12-block student with all teacher weights transferred."""
    teacher = _teacher()
    student = build_student(StudentConfig(depth=12)).eval()
    initialize_student(student, InitializationConfig(strategy="uniform_teacher_blocks"), teacher)
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        torch.testing.assert_close(student(x), teacher(x), rtol=0, atol=0)


@pytest.mark.pretrained
def test_depth12_equivalence_pretrained_deit_small(deit_small_pretrained):
    teacher = deit_small_pretrained
    student = build_student(StudentConfig(depth=12)).eval()
    rep = initialize_student(student, InitializationConfig(strategy="uniform_teacher_blocks"), teacher)
    assert rep.summary()["fraction_numel_transferred"] == 1.0
    assert rep.unused_teacher_tensors == []
    torch.manual_seed(0)
    x = torch.randn(8, 3, 224, 224)
    with torch.no_grad():
        ys, yt = student(x), teacher(x)
    # Same module class, same weights, same kernels: bit-identical in fp32 eval mode.
    torch.testing.assert_close(ys, yt, rtol=0, atol=0)
    assert torch.equal(ys.argmax(-1), yt.argmax(-1))


def test_adapter_hidden_states_match_manual_forward():
    m = _teacher(depth=4).eval()
    ad = TimmViTAdapter(m)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = ad(x, OutputRequest(logits=True, hidden_states=(0, 3)))
        h = m._pos_embed(m.patch_embed(x))
        hs = []
        for b in m.blocks:
            h = b(h)
            hs.append(h)
        ref_logits = m(x)
    torch.testing.assert_close(out.hidden_states[0], hs[0])
    torch.testing.assert_close(out.hidden_states[3], hs[3])
    torch.testing.assert_close(out.logits, ref_logits)
    assert out.cls_token(3).shape == (2, 384) and out.patch_tokens(3).shape == (2, 196, 384)
    only = ad(x, OutputRequest(logits=False, hidden_states=(1,)))
    assert only.logits is None and set(only.hidden_states) == {1}


def test_initialization_source_separates_init_from_the_kd_teacher(tiny_cfg_factory):
    """Student starts from blocks of one model (64 channels) and distils from a wider one (96 channels)."""
    import copy

    import pytest
    import torch

    from conftest import TINY_TEACHER
    from distilllab.config import ConfigError
    from distilllab.initialization.transfer import IncompatibleWeightsError
    from distilllab.runner import build_components

    wide = copy.deepcopy(TINY_TEACHER)
    wide["model_kwargs"] = {**wide["model_kwargs"], "embed_dim": 96}
    kd = {"objectives": [{"type": "cross_entropy", "weight": 0.5},
                         {"type": "logit_kl", "weight": 0.5, "params": {"temperature": 4.0}}]}
    init = {"strategy": "uniform_teacher_blocks"}

    # Without a separate source the 96-channel teacher cannot initialize a 64-channel student.
    with pytest.raises(IncompatibleWeightsError):
        build_components(tiny_cfg_factory(teacher=wide, distillation=kd, student={"initialization": init}))

    c = build_components(tiny_cfg_factory(teacher=wide, distillation=kd,
                                          student={"initialization": {**init, "source": copy.deepcopy(TINY_TEACHER)}}))
    rep = c.init_report.summary()
    assert rep["by_status"] == {"transferred": {"tensors": rep["total_tensors"], "numel": rep["total_numel"]}}
    assert c.init_report.source_model["architecture"] == "vit_tiny_patch16_224"
    assert c.teacher.adapter.model.embed_dim == 96 and c.student.model.embed_dim == 64
    x = torch.randn(4, 3, 32, 32)
    loss, _ = c.criterion(c.student(x, c.criterion.student_request()), c.teacher(x, c.criterion.teacher_request()),
                          torch.zeros(4, dtype=torch.long))
    assert torch.isfinite(loss)

    with pytest.raises(ConfigError, match="copies no model weights"):
        tiny_cfg_factory(student={"initialization": {"strategy": "random", "source": copy.deepcopy(TINY_TEACHER)}})
