import pytest
import yaml

from distilllab.config import ConfigError, apply_override, config_from_dict, load_config, save_config, to_dict
from tests.conftest import tiny_raw


def test_defaults_are_explicit_in_resolved_config(tiny_cfg_factory):
    cfg = tiny_cfg_factory()
    d = to_dict(cfg)
    assert d["student"]["initialization"]["strategy"] == "random"
    assert d["training"]["grad_accum_steps"] == 1
    assert d["dataset"]["preprocessing"]["mean"] == [0.485, 0.456, 0.406]


def test_resolved_config_roundtrip(tiny_cfg_factory, tmp_path):
    cfg = tiny_cfg_factory()
    p = tmp_path / "resolved.yaml"
    save_config(cfg, p)
    assert to_dict(load_config(p)) == to_dict(cfg)


def test_unknown_key_rejected():
    raw = tiny_raw()
    raw["student"]["depht"] = 6
    with pytest.raises(ConfigError, match="depht"):
        config_from_dict(raw)


def test_wrong_type_rejected():
    raw = tiny_raw()
    raw["student"]["depth"] = "six"
    with pytest.raises(ConfigError, match="student.depth"):
        config_from_dict(raw)


def test_invalid_literal_rejected():
    raw = tiny_raw()
    raw["training"]["precision"] = "fp8"
    with pytest.raises(ConfigError, match="precision"):
        config_from_dict(raw)


def test_overrides_including_list_index():
    raw = tiny_raw(distillation={"objectives": [{"type": "cross_entropy", "weight": 0.5},
                                                {"type": "logit_kl", "weight": 0.5, "params": {"temperature": 4.0}}]})
    apply_override(raw, "student.depth=3")
    apply_override(raw, "distillation.objectives.1.params.temperature=2.0")
    apply_override(raw, "student.initialization.strategy=first_k")
    cfg = config_from_dict(raw)
    assert cfg.student.depth == 3
    assert cfg.distillation.objectives[1].params["temperature"] == 2.0
    assert cfg.student.initialization.strategy == "first_k"


def test_env_interpolation(monkeypatch):
    raw = tiny_raw()
    raw["dataset"]["root"] = "${MY_DATA_ROOT}/x"
    raw["dataset"]["num_workers"] = "${NW:-3}"
    monkeypatch.setenv("MY_DATA_ROOT", "/somewhere")
    cfg = config_from_dict(raw)
    assert cfg.dataset.root == "/somewhere/x"
    assert cfg.dataset.num_workers == 3
    monkeypatch.delenv("MY_DATA_ROOT")
    with pytest.raises(ConfigError, match="MY_DATA_ROOT"):
        config_from_dict(raw)


def test_base_includes(tmp_path):
    (tmp_path / "base.yaml").write_text(yaml.safe_dump({"student": {"depth": 8, "embed_dim": 64, "num_heads": 2}}))
    (tmp_path / "exp.yaml").write_text(yaml.safe_dump({"_base_": ["base.yaml"], "experiment": {"name": "x"},
                                                       "student": {"depth": 4}}))
    cfg = load_config(tmp_path / "exp.yaml")
    assert cfg.student.depth == 4 and cfg.student.embed_dim == 64


@pytest.mark.parametrize("mutation,match", [
    (lambda r: r["student"].update(num_heads=3), "divisible"),
    (lambda r: r["student"].update(image_size=30), "patch_size"),
    (lambda r: r["student"].update(depth=0), "depth"),
    (lambda r: r.update(teacher=None, distillation={"objectives": [{"type": "logit_kl"}]}), "requires a teacher"),
    (lambda r: r["student"].update(initialization={"strategy": "explicit"}), "block_mapping"),
    (lambda r: r["student"].update(initialization={"strategy": "explicit", "block_mapping": [0]}), "entries"),
    (lambda r: r.update(distillation={"objectives": [{"type": "logit_kl", "params": {"temprature": 2}}]}), "temprature"),
    (lambda r: r.update(distillation={"objectives": [{"type": "logit_kl", "params": {"temperature": 0}}]}), "temperature"),
    (lambda r: r.update(distillation={"objectives": [{"type": "nonexistent"}]}), "unknown objective"),
])
def test_invalid_configs_rejected(mutation, match):
    raw = tiny_raw()
    mutation(raw)
    with pytest.raises(ConfigError, match=match):
        config_from_dict(raw)


def test_all_shipped_configs_validate(monkeypatch):
    from pathlib import Path

    monkeypatch.setenv("DATASET_ROOT", "/data")
    root = Path(__file__).resolve().parents[1] / "configs" / "experiments"
    # Files starting with "_" are include-only partials (e.g. a sweep's _recipe.yaml). They are validated
    # through the configs that include them.
    files = sorted(f for f in root.rglob("*.yaml") if not f.name.startswith("_"))
    assert len(files) >= 17
    for f in files:
        load_config(f)
