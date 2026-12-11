"""Review F7: say where each threshold comes from, and flag a hidden calibration."""

from __future__ import annotations

import pytest

from sed.config import (
    THRESHOLD_SOURCE_BUNDLE_TARGET,
    THRESHOLD_SOURCE_CALIBRATED,
    THRESHOLD_SOURCE_DEFAULT,
    THRESHOLD_SOURCE_EDGE,
    Config,
    dump_config_snapshot,
    dump_runtime_settings,
    edge_threshold_classes,
    load_config_for_inference,
    threshold_provenance,
)


def _bundle(tmp_path, monkeypatch, edge_toml: str, *, bundle_targets: dict | None = None):
    from sed import config as cfg_mod

    monkeypatch.setattr(cfg_mod, "PROJECTS_DIR", tmp_path)
    layout = cfg_mod.ProjectLayout("p")
    layout.create()
    frozen = Config.model_validate({
        "dataset": {"target_classes": ["_negative", "cheers_loud", "cheers_quiet"]},
        "model": {"pretrained": False},
        "targets": bundle_targets or {},
    })
    assert frozen.model.classes == ["_negative", "cheers_loud", "cheers_quiet"]
    model_dir = layout.model_dir("m1")
    dump_config_snapshot(frozen, model_dir / "training_config.json")
    dump_runtime_settings(
        {"thresholds": {"cheers_loud": 0.93, "cheers_quiet": 0.88}},
        model_dir / "runtime_settings.json",
    )
    layout.config_toml.write_text(edge_toml, encoding="utf-8")
    return layout, model_dir


def test_edge_threshold_overrides_bundle_calibration_and_says_so(tmp_path, monkeypatch):
    _bundle(tmp_path, monkeypatch, """
[targets]
cheers_loud = { enabled = true, threshold = 0.6 }
cheers_quiet = { enabled = true }
""")

    cfg = load_config_for_inference("p")
    sources = {
        t.class_name: t
        for t in threshold_provenance(cfg, edge_threshold_classes=edge_threshold_classes("p"))
    }

    loud = sources["cheers_loud"]
    assert cfg.class_threshold("cheers_loud") == pytest.approx(0.6)
    assert loud.source == THRESHOLD_SOURCE_EDGE
    assert loud.calibrated == pytest.approx(0.93)
    assert loud.overrides_calibration is True
    assert loud.describe() == "cheers_loud 0.60 (edge override, bundle calibrated 0.93)"

    quiet = sources["cheers_quiet"]
    assert quiet.value == pytest.approx(0.88)
    assert quiet.source == THRESHOLD_SOURCE_CALIBRATED
    assert quiet.overrides_calibration is False
    assert quiet.describe() == "cheers_quiet 0.88 (bundle calibrated)"
    assert "_negative" not in sources


def test_bundle_target_threshold_is_reported_as_bundle_target(tmp_path, monkeypatch):
    _bundle(
        tmp_path,
        monkeypatch,
        "",
        bundle_targets={"cheers_loud": {"enabled": True, "threshold": 0.7}},
    )

    cfg = load_config_for_inference("p")
    sources = {
        t.class_name: t
        for t in threshold_provenance(cfg, edge_threshold_classes=edge_threshold_classes("p"))
    }

    assert sources["cheers_loud"].source == THRESHOLD_SOURCE_BUNDLE_TARGET
    assert sources["cheers_loud"].overrides_calibration is True


def test_uncalibrated_class_falls_back_to_default_threshold():
    cfg = Config()
    cfg.model.classes = ["_negative", "cheers_loud"]
    cfg.inference.default_threshold = 0.9

    (only,) = threshold_provenance(cfg)

    assert only.source == THRESHOLD_SOURCE_DEFAULT
    assert only.value == pytest.approx(0.9)
    assert only.calibrated is None
    assert only.overrides_calibration is False


def test_check_deploy_warns_when_edge_threshold_hides_calibration(tmp_path, monkeypatch):
    from sed.doctor import doctor_deploy

    _, model_dir = _bundle(tmp_path, monkeypatch, """
[targets]
cheers_loud = { enabled = true, threshold = 0.6 }
cheers_quiet = { enabled = true }
""")
    (model_dir / "model_int8.xml").write_text("not a real IR", encoding="utf-8")
    cfg = load_config_for_inference("p")

    checks = {c.name: c for c in doctor_deploy(cfg, "p")}

    override = checks["threshold override"]
    assert override.status == "WARN"
    assert "cheers_loud 0.60 (edge override, bundle calibrated 0.93)" in override.detail
    assert "[targets].cheers_loud" in override.fix
    assert "thresholds" not in checks or checks["thresholds"].status != "PASS"


def test_check_deploy_ok_when_calibrated_values_are_in_use(tmp_path, monkeypatch):
    from sed.doctor import doctor_deploy

    _, model_dir = _bundle(tmp_path, monkeypatch, "")
    (model_dir / "model_int8.xml").write_text("not a real IR", encoding="utf-8")
    cfg = load_config_for_inference("p")

    checks = {c.name: c for c in doctor_deploy(cfg, "p")}

    assert "threshold override" not in checks
    assert checks["thresholds"].status == "PASS"
    assert "cheers_loud 0.93 (bundle calibrated)" in checks["thresholds"].detail


def test_startup_lines_show_threshold_sources(tmp_path, monkeypatch):
    from sed.runtime.run import _startup_lines

    _bundle(tmp_path, monkeypatch, """
[targets]
cheers_loud = { enabled = true, threshold = 0.6 }
""")
    model_dir = tmp_path / "p" / "models" / "m1"
    (model_dir / "model_int8.xml").write_text("ir", encoding="utf-8")
    (model_dir / "model_int8.bin").write_text("bin", encoding="utf-8")
    cfg = load_config_for_inference("p")
    sources = threshold_provenance(
        cfg, edge_threshold_classes=edge_threshold_classes("p"), classes=["cheers_loud"],
    )

    lines = _startup_lines(
        cfg=cfg,
        project_id="p",
        active_targets={"cheers_loud"},
        with_artnet=False,
        artnet_enabled=False,
        live=False,
        verbose=False,
        mining_enabled=False,
        threshold_sources=sources,
    )

    assert "Thresholds: cheers_loud 0.60 (edge override, bundle calibrated 0.93)" in lines
