"""OpenVINO runs models at the precision they were trained at, on every CPU."""

from __future__ import annotations

from pathlib import Path

from sed.config import Config
from sed.runtime import backends


def test_cpu_config_pins_f32_by_default():
    assert backends.openvino_cpu_config() == {"INFERENCE_PRECISION_HINT": "f32"}
    assert backends.openvino_cpu_config(Config()) == {"INFERENCE_PRECISION_HINT": "f32"}


def test_cpu_config_auto_leaves_the_plugin_default_and_merges_extras():
    cfg = Config.model_validate({"inference": {"openvino_precision": "auto"}})
    assert backends.openvino_cpu_config(cfg, PERFORMANCE_HINT="LATENCY") == {
        "PERFORMANCE_HINT": "LATENCY",
    }


def test_compile_openvino_model_passes_the_pin(monkeypatch):
    seen = {}

    class FakeCore:
        def compile_model(self, model, device, config):
            seen.update(device=device, config=dict(config))
            return "compiled"

    monkeypatch.setattr(backends, "load_openvino_model", lambda *a, **k: "model")
    model, compiled = backends.compile_openvino_model(
        FakeCore(), Path("m.xml"), Config(), batch_size=1,
        config={"PERFORMANCE_HINT": "LATENCY"},
    )

    assert (model, compiled) == ("model", "compiled")
    assert seen["device"] == "CPU"
    assert seen["config"] == {
        "INFERENCE_PRECISION_HINT": "f32",
        "PERFORMANCE_HINT": "LATENCY",
    }
