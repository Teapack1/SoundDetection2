"""Glass identity encoder, production frontend, model catalog and export."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sed.audio.features import build_feature_extractor, model_fit_report  # noqa: E402
from sed.config import Config, FeaturesCfg  # noqa: E402
from sed.data.presets import builtin_preset  # noqa: E402
from sed.train.backbones import get_spec  # noqa: E402
from sed.train.glass_cnn_v3 import GlassCNNv3, _Pack  # noqa: E402
from sed.train.model import SedModel  # noqa: E402
from sed.train.model_lab import (  # noqa: E402
    architecture_by_id,
    materialize_training_config,
    recommended_feature_for,
    validate_recipe_params,
)

NAME = "glass-cnn-v3"


def config(preset):
    return materialize_training_config(
        Config.model_validate(
            {
                "features": {k: v for k, v in preset.items() if k in FeaturesCfg.model_fields},
                "model": {
                    "recipe_id": NAME,
                    "backbone": NAME,
                    "initialization": "random",
                    "pretrained": False,
                    "sample_rate": preset["sample_rate"],
                },
            }
        )
    )


@pytest.mark.parametrize(("ms", "frames"), [(400, 81), (600, 121), (800, 161)])
def test_real_frontend_and_presets(ms, frames):
    cfg = config(builtin_preset(f"glass-v3-linear-{ms}ms"))
    assert cfg.model.params == {"pooling": "attention", "local_contrast": True}
    assert cfg.features.scaling_stats == {"mean": [0.0], "std": [5.0]}
    spec = get_spec(NAME)
    assert (spec.native_bands, spec.native_frames, spec.downsample) == (739, 81, 4)
    if ms == 400:
        default = config(recommended_feature_for(architecture_by_id(NAME)))
        assert default.features == cfg.features
    wave = np.random.default_rng(42).normal(0, 0.02, int(ms * 44.1)).astype("float32")
    z = torch.as_tensor(build_feature_extractor(cfg)(wave))
    assert z.shape == (1, 739, frames)
    assert torch.isfinite(z).all()
    report = model_fit_report(cfg.features, NAME, False, 44100, params=cfg.model.params)
    assert report["feature_map"] == [185, (frames + 3) // 4]
    assert "temporal attention" in report["head"]
    assert report["feat_dim"] == 192
    assert report["n_stages"] == 7


def test_pack_retains_every_position_even_at_an_odd_boundary():
    for rows, frames in [(13, 17), (8, 8), (13, 12), (12, 13)]:
        x = torch.randn(2, 4, rows, frames)
        packed = _Pack(rows, frames)(x)
        restored = torch.nn.functional.pixel_shuffle(packed, 2)
        assert torch.equal(restored[..., :rows, :frames], x)


def test_relative_level_and_onset_preserve_quiet_peaks():
    model = GlassCNNv3(n_bands=32, n_frames=25)
    x = torch.full((1, 1, 32, 25), -3.0)
    x[:, :, 10, 4:7] += 0.2
    x[:, :, 21, 4:7] += 1.0
    z = model.input_planes(x)
    torch.testing.assert_close(z[:, :1], x)
    assert z[0, 1, 10, 4].item() == pytest.approx(0.2)
    assert z[0, 1, 10, 5:].count_nonzero() == 0
    assert z[0, 2, 10, 5].item() == pytest.approx(0.2 * 8 / 9)
    torch.testing.assert_close(z[:, 1:], model.input_planes(x + 2.0)[:, 1:])
    assert z[0, 2, [0, -1]].abs().max() < 1e-6


@pytest.mark.parametrize(("pooling", "contrast"), [("mean", False), ("attention", True)])
def test_stages_and_gradient_coverage(pooling, contrast):
    params = validate_recipe_params(
        architecture_by_id(NAME), {"pooling": pooling, "local_contrast": contrast}
    )
    model = SedModel(NAME, 4, False, 128, 81, params=params, head_dropout=0)
    net = model.backbone
    params = [p for _, stage in net.fine_tune_stages() for p in stage.parameters()]
    assert len(params) == len(set(params)) == len(list(net.parameters()))
    x = torch.randn(2, 1, 128, 81, requires_grad=True)
    y = model(x)
    y.square().sum().backward()
    assert y.shape == (2, 4)
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum((0, 1, 3)).min() > 0
    assert x.grad.abs().sum((0, 1, 2)).min() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if not contrast:
        assert net.input_planes(x)[:, 2].count_nonzero() == 0
        assert net.pool.score is None


def test_invalid_config_and_geometry():
    cfg = config(builtin_preset("glass-v3-linear-600ms"))
    cfg.features.compression = "db"
    with pytest.raises(ValueError, match="GlassCNN-v3 frontend rejected"):
        build_feature_extractor(cfg)
    for kwargs in (
        {"in_chans": 3},
        {"pretrained": True},
        {"n_bands": 1025},
        {"n_frames": 15},
        {"pooling": "bad"},
    ):
        with pytest.raises(ValueError):
            GlassCNNv3(**kwargs)
    with pytest.raises(ValueError, match="input must have shape"):
        GlassCNNv3()(torch.randn(1, 1, 739, 121))


@pytest.mark.parametrize(("rows", "frames"), [(739, 121), (128, 81), (971, 161)])
def test_openvino_dynamic_batch_logits(tmp_path, rows, frames):
    ov = pytest.importorskip("openvino")
    from sed.export.openvino import _export_onnx, convert_onnx_to_ir

    torch.manual_seed(321)
    model = SedModel(NAME, 4, False, rows, frames).eval()
    path = _export_onnx(model, tmp_path / "model.onnx", rows, frames)
    ir = convert_onnx_to_ir(path, rows, frames)
    compiled = ov.Core().compile_model(
        ir, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 2}
    )
    assert compiled.input().partial_shape[0].is_dynamic
    for batch in (1, 3):
        x = torch.randn(batch, 1, rows, frames)
        with torch.inference_mode():
            expected = model(x).numpy()
        logits = compiled([x.numpy()])[0]
        np.testing.assert_allclose(logits, expected, rtol=2e-4, atol=2e-5)


def test_recipe_selection_preserves_pitch_without_overwriting_user_settings():
    from sed.data.inspect_server import _model_selection_augmentation_defaults

    for mode in ("random", "parent"):
        kwargs = {"architecture_id": NAME, "initialization": mode}
        assert (
            _model_selection_augmentation_defaults(Config(), **kwargs)["pitch_shift_enabled"]
            is False
        )
        cfg = Config.model_validate(
            {"augmentation": {"pitch_shift_enabled": True, "overlay_enabled": False}}
        )
        assert _model_selection_augmentation_defaults(cfg, **kwargs) == {}
