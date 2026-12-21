"""Smart mask, matched mode: all-band margin and background matching."""

import json

import numpy as np
import pytest
import soundfile as sf
from scipy import signal as sps

from sed.data.augment import (
    _mix_with_scaled_noise,
    band_margin_details,
    masking_score_details,
    match_background,
)

SR = 32000


@pytest.fixture(autouse=True)
def _restore_module_state():
    from sed.data import library as lib_mod
    from sed.data.augment import set_augment_features

    original = lib_mod.LIBRARY_DIR
    yield
    lib_mod.LIBRARY_DIR = original
    set_augment_features(None)


def _clink(seed: int = 0, n: int = 12800, pos: int = 4000) -> np.ndarray:
    """Glass-like transient: a click plus decaying partials from 2.5 to 11 kHz."""
    r = np.random.RandomState(seed)
    t = np.arange(n - pos) / SR
    x = np.zeros(n, np.float64)
    for f in r.uniform(2500, 11000, 6):
        x[pos:] += r.uniform(0.3, 1.0) * np.sin(2 * np.pi * f * t + r.uniform(0, 6)) * np.exp(
            -t / r.uniform(0.03, 0.12)
        )
    x[pos:pos + 160] += 0.8 * r.randn(160) * np.exp(-np.arange(160) / 30.0)
    x += 1e-4 * r.randn(n)
    return (0.1 * x / np.max(np.abs(x))).astype(np.float32)


def _band_noise(n: int, lo: float, hi: float, seed: int) -> np.ndarray:
    r = np.random.RandomState(seed)
    b, a = sps.butter(4, [lo / (SR / 2), hi / (SR / 2)], btype="band")
    return sps.lfilter(b, a, r.randn(n + 4000))[4000:].astype(np.float32)


def _pink(n: int, seed: int) -> np.ndarray:
    r = np.random.RandomState(seed)
    spec = np.fft.rfft(r.randn(n))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    return np.fft.irfft(spec / np.sqrt(f), n).astype(np.float32)


def _legacy_pass_snr(target: np.ndarray, background: np.ndarray) -> float:
    """Lowest broadband SNR at which the default legacy gates accept the mix."""
    for snr in np.arange(-40.0, 30.5, 0.5):
        out, t, b, _ = _mix_with_scaled_noise(
            target, background, float(snr), transient_window_ms=100, sample_rate=SR,
        )
        d = masking_score_details(t, out, SR, background=b)
        if (
            d["masking_score_db"] >= 6.0
            and d["masking_score_p25_db"] >= 3.0
            and d["masking_score_min_db"] >= -3.0
        ):
            return float(snr)
    raise AssertionError("legacy gates never passed")


def test_legacy_gate_accepts_mixes_that_bury_most_of_a_clink():
    """The finding behind matched mode: the top-10-band gate passes a broadband
    background while most of the clink's own bands sit under it."""
    target = _clink(0)
    background = _pink(len(target), 3)
    snr = _legacy_pass_snr(target, background)
    out, t, b, _ = _mix_with_scaled_noise(
        target, background, snr, transient_window_ms=100, sample_rate=SR,
    )
    details = band_margin_details(t, b, SR)
    assert details["mask_band_margin_db"] < -6.0
    assert details["mask_band_clear_fraction"] < 0.6


def test_band_margin_moves_one_to_one_with_background_gain():
    target = _clink(1)
    background = _pink(len(target), 4)
    base = band_margin_details(target, background, SR)["mask_band_margin_db"]
    louder = band_margin_details(target, background * 10 ** (6 / 20), SR)["mask_band_margin_db"]
    assert louder == pytest.approx(base - 6.0, abs=0.01)


def test_active_bands_follow_the_clink_not_its_quiet_room_tone():
    target = _clink(2)
    details = band_margin_details(target, _pink(len(target), 5), SR)
    lo_hz, _hi_hz = details["mask_active_band_hz_range"]
    assert lo_hz > 1000.0
    assert details["mask_active_band_count"] >= 10


@pytest.mark.parametrize("margin", [-3.0, 0.0, 6.0, 12.0])
def test_match_background_hits_the_drawn_margin_exactly(margin):
    target = _clink(3)
    backgrounds = [_pink(len(target), 6), _band_noise(len(target), 40, 400, 7)]
    idx, rows = match_background(target, backgrounds, SR, margin_db=margin)
    assert idx is not None
    gain = rows[idx]["gain_db"]
    scaled = backgrounds[idx] * np.float32(10 ** (gain / 20))
    out, t, b, params = _mix_with_scaled_noise(
        target, scaled, 0.0, scale_noise_to_snr=False, prevent_clipping=True,
        transient_window_ms=100, sample_rate=SR,
    )
    achieved = band_margin_details(t, b, SR)
    assert achieved["mask_band_margin_db"] == pytest.approx(margin, abs=0.05)
    assert achieved["mask_band_clear_fraction"] >= (0.85 if margin > 0 else 0.0)


def test_match_background_prefers_the_background_that_covers_the_clink():
    target = _clink(4)
    bass = _band_noise(len(target), 40, 400, 8)
    babble = _band_noise(len(target), 200, 3500, 9)
    broadband = _pink(len(target), 10)
    idx, rows = match_background(target, [bass, babble, broadband], SR, margin_db=3.0)
    assert idx == 2
    assert rows[2]["spread_db"] < rows[0]["spread_db"]
    assert rows[2]["spread_db"] < rows[1]["spread_db"]


def test_silent_or_over_boosted_backgrounds_are_unusable():
    target = _clink(5)
    silent = np.zeros_like(target)
    faint = _pink(len(target), 11) * np.float32(1e-4)
    idx, rows = match_background(target, [silent, faint], SR, margin_db=0.0, max_boost_db=30.0)
    assert idx is None
    assert rows[0]["usable"] is False
    assert rows[1]["usable"] is False
    idx, _ = match_background(target, [faint], SR, margin_db=0.0, max_boost_db=None)
    assert idx == 0


# ---------------------------------------------------------------------------
# End-to-end through the UI recipe generator.
# ---------------------------------------------------------------------------


def _setup_library(tmp_path, monkeypatch, overlays: dict[str, np.ndarray]):
    from sed import config as cfg_mod
    from sed.data import library as lib_mod
    from sed.data.library import Library

    monkeypatch.setattr(cfg_mod, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(cfg_mod, "LIBRARY_DIR", tmp_path / "data_library")
    lib_mod.LIBRARY_DIR = cfg_mod.LIBRARY_DIR
    cfg_mod.ProjectLayout("p").create()
    for i in range(3):
        path = tmp_path / f"glass_{i}.wav"
        sf.write(str(path), _clink(20 + i), SR)
        Library().import_clip(path, label="glass", project_id="p")
    for name, wave in overlays.items():
        path = tmp_path / f"{name}.wav"
        sf.write(str(path), wave, SR)
        Library().import_clip(path, label="ambience", project_id="p")


def _recipe(settings: dict | None = None) -> dict:
    recipe = {
        "id": "r-matched",
        "recipe_id": "r-matched",
        "base_filters": [{"labels": ["glass"], "project_ids": ["p"]}],
        "overlay_filters": [{"labels": ["ambience"], "project_ids": ["p"]}],
    }
    if settings is not None:
        recipe["settings"] = settings
    return recipe


def _sidecars(tmp_path) -> list[dict]:
    root = tmp_path / "data_library" / "derived" / "p" / "trainval" / "glass"
    return [json.loads(p.read_text()) for p in sorted(root.glob("*.json"))]


def test_matched_recipe_keeps_every_mix_inside_the_margin_range(tmp_path, monkeypatch):
    from sed.config import Config
    from sed.data.augment import materialize_library_recipes

    n = 32000
    _setup_library(tmp_path, monkeypatch, {
        "pink": _pink(n, 1) * np.float32(0.05),
        "bass": _band_noise(n, 40, 400, 2) * np.float32(0.3),
        "babble": _band_noise(n, 200, 3500, 3) * np.float32(0.1),
    })
    cfg = Config.model_validate({"dataset": {"target_classes": ["_negative", "glass"]}})
    cfg.augmentation.samples_per_source = 2
    cfg.augmentation.pitch_shift_enabled = False
    cfg.augmentation.mix_map_enabled = False
    assert cfg.augmentation.mask_mode == "matched"
    cfg.augmentation.mask_margin_db_range = (2.0, 8.0)

    counts = materialize_library_recipes(cfg, "p", [_recipe()], seed=7, run_prefix="m")

    assert counts["glass"]["overlay"] == 6
    metas = _sidecars(tmp_path)
    assert len(metas) == 6
    for meta in metas:
        assert meta["mask_mode"] == "matched"
        assert 2.0 - 0.05 <= meta["mask_band_margin_db"] <= 8.0 + 0.05
        assert meta["mask_band_margin_db"] == pytest.approx(meta["mask_target_margin_db"], abs=0.05)
        assert meta["mask_candidates_drawn"] >= 1
        assert meta["augmentation_params"]["mask_filter_passed"] is True
        assert meta["augmentation_params"]["snr_reference"] == "band_margin_matched"
        assert meta["augmentation_settings"]["mask_mode"] == "matched"
        # The legacy score is still recorded for comparison.
        assert "masking_score_db" in meta


def test_recipe_snapshot_without_mask_mode_regenerates_with_the_legacy_gate(tmp_path, monkeypatch):
    from sed.config import Config
    from sed.data.augment import materialize_library_recipes

    _setup_library(tmp_path, monkeypatch, {"pink": _pink(32000, 1) * np.float32(0.01)})
    cfg = Config.model_validate({"dataset": {"target_classes": ["_negative", "glass"]}})
    cfg.augmentation.pitch_shift_enabled = False
    cfg.augmentation.mix_map_enabled = False
    old_snapshot = {
        "samples_per_source": 1,
        "mask_filter_enabled": True,
        "mask_min_mean_db": None,
        "mask_min_p25_db": None,
        "mask_min_band_db": None,
        "snr_db_range": [20.0, 20.0],
    }
    materialize_library_recipes(cfg, "p", [_recipe(old_snapshot)], seed=3, run_prefix="old")

    metas = _sidecars(tmp_path)
    assert metas
    for meta in metas:
        assert meta["mask_mode"] == "legacy"
        assert meta["augmentation_params"]["snr_db"] == pytest.approx(20.0)
        # Legacy mixes now carry the all-band margin too.
        assert "mask_band_margin_db" in meta


def test_ui_settings_accept_matched_mode_fields():
    from sed.config import Config
    from sed.data.inspect_server import _normalise_augmentation_settings

    cfg = Config()
    out = _normalise_augmentation_settings({
        "mask_mode": "legacy",
        "mask_margin_db_range": [3, 9],
        "mask_band_coverage": "0.8",
        "mask_active_range_db": 25,
        "mask_max_boost_db": "",
    }, cfg)
    assert out["mask_mode"] == "legacy"
    assert out["mask_margin_db_range"] == [3.0, 9.0]
    assert out["mask_band_coverage"] == pytest.approx(0.8)
    assert out["mask_active_range_db"] == pytest.approx(25.0)
    assert out["mask_max_boost_db"] is None

    bad = _normalise_augmentation_settings({"mask_mode": "nonsense"}, cfg)
    assert bad["mask_mode"] == "matched"
