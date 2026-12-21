"""OpenVINO/NNCF telemetry stays off in sed processes (it can deadlock them)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

pytest.importorskip("openvino_telemetry")


def test_importing_sed_declines_vendor_telemetry():
    import sed  # noqa: F401
    from openvino_telemetry.utils.opt_in_checker import ConsentCheckResult, OptInChecker

    assert OptInChecker().check(False, disable_in_ci=False) == ConsentCheckResult.DECLINED


def test_openvino_converter_telemetry_has_no_consent_and_sends_nothing(monkeypatch):
    import sed  # noqa: F401
    ovc_telemetry = pytest.importorskip("openvino.tools.ovc.telemetry_utils")

    telemetry = ovc_telemetry.init_ovc_telemetry()
    sent = []
    monkeypatch.setattr(telemetry.sender, "send", lambda *a, **k: sent.append(a))

    telemetry.send_event("ovc", "framework", "onnx")

    assert telemetry.consent is False
    assert sent == []


def test_env_switch_leaves_vendor_behaviour_alone():
    env = dict(os.environ, SED_ALLOW_VENDOR_TELEMETRY="1")
    code = (
        "import sed\n"
        "from sed import vendor_telemetry as v\n"
        "from openvino_telemetry.utils.opt_in_checker import OptInChecker\n"
        "print(v._disabled, OptInChecker.check.__name__)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert out == "False check"


def test_disable_revokes_an_existing_vendor_instance():
    code = """
from openvino_telemetry.main import Telemetry
from openvino_telemetry.utils.opt_in_checker import ConsentCheckResult, OptInChecker

# Instantiate without reading or writing user consent, then simulate consent
# that was granted before sed loaded. No event has been submitted.
OptInChecker.check = lambda *args, **kwargs: ConsentCheckResult.DECLINED
telemetry = Telemetry("test", "1", "test", backend="ga4")
telemetry.consent = True

import sed
assert not telemetry.consent
"""
    env = dict(os.environ)
    env.pop("SED_ALLOW_VENDOR_TELEMETRY", None)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_nncf_runtime_telemetry_shares_the_opt_out():
    pytest.importorskip("nncf")
    code = """
import sed
from nncf.telemetry.wrapper import NNCFTelemetry

telemetry = NNCFTelemetry()._impl
assert telemetry.consent is False

def unexpected_send(*args, **kwargs):
    raise AssertionError("vendor sender must not run")
telemetry.sender.send = unexpected_send
telemetry.send_event("quantization", "test", "none")
"""
    env = dict(os.environ)
    env.pop("SED_ALLOW_VENDOR_TELEMETRY", None)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
