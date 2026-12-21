"""Keep OpenVINO and NNCF usage telemetry off inside sed processes.

OpenVINO's model converter (`ov.convert_model`) and NNCF send usage events to
Google Analytics unless the machine has opted out with `opt_in_out --opt_out`
(no consent file counts as consent). Each event is sent from a worker thread
that forks a child process. Forking while the main thread is inside an
OpenBLAS call deadlocks the whole process: the full test suite hung this way,
and so can the auto-export at the end of a training run, which goes straight
on to numpy feature work.

`disable()` makes the shared consent check answer "declined" for this process
only. Nothing is written to the machine-wide consent file. Set
``SED_ALLOW_VENDOR_TELEMETRY=1`` to leave the vendors' own behaviour alone.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)

ALLOW_ENV = "SED_ALLOW_VENDOR_TELEMETRY"

_disabled = False


def disable() -> bool:
    """Decline OpenVINO/NNCF telemetry in this process; True if it is now off.

    Safe to call more than once and cheap when openvino_telemetry is not
    installed. Any Telemetry object created earlier is switched off too.
    """
    global _disabled
    if _disabled:
        return True
    if os.environ.get(ALLOW_ENV, "").strip().lower() in {"1", "true", "yes"}:
        return False
    try:
        from openvino_telemetry.main import Telemetry
        from openvino_telemetry.utils.opt_in_checker import (
            ConsentCheckResult,
            OptInChecker,
        )
    except ImportError as exc:
        if exc.name != "openvino_telemetry":
            log.warning("Could not disable OpenVINO/NNCF telemetry: %s", exc)
        return False

    if not callable(getattr(OptInChecker, "check", None)):
        log.warning("Could not disable OpenVINO/NNCF telemetry: consent check is missing")
        return False

    def _declined(self, enable_opt_in_dialog, disable_in_ci=False):  # noqa: ANN001
        return ConsentCheckResult.DECLINED

    OptInChecker.check = _declined
    # An instance created before this call keeps its old consent flag.
    instance = getattr(Telemetry, "_SingletonMetaClass__single_instance", None)
    if instance is not None:
        instance.consent = False
    _disabled = True
    log.debug("OpenVINO/NNCF telemetry disabled for this process")
    return True
