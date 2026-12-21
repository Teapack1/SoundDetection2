"""SED — Sound Event Detection for Interactive Lighting."""

__version__ = "0.1.0"

# OpenVINO/NNCF telemetry forks from a thread and can deadlock the process
# (see sed.vendor_telemetry). Switch it off before any of them is imported.
from sed import vendor_telemetry as _vendor_telemetry

_vendor_telemetry.disable()
