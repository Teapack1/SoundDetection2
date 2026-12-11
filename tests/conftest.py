"""Shared test setup.

`import sed` switches OpenVINO/NNCF usage telemetry off for this process
(see `sed.vendor_telemetry`). It has to happen before any test module runs
`import openvino`: that import loads the model converter, which at once sends
a usage event from a forked child process, and a fork while the main thread
is inside OpenBLAS can deadlock the whole run.
"""

import sed  # noqa: F401
