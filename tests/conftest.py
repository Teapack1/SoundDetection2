"""Shared test setup.

`import sed` switches OpenVINO/NNCF usage telemetry off for this process
(see `sed.vendor_telemetry`). It has to happen before any test module runs
`import openvino`: that import loads the model converter, which at once sends
a usage event from a forked child process, and a fork while the main thread
is inside OpenBLAS can deadlock the whole run.
"""

import os

# Typer forces a colour terminal when GITHUB_ACTIONS, FORCE_COLOR or PY_COLORS
# is set, and the ANSI codes then split option names like `--target` in the
# CLI output the tests read. Plain text everywhere, so CI matches a local run.
os.environ.setdefault("_TYPER_FORCE_DISABLE_TERMINAL", "1")

import sed  # noqa: E402, F401
