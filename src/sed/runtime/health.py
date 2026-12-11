"""Liveness check for the 24/7 runtime.

The systemd watchdog only helps if it is fed by evidence that detection is
still running. Feeding it unconditionally from the main thread (the old
behaviour) kept a unit "healthy" after the inference thread had died, so an
installation could stop reacting without anyone on site knowing why.

`RuntimeHealth.check()` returns ``None`` while the runtime is alive and a
human-readable reason once it is not. The run loop feeds the watchdog only on
``None`` and otherwise logs the reason and exits non-zero, so systemd restarts
the service.

What "alive" means:

* the inference loop has not given up (``runtime.failed`` is unset) and its
  thread is still running;
* the loop's heartbeat is recent. The loop updates it on every iteration, even
  when onset gating scores nothing in a quiet room, so silence is not a stall;
* the audio stream delivers blocks. A stream that is reconnecting is given
  ``reconnect_grace_s`` to come back: the capture supervisor re-initialises
  PortAudio and finds the device again by name (review F2). If it does not
  return in time the process exits, so systemd restarts it cleanly.
"""

from __future__ import annotations

import time
from collections.abc import Callable

# Defaults sized against the unit's WatchdogSec=15: every failure below is
# reported, and the process exits, well inside one watchdog period.
LOOP_STALL_S = 5.0
AUDIO_STALL_S = 5.0
RECONNECT_GRACE_S = 30.0


class RuntimeHealth:
    def __init__(
        self,
        runtime,
        *,
        loop_stall_s: float = LOOP_STALL_S,
        audio_stall_s: float = AUDIO_STALL_S,
        reconnect_grace_s: float = RECONNECT_GRACE_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.runtime = runtime
        self.loop_stall_s = float(loop_stall_s)
        self.audio_stall_s = float(audio_stall_s)
        self.reconnect_grace_s = float(reconnect_grace_s)
        self._clock = clock
        now = clock()
        self._last_blocks = self._blocks()
        self._last_blocks_change = now
        self._unhealthy_capture_since: float | None = None

    def _blocks(self) -> int:
        capture = getattr(self.runtime, "capture", None)
        stats = getattr(capture, "stats", None) or {}
        return int(stats.get("blocks", 0))

    def check(self) -> str | None:
        """Return why the runtime is not alive, or None when it is."""
        now = self._clock()
        rt = self.runtime

        failed = getattr(rt, "failed", None)
        if failed is not None:
            return f"inference loop gave up: {failed}"

        thread = getattr(rt, "_thread", None)
        if thread is None or not thread.is_alive():
            return "inference thread is not running"

        heartbeat = rt.stats.get("loop_heartbeat")
        if heartbeat is not None and now - float(heartbeat) > self.loop_stall_s:
            return f"inference loop stalled for {now - float(heartbeat):.1f} s"

        capture = getattr(rt, "capture", None)
        state = getattr(capture, "state", "running")
        if state != "running":
            if self._unhealthy_capture_since is None:
                self._unhealthy_capture_since = now
            down_for = now - self._unhealthy_capture_since
            if down_for > self.reconnect_grace_s:
                last_error = getattr(capture, "last_error", "") or "no error recorded"
                return (
                    f"audio input {state} for {down_for:.0f} s ({last_error}); "
                    "exiting so a restart re-opens the device"
                )
            # Within the grace period: the stream is expected to deliver
            # nothing, so do not count it as an audio stall.
            self._last_blocks = self._blocks()
            self._last_blocks_change = now
            return None
        self._unhealthy_capture_since = None

        blocks = self._blocks()
        if blocks != self._last_blocks:
            self._last_blocks = blocks
            self._last_blocks_change = now
        elif now - self._last_blocks_change > self.audio_stall_s:
            return (
                f"audio stream reports running but delivered no audio for "
                f"{now - self._last_blocks_change:.1f} s"
            )
        return None
