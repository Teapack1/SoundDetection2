"""ArtNet output for trigger-driven lighting.

Uses `stupidArtnet` (MIT, threaded 30 Hz keep-alive). On each TriggerEvent we
put the class's `[targets]` value on its channel. A value is a code the
lighting controller maps to a scene (e.g. 85/170/255 for three glass types on
one channel), so by default it is sent as a step: the exact value for
`[artnet] hold_ms`, then 0 (review F12). A per-class `artnet_mode = "fade"`
keeps the old fade-in/hold/fade-out ramp. A background thread ticks at the
configured FPS and writes the channel buffer.
"""

from __future__ import annotations

import ipaddress
import logging
import threading
import time
from dataclasses import dataclass

from stupidArtnet import StupidArtnet

from sed.config import Config

log = logging.getLogger(__name__)


def _validate_unicast_target(ip: str) -> None:
    """Reject anything that isn't a specific unicast IPv4 target.

    Broadcasting onto a shared/venue network is treated as a misconfiguration,
    not a feature, so broadcast addresses are refused outright. This runs only
    when ArtNet is actually enabled and the controller is built, so it never
    blocks `--no-artnet` test runs or detection-only operation.
    """
    if not ip:
        raise ValueError(
            "artnet.target_ip is not set. Set it to the ArtNet receiver's "
            "specific unicast IP (e.g. the MADRIX PC at 192.168.50.40) before "
            "enabling ArtNet. Broadcasting is disabled by design."
        )
    try:
        addr = ipaddress.IPv4Address(ip)
    except ValueError as exc:
        raise ValueError(
            f"artnet.target_ip {ip!r} is not a valid IPv4 address."
        ) from exc
    if ip == "255.255.255.255" or ip.split(".")[-1] == "255":
        raise ValueError(
            f"artnet.target_ip {ip!r} is a broadcast address. Broadcasting is "
            "disabled by design; set the receiver's specific unicast IP."
        )
    if addr.is_multicast or addr.is_unspecified:
        raise ValueError(
            f"artnet.target_ip {ip!r} must be a specific unicast address."
        )


@dataclass
class Cue:
    """One running effect on the universe."""
    channel: int                                 # 1-indexed DMX channel
    start_ts: float
    peak: int = 255                              # 0-255, the class's code
    mode: str = "step"                           # "step" | "fade"
    hold_ms: int = 600
    fade_in_ms: int = 80
    fade_out_ms: int = 1000

    def value(self, now: float) -> int:
        elapsed_ms = (now - self.start_ts) * 1000
        if elapsed_ms < 0:
            return 0
        if self.mode != "fade":
            return self.peak if elapsed_ms < self.hold_ms else 0
        if elapsed_ms < self.fade_in_ms:
            return int(self.peak * elapsed_ms / max(1, self.fade_in_ms))
        elapsed_ms -= self.fade_in_ms
        if elapsed_ms < self.hold_ms:
            return self.peak
        elapsed_ms -= self.hold_ms
        if elapsed_ms < self.fade_out_ms:
            return int(self.peak * (1.0 - elapsed_ms / max(1, self.fade_out_ms)))
        return 0

    def is_done(self, now: float) -> bool:
        total = self.hold_ms
        if self.mode == "fade":
            total += self.fade_in_ms + self.fade_out_ms
        return (now - self.start_ts) * 1000 >= total


def channel_values(cues: list[Cue], now: float) -> dict[int, int]:
    """DMX value per channel for one frame. One cue runs per channel."""
    values: dict[int, int] = {}
    for c in cues:
        values[c.channel] = max(values.get(c.channel, 0), c.value(now))
    return values


class ArtnetController:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        target_ip = cfg.artnet.target_ip.strip()
        _validate_unicast_target(target_ip)
        self.universe = StupidArtnet(
            target_ip=target_ip,
            universe=cfg.artnet.universe,
            packet_size=512,
            fps=cfg.artnet.fps,
            broadcast=False,
        )
        self.universe.start()
        self._cues: list[Cue] = []
        self._buf = bytearray(512)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._tick = threading.Thread(target=self._loop, daemon=True)
        self._tick.start()
        log.info(
            "ArtNet → %s universe %d @ %d fps",
            cfg.artnet.target_ip, cfg.artnet.universe, cfg.artnet.fps,
        )

    def fire(self, channel: int, peak: int = 255, *, mode: str = "step") -> None:
        """Start a cue. It replaces any cue still running on its channel, so
        two classes sharing a channel never mix their codes."""
        cue = Cue(
            channel=channel,
            start_ts=time.monotonic(),
            peak=peak,
            mode=mode,
            hold_ms=int(self.cfg.artnet.hold_ms),
        )
        with self._lock:
            self._cues = [c for c in self._cues if c.channel != channel]
            self._cues.append(cue)

    def fire_class(self, class_name: str) -> bool:
        """Fire the `[targets]` cue for a triggered class; False if it has none."""
        target = self.cfg.targets.get(class_name)
        if target is None or not target.enabled:
            return False
        self.fire(int(target.channel), peak=int(target.value), mode=target.artnet_mode)
        return True

    def stop(self) -> None:
        self._stop.set()
        self._tick.join(timeout=1.0)
        try:
            self.universe.stop()
            self.universe.close()
        except Exception:  # noqa: BLE001
            pass

    def _loop(self) -> None:
        period = 1.0 / max(1, self.cfg.artnet.fps)
        while not self._stop.is_set():
            now = time.monotonic()
            with self._lock:
                self._cues = [c for c in self._cues if not c.is_done(now)]
                values = channel_values(self._cues, now)
                for i in range(512):
                    self._buf[i] = values.get(i + 1, 0)
                self.universe.set(bytes(self._buf))
            time.sleep(period)


def trigger_to_target(cfg: Config, class_name: str) -> tuple[int, int] | None:
    """Look up the DMX (channel, value) for a triggered class.

    Returns None if the class isn't in [targets] or is disabled. The value is
    the code sent on the channel (a step by default, see `Cue`) — defaults to
    255 but can be set per-class to use one channel for multiple classes
    (see TargetCfg docstring)."""
    target = cfg.targets.get(class_name)
    if target is None or not target.enabled:
        return None
    return int(target.channel), int(target.value)
