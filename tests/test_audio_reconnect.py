"""Review F2: recover from a USB re-plug without restarting the process."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from sed.audio import capture as capture_mod
from sed.audio.capture import AudioCapture, RingBuffer, stable_device_name
from sed.runtime.infer import RealtimeInference


class PortAudioError(Exception):
    pass


class FakeSoundDevice:
    """A PortAudio stand-in whose device table only changes on re-initialise.

    Like the real library, the table is read when PortAudio is initialised:
    after a re-plug the interface appears under a new index (and a new ALSA
    card number) only once `_terminate()` + `_initialize()` have run.
    """

    PortAudioError = PortAudioError

    def __init__(self):
        self.plugged = True
        self._card = 1          # what the hardware would report on a rescan
        self.initialisations = 0
        self.streams: list[FakeStream] = []
        self.default = SimpleNamespace(device=[0, 0])
        self._scan()

    def _scan(self):
        devices = [{"name": "HDA Intel PCH: ALC (hw:0,0)", "max_input_channels": 2,
                    "default_samplerate": 48000.0, "hostapi": 0}]
        if self._card == 2:
            devices.append({"name": "HDMI 0 (hw:1,3)", "max_input_channels": 0,
                            "default_samplerate": 48000.0, "hostapi": 0})
        if self.plugged:
            devices.append({"name": f"UMC404HD 192k: USB Audio (hw:{self._card},0)",
                            "max_input_channels": 4, "default_samplerate": 48000.0,
                            "hostapi": 0, "card": self._card})
        self._devices = devices

    # -- sounddevice API used by capture.py --
    def query_devices(self, index=None):
        return self._devices if index is None else self._devices[index]

    def query_hostapis(self):
        return [{"name": "ALSA"}]

    def _terminate(self):
        pass

    def _initialize(self):
        self.initialisations += 1
        self._scan()

    def InputStream(self, *, device, channels, samplerate, blocksize, dtype, callback):
        dev = self._devices[device] if 0 <= device < len(self._devices) else None
        # A stale index (from before a re-plug) no longer reaches the card.
        if dev is None or dev.get("card") != self._card or not self.plugged:
            raise PortAudioError(f"device {device} unavailable")
        stream = FakeStream(self, channels, blocksize, callback)
        self.streams.append(stream)
        return stream

    # -- test controls --
    def unplug(self):
        self.plugged = False        # callbacks stop; the stream stays "active"

    def replug(self, card: int):
        self._card = card
        self.plugged = True


class FakeStream:
    def __init__(self, sd: FakeSoundDevice, channels: int, blocksize: int, callback):
        self.sd = sd
        self.channels = channels
        self.blocksize = blocksize
        self.callback = callback
        self.active = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.active = True
        self._thread.start()

    def _run(self):
        block = np.zeros((self.blocksize, self.channels), dtype=np.float32)
        while not self._stop.is_set():
            if self.sd.plugged:
                self.callback(block, self.blocksize, None, None)
            time.sleep(0.005)

    def stop(self):
        self._stop.set()

    def close(self):
        self._stop.set()
        self.active = False


def _wait(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def fake_sd(monkeypatch):
    sd = FakeSoundDevice()
    monkeypatch.setattr(capture_mod, "_sd", lambda: sd)
    return sd


def test_stable_device_name_drops_the_alsa_card_number():
    assert stable_device_name("UMC404HD 192k: USB Audio (hw:1,0)") == "UMC404HD 192k: USB Audio"
    assert stable_device_name("pulse") == "pulse"


@pytest.mark.parametrize("spec", [1, "1", "UMC404HD"])
def test_capture_finds_the_interface_again_under_a_new_index(fake_sd, spec):
    cap = AudioCapture(
        sample_rate=48000, channels=4, device=spec, blocksize=64,
        stall_s=0.2, max_backoff_s=0.05,
    )
    assert cap.device == 1
    cap.start(wait_s=2.0)
    try:
        assert _wait(lambda: cap.stats["blocks"] > 5)

        fake_sd.unplug()
        assert _wait(lambda: cap.state != "running")
        assert "no audio blocks" in cap.last_error or "unavailable" in cap.last_error

        # Re-plugged on another card: the old index 1 now names an HDMI
        # output, and the interface is index 2 once PortAudio rescans.
        fake_sd.replug(card=2)
        assert _wait(lambda: cap.state == "running" and cap.stats["reconnects"] == 1)
        blocks = cap.stats["blocks"]
        assert _wait(lambda: cap.stats["blocks"] > blocks + 5)

        assert cap.device == 2
        assert cap.stats["reinits"] >= 1
        assert fake_sd.initialisations >= 1
        assert cap.ring.discontinuity_idx is not None
    finally:
        cap.stop()


def test_reinit_can_be_turned_off(fake_sd):
    cap = AudioCapture(sample_rate=48000, channels=4, device=1, blocksize=64,
                       reinit_on_error=False)
    cap._refresh_device()
    assert fake_sd.initialisations == 0
    assert cap.device == 1


class _Recorder:
    def __init__(self, events=()):
        self.resets = 0
        self.events = list(events)
        self.output_index = 0

    def reset(self):
        self.resets += 1

    # resampler
    def process(self, sig):
        return np.asarray(sig, dtype=np.float32)

    # detector
    def process_block(self, sig, _output_index):
        out, self.events = self.events, []
        return out


def _onset_runtime(detector: _Recorder, resampler: _Recorder) -> RealtimeInference:
    from sed.audio.onset import OnsetMerger

    rt = RealtimeInference.__new__(RealtimeInference)
    rt.record_sample_rate = 48000
    rt.feature_sample_rate = 48000
    rt.active_channels = [0]
    rt._onset_detectors = [detector]
    rt._onset_resamplers = [resampler]
    rt._onset_merger = OnsetMerger(10)
    rt._onset_lock = threading.Lock()
    rt._pending_onsets = __import__("collections").deque([5, 6])
    rt._onset_base_idx = 0
    rt._onset_gap_seen = None
    rt.stats = {}
    rt._update_mic_onset_status = lambda *_a, **_k: None
    rt.capture = SimpleNamespace(ring=RingBuffer(48000, channels=1))
    return rt


def test_onset_state_restarts_at_a_dropout_and_keeps_the_ring_timebase():
    detector = _Recorder(events=[SimpleNamespace(sample_idx=10)])
    resampler = _Recorder()
    rt = _onset_runtime(detector, resampler)
    rt.capture.ring.write(np.zeros((1000, 1), dtype=np.float32))
    rt.capture.ring.mark_discontinuity()

    rt._on_audio_block(np.zeros((64, 1), dtype=np.float32), 1064)

    assert detector.resets == 1
    assert resampler.resets == 1
    assert rt.stats["audio_dropouts"] == 1
    # Old onsets (5, 6) were dropped; the new one sits after the join.
    assert list(rt._pending_onsets) == [1000 + 10]

    # The same join is not reset twice.
    detector.events = [SimpleNamespace(sample_idx=40)]
    rt._on_audio_block(np.zeros((64, 1), dtype=np.float32), 1128)
    assert detector.resets == 1
    assert list(rt._pending_onsets) == [1010, 1040]


def test_no_reset_without_a_dropout():
    detector = _Recorder(events=[SimpleNamespace(sample_idx=10)])
    rt = _onset_runtime(detector, _Recorder())

    rt._on_audio_block(np.zeros((64, 1), dtype=np.float32), 64)

    assert detector.resets == 0
    assert list(rt._pending_onsets) == [5, 6, 10]
