"""Checks live_check.py on artificial audio, with a simple stand-in for the model.

    PYTHONPATH=<new code>/src python -B self_test.py

Each "glass" is a pair of fading tones. The stand-in names the glass whose tones
stick out most, so what is tested is the player, the app's loop and the counting.
"""

import numpy as np

import live_check as lc

RATE = 48000
TONES = {"cheers_quiet": (2900, 5300), "cheers_loud": (4100, 7600), "cheers_medium": (3500, 6400)}


def clink(name, rng, moment=0.3, attack_s=0.0):
    t = np.arange(RATE) / RATE - moment
    ring = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in TONES[name])
    rise = np.clip(t / attack_s, 0, 1) if attack_s else 1.0
    return (0.1 * ring * rise * np.exp(-np.maximum(t, 0) / 0.12) * (t >= 0)).astype(np.float32)


def stand_in(runtime, waves):
    w = waves[0]
    spec = np.abs(np.fft.rfft(w * np.hanning(len(w)))) ** 2
    hz = np.fft.rfftfreq(len(w), 1 / RATE)
    floor = np.median(spec[(hz > 2000) & (hz < 9000)]) + 1e-12
    power = {c: min(spec[abs(hz - f) < 40].max() for f in TONES[c]) for c in TONES}
    best = max(power, key=power.get)
    heard = power[best] > 300 * floor
    probs = {c: 0.0 for c in runtime.classes} | ({best: 0.97, "_negative": 0.03} if heard else {"_negative": 1.0})
    return probs, np.array([[probs[c] for c in runtime.classes]])


def clips_of(rng, n, **kw):
    names = list(TONES)
    return [{"id": f"c{i}", "class": names[i % 3], "wave": clink(names[i % 3], rng, **kw), "moment": 0.3}
            for i in range(n)]


def main():
    rng = np.random.default_rng(1)
    bed = (0.002 * rng.standard_normal(120 * RATE)).astype(np.float32)
    player = lc.Player("cheers", "2026-06-11_1442-v01-with-augmented", score=stand_in)

    def play(name, placed, count):
        audio, events = placed
        return {m: count(events, player.play(name, audio, m)["triggers"]) for m in lc.MODES}

    for mode in lc.MODES:
        assert player.play("bed", bed, mode)["triggers"] == []

    sharp = play("sharp", lc.place_clips(bed, clips_of(rng, 15), RATE, 0, rng), lc.count_clips)
    print("sharp clinks", {m: {k: v for k, v in r.items() if k != "outcome"} for m, r in sharp.items()})
    for got in sharp.values():
        assert got["found"] == got["clinks"] == 15 and got["triggers outside clips"] == 0
        assert 0 < got["median delay ms"] < 1200
    assert sharp["continuous"]["extra triggers"] == 0

    # A sound that swells instead of striking.
    soft = play("soft", lc.place_clips(bed, clips_of(rng, 15, attack_s=0.4), RATE, -6, rng), lc.count_clips)
    print("swelling sounds", {m: r["found"] for m, r in soft.items()})
    assert soft["continuous"]["found"] == 15

    # The counter must also notice wrong and false triggers.
    audio, events = lc.place_clips(bed, clips_of(rng, 6), RATE, 0, rng)
    swapped = [e | {"class": "cheers_loud" if e["class"] != "cheers_loud" else "cheers_quiet"} for e in events]
    got = player.play("swapped", audio, "continuous")["triggers"]
    assert lc.count_clips(swapped, got)["wrong glass"] == 6
    assert lc.count_clips(events[:3], got)["triggers outside clips"] == 3
    # Reused scores give the same answer, and a threshold above them silences the app.
    assert player.play("swapped", audio, "continuous")["triggers"] == got
    assert player.play("swapped", audio, "continuous", 0.99)["triggers"] == []

    for gap in (150, 600, 1400):
        pairs = play(f"pairs{gap}", lc.place_pairs(bed, clips_of(rng, 12), RATE, gap, rng), lc.count_pairs)
        print(f"two glasses {gap} ms apart", pairs)
        assert pairs["continuous"]["pairs"] >= 10
    assert pairs["continuous"]["both"] == pairs["continuous"]["pairs"]
    # Joining short clips keeps the level steady and does not set off the detector.
    import tempfile
    from pathlib import Path

    import soundfile as sf
    with tempfile.TemporaryDirectory() as folder:
        for i in range(120):
            sf.write(f"{folder}/n{i}.wav", 0.01 * rng.standard_normal(17640).astype(np.float32), 44100)
        files, _ = lc.unseen_files([Path(folder)], set(), set())
        joined, info = lc.make_bed(files, RATE, 20, rng)
        assert abs(lc.make_bed(files, RATE, 20, rng, dbfs=-64)[1]["rms dbfs"] + 64) < 0.5
    level = [np.sqrt(np.mean(joined[i:i + 2400] ** 2)) for i in range(4800, len(joined) - 4800, 2400)]
    print("joined noise", info, "level spread dB", round(20 * float(np.log10(max(level) / min(level))), 1))
    assert max(level) < 1.6 * min(level)
    onset = player.play("joined", joined, "onset")
    print("onset windows per second on joined noise", round(onset["windows"] / onset["seconds"], 2))

    impacts, _ = lc.place_clips(bed, [c | {"impact": True} for c in clips_of(rng, 4)], RATE, 0, rng), 0
    fired = lc.count_impacts(impacts[1], player.play("impacts", impacts[0], "continuous")["triggers"])
    assert fired["called a glass"] == fired["impacts"] == 4
    assert len(lc.one_per_strike(["20260616T1.1Z_a_ch0.wav", "20260616T1.1Z_a_ch1.wav", "20260616T2.2Z_a.wav", "a_1.wav", "a_2.wav"], rng)) == 4

    # Two modes that find nothing must not pass.
    silent = {"as set": {m: {"clinks": 5, "found": 0} for m in lc.MODES}}
    assert "does not pass" in lc.verdict({"clinks +0 dB": silent}, 0.02, 0.9)[0]
    print("self-test passed")


if __name__ == "__main__":
    main()
