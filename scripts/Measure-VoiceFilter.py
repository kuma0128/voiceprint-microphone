"""Measure probe WAVs, including delayed source projection during overlap.

Requires numpy. All reported gains are amplitude ratios in dB;
source preference compares the two least-squares coefficients, not RMS alone.
"""
import argparse
import json
from pathlib import Path
import wave

import numpy as np


def read_wav(path):
    with wave.open(str(path)) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float) / 32768, w.getframerate()


def rms(x):
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def db(ratio):
    return float(20 * np.log10(max(abs(ratio), 1e-9)))


def correlate_valid(signal, reference):
    size = 1 << (len(signal) + len(reference) - 2).bit_length()
    convolution = np.fft.irfft(np.fft.rfft(signal, size) * np.fft.rfft(reference[::-1], size), size)
    return convolution[len(reference) - 1:len(signal)]


def projection(output, target, other, sr):
    # Guard both ends so all lag candidates see exactly the same source samples.
    # STFT stages can delay/flip polarity. Select one common lag by total
    # explained energy; independently aligning speakers could inflate separation.
    margin = int(sr * 0.1)
    t, i = target[margin:-margin], other[margin:-margin]
    gram = np.array([[t @ t, t @ i], [t @ i, i @ i]])
    inv = np.linalg.pinv(gram)
    correlations = np.stack([correlate_valid(output, t), correlate_valid(output, i)])
    coefficients = inv @ correlations
    best = int(np.argmax(np.sum(correlations * coefficients, axis=0)))
    tc, ic = coefficients[:, best]
    aligned = output[best:best + len(t)]
    residual = aligned - tc * t - ic * i
    return {"target_gain_db": db(tc), "impostor_gain_db": db(ic),
            "target_preference_db": db(abs(tc) / max(abs(ic), 1e-9)),
            "lag_ms": (best - margin) * 1000 / sr,
            "unexplained_rms": rms(residual)}


def measure(directory):
    rows = []
    for name in ["target_only", "impostor_only", "turns", "overlap"]:
        info = json.loads((directory / f"{name}.json").read_text())
        output, sr = read_wav(directory / f"{name}_output.wav")
        target, _ = read_wav(directory / f"{name}_target.wav")
        other, _ = read_wav(directory / f"{name}_impostor.wav")
        for seg in info["segments"]:
            if seg["label"] == "gap":
                continue
            start, end = seg["start"], min(seg["end"], len(output))
            # Report whole turns AND steady speech, exposing onset leakage.
            for region, a, b in [("whole", start, end), ("steady", start + 2 * sr, end - sr // 4)]:
                if b <= a:
                    continue
                y, t, i = output[a:b], target[a:b], other[a:b]
                row = {"scenario": name, "speaker": seg["label"], "start_s": start / sr,
                       "region": region, "output_gain_db": db(rms(y) / max(rms(t + i), 1e-9))}
                row.update(projection(y, t, i, sr))
                rows.append(row)
                print(f"{name:14} {seg['label']:8} {start/sr:5.1f}s {region:6} "
                      f"level={row['output_gain_db']:+6.1f} dB "
                      f"target={row['target_gain_db']:+6.1f} other={row['impostor_gain_db']:+6.1f} "
                      f"preference={row['target_preference_db']:+6.1f} dB lag={row['lag_ms']:+5.1f}ms")
        print(f"  transitions: {info['transitions']}; samples {info['input_samples']} -> {info['output_samples']}")
    (directory / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true", help="fail if sustained filtering regresses")
    parser.add_argument("--expect-overlap", choices=["separate", "continuous"], default="separate")
    args = parser.parse_args()
    rows = measure(args.directory)
    if args.check:
        failures = []
        for row in rows:
            if row["region"] != "steady":
                continue
            if row["speaker"] == "target" and row["target_gain_db"] < -9:
                failures.append(f"owner suppressed: {row}")
            if row["speaker"] == "impostor" and row["output_gain_db"] > -20:
                failures.append(f"other speaker leaked: {row}")
            if row["speaker"] == "mixture":
                if args.expect_overlap == "separate" and (row["target_preference_db"] < 6 or row["target_gain_db"] < -12):
                    failures.append(f"overlap not separated: {row}")
                if args.expect_overlap == "continuous" and row["target_gain_db"] < -9:
                    failures.append(f"owner suppressed during overlap: {row}")
        if failures:
            raise SystemExit("\n".join(failures))
