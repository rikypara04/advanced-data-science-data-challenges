# 159 Countries, One Atmosphere - seamless hologram-loop soundtrack
# Generates a soft 24-second stereo WAV synchronized with a 720-frame loop at 30 fps.
# Requirements: python -m pip install numpy scipy

import csv
import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile

PROJECT_ROOT = PROJECT_ROOT
DATA_FILE = PROJECT_ROOT / "artwork" / "data" / "all_countries_artwork_2020_2024.csv"
OUTPUT_DIR = PROJECT_ROOT / "artwork" / "audio"
OUTPUT_WAV = OUTPUT_DIR / "one_atmosphere_hologram_loop_24s.wav"

SAMPLE_RATE = 48_000
FPS = 30
FRAMES = 720
DURATION = FRAMES / FPS


def read_data(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def midi_frequency(note):
    return 440.0 * 2.0 ** ((note - 69.0) / 12.0)


def loop_frequency(note):
    """Quantize frequency to an integer number of cycles in 24 seconds."""
    target = midi_frequency(note)
    return round(target * DURATION) / DURATION


def circular_distance(phase, centre):
    delta = np.abs(phase - centre)
    return np.minimum(delta, 1.0 - delta)


def circular_pulse(phase, centre, width):
    distance = circular_distance(phase, centre)
    return np.exp(-0.5 * (distance / width) ** 2).astype(np.float32)


def oscillator(time, note, phase=0.0):
    frequency = loop_frequency(note)
    fundamental = np.sin(2 * np.pi * frequency * time + phase)
    second = 0.18 * np.sin(2 * np.pi * 2 * frequency * time + phase * 0.7)
    third = 0.06 * np.sin(2 * np.pi * 3 * frequency * time + phase * 1.3)
    return (fundamental + second + third).astype(np.float32)


def add_stereo(audio, signal, amplitude, pan):
    left = math.sqrt((1.0 - pan) * 0.5)
    right = math.sqrt((1.0 + pan) * 0.5)
    audio[:, 0] += signal * amplitude * left
    audio[:, 1] += signal * amplitude * right


rows = read_data(DATA_FILE)
annual = np.array([float(row["AnnualCO2Mean"]) for row in rows], dtype=np.float64)
per_capita = np.array([float(row["CO2PerCapitaMean"]) for row in rows], dtype=np.float64)
cumulative = np.array([float(row["CumulativeCO2End"]) for row in rows], dtype=np.float64)

# Aggregate dataset properties gently shape the arrangement.
emission_concentration = float(np.sum(np.sort(annual)[-15:]) / np.sum(annual))
mean_per_capita = float(np.mean(per_capita))
legacy_spread = float(np.std(np.log1p(cumulative)) / np.mean(np.log1p(cumulative)))

sample_count = round(DURATION * SAMPLE_RATE)
time = np.arange(sample_count, dtype=np.float32) / SAMPLE_RATE
phase = (time / DURATION) % 1.0
audio = np.zeros((sample_count, 2), dtype=np.float32)

# D minor add9, voiced widely to avoid harsh beating.
pad_notes = [38, 45, 50, 53, 57, 64]
pad_levels = [0.050, 0.044, 0.040, 0.034, 0.030, 0.023]
slow_breath = 0.82 + 0.18 * np.cos(2 * np.pi * phase - np.pi / 2)

for index, (note, level) in enumerate(zip(pad_notes, pad_levels)):
    signal = oscillator(time, note, phase=index * 0.53)
    add_stereo(audio, signal * slow_breath, level, -0.42 + index * 0.17)

# Four soft circular arpeggio gestures. Circular envelopes make frame 1 and 720 join cleanly.
arpeggio = [(57, 0.06), (62, 0.30), (65, 0.54), (69, 0.78)]
brightness = 0.026 + 0.018 * min(1.0, mean_per_capita / 8.0)
for index, (note, centre) in enumerate(arpeggio):
    pulse = circular_pulse(phase, centre, 0.055)
    shimmer = oscillator(time, note, phase=0.4 + index * 0.6)
    add_stereo(audio, shimmer * pulse, brightness, -0.35 + index * 0.23)

# A low cello-like layer grows subtly with concentration among the largest emitters.
low_motion = 0.72 + 0.28 * np.sin(2 * np.pi * phase) ** 2
cello = oscillator(time, 38, phase=1.1) + 0.35 * oscillator(time, 45, phase=0.2)
add_stereo(audio, cello * low_motion, 0.020 + 0.025 * emission_concentration, -0.12)

# A restrained upper halo reflects historical spread without becoming piercing.
halo_note = 74
halo = oscillator(time, halo_note, phase=2.0)
halo_env = 0.5 + 0.5 * np.cos(4 * np.pi * phase + np.pi)
add_stereo(audio, halo * halo_env, 0.008 + 0.010 * min(1.0, legacy_spread), 0.30)

# Seam-safe master processing.
audio -= np.mean(audio, axis=0, keepdims=True)
audio = np.tanh(audio * 1.18)
peak = float(np.max(np.abs(audio)))
if peak > 0:
    audio *= 0.82 / peak

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
wavfile.write(OUTPUT_WAV, SAMPLE_RATE, (audio * 32767).astype(np.int16))

print(f"Created: {OUTPUT_WAV}")
print(f"Duration: {DURATION:.3f} seconds ({FRAMES} frames at {FPS} fps)")
print(f"Countries represented: {len(rows)}")
print(f"Sample rate: {SAMPLE_RATE} Hz stereo")
