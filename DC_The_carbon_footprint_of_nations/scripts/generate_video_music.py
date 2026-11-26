# 159 Countries, One Atmosphere - final harmonious soundtrack
# Generates a synchronized stereo WAV directly from all_countries_artwork_2020_2024.csv.
# No external sound libraries are required beyond numpy/scipy.

import csv
import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile

PROJECT_ROOT = PROJECT_ROOT
DATA_FILE = PROJECT_ROOT / "artwork" / "data" / "all_countries_artwork_2020_2024.csv"
OUTPUT_DIR = PROJECT_ROOT / "artwork" / "audio"
OUTPUT_WAV = OUTPUT_DIR / "one_atmosphere_explanatory.wav"
EVENTS_CSV = OUTPUT_DIR / "carbon_atmosphere_final_music_events.csv"

SAMPLE_RATE = 48_000
VIDEO_FRAMES = 5_836
VIDEO_FPS = 30
DURATION = VIDEO_FRAMES / VIDEO_FPS
FINAL_SECONDS = 12.0


def read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def frequency(midi_note):
    return 440.0 * 2.0 ** ((midi_note - 69.0) / 12.0)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def envelope(length, attack, release):
    env = np.ones(length, dtype=np.float32)
    attack_n = min(length, max(1, int(attack * SAMPLE_RATE)))
    release_n = min(length, max(1, int(release * SAMPLE_RATE)))
    env[:attack_n] = smoothstep(np.linspace(0, 1, attack_n, dtype=np.float32))
    env[-release_n:] *= smoothstep(np.linspace(1, 0, release_n, dtype=np.float32))
    return env


def add_tone(audio, start, duration, midi_note, amplitude, pan=0.0,
             attack=0.10, release=0.50, kind="harp"):
    start_i = max(0, int(start * SAMPLE_RATE))
    end_i = min(len(audio), start_i + int(duration * SAMPLE_RATE))
    length = end_i - start_i
    if length <= 8:
        return

    t = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    f = frequency(midi_note)

    if kind == "strings":
        # Warm detuned string pad with slow movement.
        signal = (
            np.sin(2 * np.pi * f * t) * 0.62
            + np.sin(2 * np.pi * f * 1.0035 * t + 0.5) * 0.22
            + np.sin(2 * np.pi * f * 0.997 * t + 1.2) * 0.16
        )
        signal += 0.18 * np.sin(2 * np.pi * 2 * f * t)
        env = envelope(length, attack, release)
    elif kind == "cello":
        signal = (
            np.sin(2 * np.pi * f * t) * 0.72
            + np.sin(2 * np.pi * 2 * f * t) * 0.20
            + np.sin(2 * np.pi * 3 * f * t) * 0.08
        )
        env = envelope(length, attack, release)
    else:
        # Rounded harp/celesta sound without the hard piano transient.
        signal = (
            np.sin(2 * np.pi * f * t) * 0.72
            + np.sin(2 * np.pi * 2 * f * t) * 0.20
            + np.sin(2 * np.pi * 3 * f * t) * 0.08
        )
        decay = np.exp(-2.6 * t / max(duration, 0.2)).astype(np.float32)
        env = envelope(length, attack, release) * decay

    signal = (signal * env * amplitude).astype(np.float32)
    left = math.sqrt((1.0 - pan) * 0.5)
    right = math.sqrt((1.0 + pan) * 0.5)
    audio[start_i:end_i, 0] += signal * left
    audio[start_i:end_i, 1] += signal * right


def add_chord(audio, start, duration, notes, amplitude, pan=0.0,
              attack=1.5, release=2.0, kind="strings"):
    weight = amplitude / math.sqrt(len(notes))
    for index, note in enumerate(notes):
        local_pan = np.clip(pan + (index - (len(notes) - 1) / 2) * 0.10, -0.8, 0.8)
        add_tone(audio, start, duration, note, weight, float(local_pan),
                 attack, release, kind)


def nearest(value, candidates):
    return min(candidates, key=lambda candidate: abs(candidate - value))


def rescale(value, minimum, maximum, low, high, transform=lambda x: x):
    value, minimum, maximum = transform(value), transform(minimum), transform(maximum)
    if maximum == minimum:
        return (low + high) / 2
    return low + (value - minimum) / (maximum - minimum) * (high - low)


rows = read_rows(DATA_FILE)
annual = [float(row["AnnualCO2Mean"]) for row in rows]
per_capita = [float(row["CO2PerCapitaMean"]) for row in rows]
cumulative = [float(row["CumulativeCO2End"]) for row in rows]
population = [float(row["PopulationMean"]) for row in rows]

# D minor pentatonic. It preserves a reflective minor colour without semitone clashes.
scale_notes = [note for note in range(48, 85) if note % 12 in {0, 2, 5, 7, 9}]
progression = [
    (50, 57, 62, 65),  # Dm(add9)
    (46, 53, 57, 62),  # Bbmaj7(add6)
    (53, 60, 65, 69),  # F(add9)
    (48, 55, 62, 67),  # Csus2(add5)
]

samples = math.ceil(DURATION * SAMPLE_RATE)
audio = np.zeros((samples, 2), dtype=np.float32)

# Four broad harmonic regions, crossfaded through long overlapping pads.
region_starts = [0.0, 48.0, 96.0, 144.0]
region_ends = [54.0, 102.0, 150.0, DURATION]
for region, (start, end, chord) in enumerate(zip(region_starts, region_ends, progression)):
    add_chord(audio, start, end - start, chord, 0.095 + region * 0.012,
              pan=(-0.10 + region * 0.07), attack=3.0, release=4.5, kind="strings")
    add_tone(audio, start, end - start, chord[0] - 12, 0.040 + region * 0.008,
             pan=-0.20, attack=3.5, release=4.5, kind="cello")

# Gentle opening, with no piano strike at frame 1.
for delay, pitch, amp, pan in [
    (1.20, 50, 0.050, -0.30),
    (1.85, 57, 0.044, 0.25),
    (2.50, 62, 0.040, -0.12),
    (3.15, 65, 0.036, 0.32),
]:
    add_tone(audio, delay, 2.8, pitch, amp, pan, 0.18, 1.20, "harp")

music_events = []
previous_pitch = 62
for index, row in enumerate(rows, 1):
    start = float(row["StartSecond"])
    stop = float(row["StopSeconds"])
    a = float(row["AnnualCO2Mean"])
    pc = float(row["CO2PerCapitaMean"])
    cum = float(row["CumulativeCO2End"])
    pop = float(row["PopulationMean"])

    intensity = rescale(a, min(annual), max(annual), 0.016, 0.070, math.log1p)
    target = rescale(pc, min(per_capita), max(per_capita), 57, 78, math.sqrt)
    pitch = nearest(target, scale_notes)
    while pitch - previous_pitch > 7:
        pitch -= 12
    while previous_pitch - pitch > 7:
        pitch += 12
    pitch = nearest(pitch, scale_notes)
    previous_pitch = pitch

    legacy = rescale(cum, min(cumulative), max(cumulative), 0.0, 1.0, math.log1p)
    density = rescale(pop, min(population), max(population), 0.0, 1.0, math.log1p)
    pan = -0.48 + 0.96 * ((index - 1) / max(1, len(rows) - 1))

    # The country event is a soft overlapping harp/celesta tone.
    duration = max(0.72, min(2.10, stop * 1.60))
    add_tone(audio, start, duration, pitch, intensity, pan, 0.10, 0.85, "harp")

    # Population adds a quiet upper echo only when it contributes musically.
    if density > 0.58:
        echo_pitch = nearest(pitch + 7, scale_notes)
        add_tone(audio, start + min(0.38, stop * 0.32), duration * 0.72,
                 echo_pitch, intensity * 0.34, -pan * 0.65,
                 0.16, 0.90, "harp")

    # Historical legacy subtly strengthens a consonant lower voice.
    if legacy > 0.38:
        lower_pitch = nearest(pitch - 12, scale_notes)
        add_tone(audio, start, max(1.8, stop * 2.0), lower_pitch,
                 0.010 + legacy * 0.020, pan * 0.35,
                 0.70, 1.20, "cello")

    music_events.append({
        "VisitOrder": index,
        "Country": row["country"],
        "StartSecond": round(start, 3),
        "StopSeconds": round(stop, 3),
        "Pitch": pitch,
        "Amplitude": round(intensity, 5),
        "Legacy": round(legacy, 4),
        "Pan": round(pan, 4),
    })

# Final rotation: a sustained resolved D-minor add9 chord and a slow arpeggio.
final_start = max(float(row["EndSecond"]) for row in rows)
add_chord(audio, final_start, FINAL_SECONDS, (38, 45, 50, 53, 57, 64),
          0.16, pan=0.0, attack=2.1, release=3.8, kind="strings")
add_tone(audio, final_start, FINAL_SECONDS, 38, 0.055, -0.18,
         2.2, 3.8, "cello")
for delay, pitch, pan in [(0.0, 50, -0.35), (1.1, 57, 0.30),
                          (2.2, 62, -0.10), (3.3, 65, 0.24),
                          (4.8, 69, 0.0)]:
    add_tone(audio, final_start + delay, min(5.2, DURATION - final_start - delay),
             pitch, 0.045, pan, 0.20, 2.2, "harp")

# Very gentle master bus: remove DC, fade edges, soft-limit, normalize to -1 dBFS.
audio -= np.mean(audio, axis=0, keepdims=True)
master_fade = envelope(len(audio), 0.8, 1.8)[:, None]
audio *= master_fade
audio = np.tanh(audio * 1.15)
peak = float(np.max(np.abs(audio)))
if peak > 0:
    audio *= 0.891 / peak

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
wavfile.write(OUTPUT_WAV, SAMPLE_RATE, (audio * 32767).astype(np.int16))
with EVENTS_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=music_events[0].keys())
    writer.writeheader()
    writer.writerows(music_events)

print(f"Created WAV: {OUTPUT_WAV}")
print(f"Created event map: {EVENTS_CSV}")
print(f"Duration: {DURATION:.3f} seconds")
print(f"Sample rate: {SAMPLE_RATE} Hz stereo")
