"""
SlapMac v2 — Axis Kit + Velocity Layers
────────────────────────────────────────
Turns your iPhone into a 3-axis drum instrument via Phyphox.

HOW IT WORKS:
  The dominant axis of the acceleration spike determines WHICH drum plays:
    Z (up/down slap)      → Kick
    X (left/right swipe)  → Snare
    Y (forward/back jab)  → Hi-hat

  The spike magnitude determines HOW HARD it hits:
    soft   → quiet, light hit
    medium → normal hit
    hard   → loud, punchy hit

SAMPLE SETUP:
  Drop your wav files in a folder called "samples/" next to this script:

    samples/
      kick.wav        ← required
      snare.wav       ← required
      hihat.wav       ← required

  The script auto-derives soft/hard variants from these using librosa.
  If you later get real multi-velocity samples, just drop them in:
    samples/kick_soft.wav, kick_hard.wav, snare_soft.wav ... etc.
  The loader will prefer real files over derived ones automatically.

REQUIREMENTS:
  pip install requests pygame numpy librosa soundfile

USAGE:
  1. Open Phyphox → "Acceleration (without g)" → ▶ play
  2. ⋮ menu → Allow remote access → note the URL
  3. Set PHYPHOX_URL below
  4. Run: python slapmac_v2.py
"""

import os
import sys
import time
import math
import requests
import numpy as np
import pygame
import librosa
import soundfile as sf
from dotenv import load_dotenv
load_dotenv()
# ═══════════════════════════════════════════════════════════
# CONFIG — tweak these to dial in your setup
# ═══════════════════════════════════════════════════════════

PHYPHOX_URL    = os.getenv("PHYPHOX_URL") # ← your iPhone's Phyphox URL

POLL_INTERVAL  = 0.025   # seconds between polls (25ms ≈ 40Hz)
COOLDOWN       = 0.30    # seconds before another hit can fire
SAMPLE_RATE    = 44100

# ── Axis thresholds ──────────────────────────────────────
# A hit fires when the spike on ANY axis crosses this value.
# The axis with the HIGHEST spike wins (dominant axis detection).
AXIS_THRESHOLD = 6.0     # m/s² — lower = more sensitive

# ── Velocity layer boundaries (m/s² spike magnitude) ─────
# Below SOFT_MAX          → soft layer
# SOFT_MAX to HARD_MIN    → medium layer
# Above HARD_MIN          → hard layer
SOFT_MAX  = 10.0
HARD_MIN  = 20.0

# ── Sample folder ────────────────────────────────────────
SAMPLES_DIR = "samples"

# ═══════════════════════════════════════════════════════════
# SAMPLE LOADER
# Loads base samples and derives soft/hard variants if real
# files aren't present. Swap real files in at any time.
# ═══════════════════════════════════════════════════════════

def derive_variant(base_path, volume_scale, trim_ratio=1.0):
    """
    Derives a velocity variant from a base wav file.
    volume_scale: 0.0–1.0 multiplier
    trim_ratio:   1.0 = full length, 0.5 = cut to half (for soft = shorter decay)
    Returns pygame.mixer.Sound
    """
    y, sr = librosa.load(base_path, sr=SAMPLE_RATE, mono=False)

    # If mono, duplicate to stereo
    if y.ndim == 1:
        y = np.stack([y, y], axis=0)

    # Trim length
    if trim_ratio < 1.0:
        trim_len = int(y.shape[1] * trim_ratio)
        y = y[:, :trim_len]
        # Fade out tail to avoid clicks
        fade = np.linspace(1.0, 0.0, min(512, trim_len))
        y[:, -len(fade):] *= fade

    # Apply volume scale
    y = y * volume_scale
    y = np.clip(y, -1.0, 1.0)

    # Convert to int16 stereo for pygame
    audio = (y.T * 32767).astype(np.int16)
    audio = np.ascontiguousarray(audio)
    return pygame.sndarray.make_sound(audio)


def load_sound_or_derive(path):
    """Load a wav as pygame Sound if it exists, else return None."""
    if os.path.exists(path):
        return pygame.mixer.Sound(path)
    return None


def load_kit():
    """
    Loads the full drum kit with velocity layers.

    Returns a dict:
      {
        "kick":  {"soft": Sound, "medium": Sound, "hard": Sound},
        "snare": {"soft": Sound, "medium": Sound, "hard": Sound},
        "hihat": {"soft": Sound, "medium": Sound, "hard": Sound},
      }

    Priority per slot:
      1. Real file (e.g. samples/kick_soft.wav)
      2. Derived from base (e.g. samples/kick.wav)
      3. Derived from another variant
    """
    instruments = ["kick", "snare", "hihat"]
    layers = {
        "soft":   {"volume": 0.45, "trim": 0.65},
        "medium": {"volume": 0.80, "trim": 1.00},
        "hard":   {"volume": 1.00, "trim": 1.00},
    }

    kit = {}
    missing_base = []

    for inst in instruments:
        base_path = os.path.join(SAMPLES_DIR, f"{inst}.wav")

        if not os.path.exists(base_path):
            missing_base.append(inst)
            continue

        kit[inst] = {}
        print(f"  Loading {inst}...")

        for layer, params in layers.items():
            # Check if a real file exists for this layer
            real_path = os.path.join(SAMPLES_DIR, f"{inst}_{layer}.wav")
            sound = load_sound_or_derive(real_path)

            if sound:
                kit[inst][layer] = sound
                print(f"    {layer}: real file ✓")
            else:
                # Derive from base
                kit[inst][layer] = derive_variant(
                    base_path,
                    volume_scale=params["volume"],
                    trim_ratio=params["trim"]
                )
                print(f"    {layer}: derived ✓")

    if missing_base:
        print(f"\n⚠  Missing base samples: {missing_base}")
        print(f"   Put .wav files in ./{SAMPLES_DIR}/ — e.g. kick.wav, snare.wav, hihat.wav")
        if len(missing_base) == len(instruments):
            print("   No samples found at all. Exiting.")
            sys.exit(1)

    return kit


# ═══════════════════════════════════════════════════════════
# VELOCITY CLASSIFIER
# ═══════════════════════════════════════════════════════════

def classify_velocity(spike_magnitude):
    """Returns 'soft', 'medium', or 'hard' based on spike size."""
    if spike_magnitude < SOFT_MAX:
        return "soft"
    elif spike_magnitude < HARD_MIN:
        return "medium"
    else:
        return "hard"


# ═══════════════════════════════════════════════════════════
# AXIS DETECTOR
# Finds which axis had the dominant spike and maps to instrument
# ═══════════════════════════════════════════════════════════

AXIS_MAP = {
    "z": "kick",   # slap down/up
    "x": "snare",  # swipe left/right
    "y": "hihat",  # jab forward/back
}

def detect_instrument(dx, dy, dz):
    """
    Given per-axis deltas, returns (instrument, spike_magnitude) or (None, 0).
    Dominant axis wins. Must cross AXIS_THRESHOLD.
    """
    abs_dx, abs_dy, abs_dz = abs(dx), abs(dy), abs(dz)
    peak = max(abs_dx, abs_dy, abs_dz)

    if peak < AXIS_THRESHOLD:
        return None, peak

    if abs_dz >= abs_dx and abs_dz >= abs_dy:
        return "kick", abs_dz
    elif abs_dx >= abs_dy:
        return "snare", abs_dx
    else:
        return "hihat", abs_dy


# ═══════════════════════════════════════════════════════════
# PHYPHOX INTERFACE
# Swap this section out if you switch data sources
# ═══════════════════════════════════════════════════════════

def get_acceleration():
    """
    Fetch latest (ax, ay, az) from Phyphox HTTP API.
    Returns tuple or None on failure.
    """
    try:
        resp = requests.get(
            f"{PHYPHOX_URL}/get?accX=full&accY=full&accZ=full",
            timeout=1.0
        )
        data = resp.json()
        buf = data["buffer"]
        ax = buf["accX"]["buffer"][-1] if buf["accX"]["buffer"] else 0.0
        ay = buf["accY"]["buffer"][-1] if buf["accY"]["buffer"] else 0.0
        az = buf["accZ"]["buffer"][-1] if buf["accZ"]["buffer"] else 0.0
        return (ax, ay, az)
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════
# MAIN LOOP
# ═══════════════════════════════════════════════════════════

INSTRUMENT_ICONS = {
    "kick":  "🥁",
    "snare": "🪘",
    "hihat": "🎩",
}

VELOCITY_ICONS = {
    "soft":   "·",
    "medium": "▪",
    "hard":   "█",
}

def main():
    print("\n🎵 SlapMac v2 — Axis Drum Kit")
    print("─" * 45)
    print(f"  Z axis (slap down)     → Kick")
    print(f"  X axis (swipe left)    → Snare")
    print(f"  Y axis (jab forward)   → Hi-hat")
    print(f"\n  Velocity: soft (<{SOFT_MAX}) · medium · hard (>{HARD_MIN})")
    print("─" * 45)

    print("\nInitializing audio engine...")
    pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
    pygame.mixer.set_num_channels(16)  # allow overlapping hits

    print(f"Loading samples from ./{SAMPLES_DIR}/")
    kit = load_kit()

    print(f"\nConnecting to Phyphox at {PHYPHOX_URL}...")
    test = get_acceleration()
    if test is None:
        print("\n❌ Could not reach Phyphox.")
        print("   Check: phone and laptop on same WiFi, remote access enabled, URL correct.")
        sys.exit(1)

    print("✅ Connected! Start playing.\n")
    print(f"  {'#':>4}  {'INST':<6} {'VEL':<7} {'SPIKE':>7}   AXIS")
    print(f"  {'─'*4}  {'─'*6} {'─'*7} {'─'*7}   {'─'*20}")

    prev_x, prev_y, prev_z = 0.0, 0.0, 0.0
    last_hit_time = 0.0
    hit_count = 0

    try:
        while True:
            reading = get_acceleration()

            if reading is None:
                print("\r  ⚠  connection lost, retrying...", end="", flush=True)
                time.sleep(0.5)
                continue

            ax, ay, az = reading
            dx = ax - prev_x
            dy = ay - prev_y
            dz = az - prev_z

            now = time.time()

            instrument, spike = detect_instrument(dx, dy, dz)

            if instrument and (now - last_hit_time) > COOLDOWN:
                velocity = classify_velocity(spike)

                # Play the sound
                if instrument in kit and velocity in kit[instrument]:
                    kit[instrument][velocity].play()

                last_hit_time = now
                hit_count += 1

                # Pretty terminal output
                icon = INSTRUMENT_ICONS.get(instrument, "?")
                vel_icon = VELOCITY_ICONS.get(velocity, "?")
                bar = vel_icon * min(int(spike / 2), 24)
                axis_label = [k for k, v in AXIS_MAP.items() if v == instrument][0].upper()

                print(
                    f"  {hit_count:>4}  "
                    f"{icon} {instrument:<5}  "
                    f"{velocity:<7}  "
                    f"{spike:>6.1f}   "
                    f"[{axis_label}] {bar}"
                )

            else:
                # Live meter
                mag = math.sqrt(ax**2 + ay**2 + az**2)
                meter = "░" * min(int(mag / 2), 28)
                print(f"\r  accel {mag:5.1f} m/s²  {meter:<28}", end="", flush=True)

            prev_x, prev_y, prev_z = ax, ay, az
            time.sleep(POLL_INTERVAL)

    except KeyboardInterrupt:
        print(f"\n\n🥁 Session ended. Total hits: {hit_count}")
        pygame.mixer.quit()


if __name__ == "__main__":
    main()
