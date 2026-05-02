"""
SlapMac - Phyphox Edition
─────────────────────────
Polls your iPhone's accelerometer via Phyphox HTTP API.
Plays a drum hit sound whenever it detects a "slap" (sudden acceleration spike).

Requirements:
    pip install requests pygame numpy

Usage:
    1. Open Phyphox on iPhone → "Acceleration (without g)"
    2. Tap ⋮ menu → "Allow remote access" → note the IP shown (e.g. 192.168.0.x:8080)
    3. Edit PHYPHOX_URL below to match that IP
    4. Run: python slapmac.py
"""

import requests
import time
import math
import numpy as np
import pygame
import io
import sys
import os

from dotenv import load_dotenv

load_dotenv()

url = os.getenv("PHYPHOX_URL")
# ─────────────────────────────────────────────
# CONFIG — edit these
# ─────────────────────────────────────────────

PHYPHOX_URL = url  # ← change to your iPhone's Phyphox URL
POLL_INTERVAL = 0.04          # seconds between polls (40ms = ~25Hz)
SLAP_THRESHOLD = 4.0         # m/s² — raise if too sensitive, lower if not triggering
COOLDOWN = 0.15               # seconds before another slap can trigger

# ─────────────────────────────────────────────
# SOUND GENERATION (no audio file needed)
# ─────────────────────────────────────────────

SAMPLE_RATE = 44100

def generate_kick():
    """Synthesize a punchy kick drum sound."""
    duration = 0.4
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    
    # Pitch envelope: starts high, drops fast (classic kick)
    freq_env = 150 * np.exp(-30 * t) + 40
    phase = 2 * np.pi * np.cumsum(freq_env) / SAMPLE_RATE
    tone = np.sin(phase)
    
    # Amplitude envelope
    amp_env = np.exp(-12 * t)
    
    # Add a bit of noise click at the attack
    noise = np.random.randn(len(t)) * 0.15 * np.exp(-80 * t)
    
    signal = (tone * amp_env + noise) * 0.9
    signal = np.clip(signal, -1.0, 1.0)
    
    # Convert to 16-bit stereo
    audio = (signal * 32767).astype(np.int16)
    stereo = np.column_stack([audio, audio])
    return stereo

def generate_snare():
    """Synthesize a snappy snare sound."""
    duration = 0.3
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    
    tone = np.sin(2 * np.pi * 200 * t) * np.exp(-20 * t)
    noise = np.random.randn(len(t)) * np.exp(-8 * t)
    signal = (tone * 0.4 + noise * 0.6) * 0.85
    signal = np.clip(signal, -1.0, 1.0)
    
    audio = (signal * 32767).astype(np.int16)
    stereo = np.column_stack([audio, audio])
    return stereo

def generate_hihat():
    """Synthesize a short hi-hat."""
    duration = 0.1
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    
    noise = np.random.randn(len(t)) * np.exp(-40 * t)
    # High-pass character via simple diff
    signal = np.diff(noise, prepend=noise[0]) * 5
    signal = np.clip(signal * 0.7, -1.0, 1.0)
    
    audio = (signal * 32767).astype(np.int16)
    stereo = np.column_stack([audio, audio])
    return stereo

def array_to_sound(arr):
    arr = np.ascontiguousarray(arr)
    sound = pygame.sndarray.make_sound(arr)
    return sound

# ─────────────────────────────────────────────
# PHYPHOX FETCHING
# ─────────────────────────────────────────────

def get_acceleration():
    """
    Fetches latest accelerometer reading from Phyphox.
    Returns (ax, ay, az) tuple or None on failure.
    """
    try:
        resp = requests.get(
            f"{PHYPHOX_URL}/get?accX=full&accY=full&accZ=full",
            timeout=1.0
        )
        data = resp.json()
        
        ax_list = data["buffer"]["accX"]["buffer"]
        ay_list = data["buffer"]["accY"]["buffer"]
        az_list = data["buffer"]["accZ"]["buffer"]
        
        # Use the latest reading
        ax = ax_list[-1] if ax_list else 0.0
        ay = ay_list[-1] if ay_list else 0.0
        az = az_list[-1] if az_list else 0.0
        
        return (ax, ay, az)
    except Exception as e:
        return None

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────

def main():
    print("\n🎵 SlapMac — Phyphox Edition")
    print("─" * 40)
    print(f"Connecting to Phyphox at: {PHYPHOX_URL}")
    print(f"Slap threshold: {SLAP_THRESHOLD} m/s²")
    print(f"Cooldown: {COOLDOWN}s")
    print("\nInitializing audio...")
    
    pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
    
    # Pre-generate all sounds
    # sounds = {
    #     "kick":  array_to_sound(generate_kick()),
    #     "snare": array_to_sound(generate_snare()),
    #     "hihat": array_to_sound(generate_hihat()),
    # }
    sounds = {
    "kick":  pygame.mixer.Sound("samples/kick.wav"),
    "snare": pygame.mixer.Sound("samples/snare.wav"),
    "hihat": pygame.mixer.Sound("samples/hihat.wav"),
    }
    sound_names = list(sounds.keys())
    sound_idx = 0  # cycles through: kick → snare → hihat → kick...
    
    print("Audio ready. Testing connection to Phyphox...")
    
    # Test connection
    test = get_acceleration()
    if test is None:
        print("\n❌ Could not reach Phyphox.")
        print("   Make sure:")
        print("   1. Phyphox is open on your iPhone with 'Acceleration (without g)'")
        print("   2. Remote access is enabled (⋮ → Allow remote access)")
        print("   3. Your laptop and iPhone are on the same WiFi")
        print(f"   4. PHYPHOX_URL is set correctly (currently: {PHYPHOX_URL})")
        sys.exit(1)
    
    print("✅ Connected! Slap your phone to trigger sounds.\n")
    print("   Press Ctrl+C to stop.\n")
    
    last_magnitude = 0.0
    last_slap_time = 0.0
    slap_count = 0
    
    try:
        while True:
            reading = get_acceleration()
            
            if reading is None:
                print("⚠  Lost connection, retrying...")
                time.sleep(0.5)
                continue
            
            ax, ay, az = reading
            magnitude = math.sqrt(ax**2 + ay**2 + az**2)
            
            now = time.time()
            delta = magnitude - last_magnitude
            time_since_last = now - last_slap_time
            
            # Detect spike: sudden increase above threshold, past cooldown
            if delta > SLAP_THRESHOLD and time_since_last > COOLDOWN:
                slap_count += 1
                sound_name = sound_names[sound_idx % len(sound_names)]
                sounds[sound_name].play()
                sound_idx += 1
                last_slap_time = now
                
                bar = "█" * min(int(delta / 2), 30)
                print(f"  💥 SLAP #{slap_count:>3}  [{sound_name:>5}]  Δ={delta:6.2f}  {bar}")
            else:
                # Live magnitude meter (updates in place)
                meter = "▓" * min(int(magnitude / 3), 25)
                print(f"\r  accel: {magnitude:6.2f} m/s²  {meter:<25}", end="", flush=True)
            
            last_magnitude = magnitude
            time.sleep(POLL_INTERVAL)
    
    except KeyboardInterrupt:
        print(f"\n\n🥁 Session ended. Total slaps: {slap_count}")
        pygame.mixer.quit()

if __name__ == "__main__":
    main()
