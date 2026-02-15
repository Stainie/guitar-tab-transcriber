#!/usr/bin/env python3
"""
Diagnostic script to analyze why notes are being mapped incorrectly
"""
import sys
from pathlib import Path
import numpy as np

from src.audio.extractor import AudioExtractor
from src.audio.pitch_detector import PitchDetector
from src.audio.onset_detector import OnsetDetector
from config.guitar_config import STANDARD_TUNING


def print_guitar_frequencies():
    """Print expected frequencies for each string/fret"""
    print("\n" + "=" * 70)
    print("GUITAR FREQUENCY REFERENCE")
    print("=" * 70)
    
    string_names = ['E (low)', 'A', 'D', 'G', 'B', 'e (high)']
    note_offsets = {
        'C': -9, 'C#': -8, 'D': -7, 'D#': -6,
        'E': -5, 'F': -4, 'F#': -3, 'G': -2,
        'G#': -1, 'A': 0, 'A#': 1, 'B': 2
    }
    
    a4_freq = 440.0
    
    print(f"\n{'String':<12} {'Open':<10} {'Fret 5':<10} {'Fret 12':<10}")
    print("-" * 45)
    
    for i, (note, octave) in enumerate(STANDARD_TUNING):
        semitones_from_a4 = note_offsets[note] + (octave - 4) * 12
        open_freq = a4_freq * (2 ** (semitones_from_a4 / 12))
        fret5_freq = open_freq * (2 ** (5 / 12))
        fret12_freq = open_freq * 2  # Octave up
        
        print(f"{string_names[i]:<12} {open_freq:>7.1f} Hz {fret5_freq:>7.1f} Hz {fret12_freq:>7.1f} Hz")
    
    print(f"\nGuitar frequency range: 82 Hz (E2) to 1318 Hz (E6)")
    print("=" * 70)


def analyze_audio(video_path: str):
    """Analyze audio to see what frequencies are being detected"""
    video_path = Path(video_path)
    
    print("\n" + "=" * 70)
    print("AUDIO FREQUENCY ANALYSIS")
    print("=" * 70)
    print(f"Input: {video_path}")
    
    # Extract audio
    extractor = AudioExtractor()
    audio, sample_rate = extractor.extract(video_path)
    print(f"Audio: {len(audio)/sample_rate:.2f}s @ {sample_rate} Hz")
    
    # Detect pitches
    pitch_detector = PitchDetector(model_capacity='tiny')
    frequencies, confidences, times = pitch_detector.detect(audio, sample_rate)
    
    print(f"\nDetected {len(frequencies)} pitch frames")
    
    # Analyze frequency distribution
    if len(frequencies) > 0:
        print(f"\nFrequency Statistics:")
        print(f"  Min: {np.min(frequencies):.1f} Hz")
        print(f"  Max: {np.max(frequencies):.1f} Hz")
        print(f"  Mean: {np.mean(frequencies):.1f} Hz")
        print(f"  Median: {np.median(frequencies):.1f} Hz")
        
        # Frequency ranges
        ranges = {
            'Below guitar (< 80 Hz)': np.sum(frequencies < 80),
            'Low E-A range (80-146 Hz)': np.sum((frequencies >= 80) & (frequencies < 146)),
            'D-G range (146-262 Hz)': np.sum((frequencies >= 146) & (frequencies < 262)),
            'B-e range (262-660 Hz)': np.sum((frequencies >= 262) & (frequencies < 660)),
            'High frets (660-1320 Hz)': np.sum((frequencies >= 660) & (frequencies < 1320)),
            'Above guitar (>= 1320 Hz)': np.sum(frequencies >= 1320)
        }
        
        print(f"\nFrequency Distribution:")
        for range_name, count in ranges.items():
            pct = count / len(frequencies) * 100
            print(f"  {range_name}: {count} ({pct:.1f}%)")
        
        # What strings do these frequencies actually correspond to?
        print(f"\nExpected string assignments (based on frequency alone):")
        
        # Check each detected frequency
        string_counts = {i: 0 for i in range(6)}
        octave_candidates = []
        
        for freq in frequencies:
            # String 0 (E2): 82-156 Hz (open to fret 12)
            # String 1 (A2): 110-220 Hz
            # String 2 (D3): 147-294 Hz
            # String 3 (G3): 196-392 Hz
            # String 4 (B3): 247-494 Hz
            # String 5 (E4): 330-660 Hz
            
            if 82 <= freq < 156:
                string_counts[0] += 1
            elif 110 <= freq < 220:
                string_counts[1] += 1
            elif 147 <= freq < 294:
                string_counts[2] += 1
            elif 196 <= freq < 392:
                string_counts[3] += 1
            elif 247 <= freq < 494:
                string_counts[4] += 1
            elif 330 <= freq < 660:
                string_counts[5] += 1
            elif freq >= 660:
                # Could be octave error - check if freq/2 fits a string
                octave_candidates.append(freq)
        
        string_names = ['E (low)', 'A', 'D', 'G', 'B', 'e (high)']
        for i in range(6):
            pct = string_counts[i] / len(frequencies) * 100 if len(frequencies) > 0 else 0
            print(f"  String {i} ({string_names[i]}): {string_counts[i]} ({pct:.1f}%)")
        
        if octave_candidates:
            print(f"\n  Potential octave errors: {len(octave_candidates)} frequencies above 660 Hz")
            print(f"  These might be harmonics that should be mapped an octave down")
    
    # Detect onsets
    onset_detector = OnsetDetector()
    onset_times = onset_detector.detect(audio, sample_rate)
    print(f"\nDetected {len(onset_times)} note onsets")
    
    # Sample of raw frequency data
    print(f"\nSample frequencies at onsets (first 10):")
    for i, onset in enumerate(onset_times[:10]):
        # Find closest frequency
        idx = np.argmin(np.abs(times - onset))
        if idx < len(frequencies):
            freq = frequencies[idx]
            conf = confidences[idx]
            print(f"  t={onset:.2f}s: {freq:.1f} Hz (conf: {conf:.2f})")


def diagnose_mapping_issue(video_path: str):
    """Run full diagnosis"""
    print_guitar_frequencies()
    analyze_audio(video_path)
    
    print("\n" + "=" * 70)
    print("DIAGNOSIS")
    print("=" * 70)
    print("""
Common issues causing wrong string assignments:

1. OCTAVE ERRORS: CREPE detects harmonics instead of fundamentals
   - Fix: Prefer octave-down when frequency > 400 Hz and low fret matches

2. STRING PREFERENCE BUG: Current code prefers low strings incorrectly
   - Fix: Reverse the string preference scoring

3. FREQUENCY/STRING MISMATCH: Detected frequency doesn't match known positions
   - Fix: Add physical constraints (acoustic guitar = open position playing)

4. VIDEO NOT HELPING: Only 7 frames with detections
   - Fix: Improve fretboard/hand detection, use video to override audio
""")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python diagnose_mapping.py <video_file>")
        sys.exit(1)
    
    diagnose_mapping_issue(sys.argv[1])
