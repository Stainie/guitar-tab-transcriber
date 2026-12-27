"""The real libraries, on input made here: no demo clip, no network. Says nothing about accuracy."""
import wave

import numpy as np
import pytest

pytestmark = pytest.mark.heavy


def test_audio_file_becomes_a_tab(tmp_path):
    from src.pipeline import TranscriptionPipeline

    # Two plucked notes, A2 and D3, with a short silence in front.
    rate = 22050
    t = np.arange(rate) / rate
    notes = [sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3)) * np.exp(-3 * t) for f in (110.0, 146.83)]
    sound = np.concatenate([np.zeros(rate // 4), *notes])
    path = tmp_path / "two_notes.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((sound / abs(sound).max() * 32000).astype("<i2").tobytes())

    result = TranscriptionPipeline(mode="audio").process(path)

    pitches = {round(69 + 12 * np.log2(n["frequency"] / 440)) for n in result["audio_notes"]}
    assert {45, 50} <= pitches
    assert "E|" in result["tab"]


def test_hand_tracker_runs_on_a_picture():
    from src.video.hand_tracker import HandTracker

    assert HandTracker().detect_hands(np.zeros((240, 320, 3), dtype=np.uint8)) == []
