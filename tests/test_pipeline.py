"""The real libraries, on input made here: no demo clip, no network. Says nothing about accuracy."""
import wave

import numpy as np
import pytest

pytestmark = pytest.mark.heavy


def test_audio_file_becomes_a_tab(tmp_path):
    from src.pipeline import TranscriptionPipeline
    from src.transcription.tab_generator import render_tab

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

    result = TranscriptionPipeline().process(path)

    assert {45, 50} <= {note.pitch for note in result.notes}
    tab = render_tab(result)
    # A2 and D3 are the open strings A and D
    assert all(any(line.startswith(f"{name}|") and "0" in line for line in tab.splitlines()) for name in "AD")


def test_hand_tracker_runs_on_a_picture():
    from src.video.hand_tracker import HandTracker

    assert HandTracker().detect_hands(np.zeros((240, 320, 3), dtype=np.uint8)) == []
