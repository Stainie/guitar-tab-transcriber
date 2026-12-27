"""The cutting into pieces, with a stand-in for CREPE: no TensorFlow."""
import sys
from types import ModuleType

import numpy as np
import pytest

from src.audio.pitch_detector import PitchDetector

PIECE = 0.5  # seconds: 50 frames of 160 samples


def stand_in_activation(audio, sr, model_capacity, center, step_size, verbose):
    """A row for each frame as CREPE cuts them, telling the frame's samples."""
    assert (sr, center, step_size, verbose) == (16000, False, 10, 0)
    count = 1 + int((len(audio) - 1024) / 160)
    return np.array([audio[i * 160:i * 160 + 1024][:360] for i in range(count)])


@pytest.fixture
def crepe(monkeypatch):
    package, core = ModuleType("crepe"), ModuleType("crepe.core")
    package.core = core
    core.pieces = []
    core.get_activation = lambda audio, sr, **options: (core.pieces.append(len(audio)),
                                                        stand_in_activation(audio, sr, **options))[1]
    core.to_viterbi_cents = lambda activation: activation[:, 0] * 1200
    monkeypatch.setitem(sys.modules, "crepe", package)
    monkeypatch.setitem(sys.modules, "crepe.core", core)
    return core


@pytest.mark.parametrize("samples", [0, 1, 7839, 7840, 7999, 8000, 8001, 8160, 15999, 16000, 16001, 20123])
def test_joined_pieces_are_one_whole(crepe, samples):
    audio = np.random.default_rng(1).random(samples).astype(np.float32)
    times, frequencies, confidences = PitchDetector(piece_seconds=PIECE).track(audio, 16000)

    whole = stand_in_activation(np.pad(audio, 512), 16000, "tiny", False, 10, 0)
    assert len(times) == len(whole) == 1 + samples // 160
    np.testing.assert_array_equal(confidences, whole.max(axis=1))
    np.testing.assert_allclose(frequencies, 10 * 2 ** whole[:, 0])
    np.testing.assert_allclose(times, np.arange(len(whole)) / 100)
    assert max(crepe.pieces) <= 49 * 160 + 1024


def test_only_clear_frames_are_returned(crepe):
    crepe.get_activation = lambda audio, sr, **options: np.array([[0.4], [0.5], [0.6]])
    frequencies, confidences, times = PitchDetector().detect(np.zeros(320, np.float32), 16000)
    assert (confidences.tolist(), times.tolist(), len(frequencies)) == ([0.6], [0.02], 1)
