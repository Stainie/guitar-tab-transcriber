import numpy as np
import pytest

from src.audio.note_events import notes_from_pitch
from src.notes import InstrumentProfile, Maker, NoteFile, write

STEP = 0.01


def track(*parts):
    """(frequencies, confidences, times) with a frame every 10 ms from (seconds, Hz, confidence) parts."""
    frequencies = np.concatenate([np.full(round(s / STEP), hz) for s, hz, _ in parts])
    confidences = np.concatenate([np.full(round(s / STEP), c, dtype=np.float32) for s, _, c in parts])
    return frequencies, confidences, np.arange(len(frequencies)) / 100


def test_a_steady_tone_with_two_attacks_gives_two_notes(tmp_path):
    notes, unclear = notes_from_pitch(*track((2.0, 440.0, 0.75)), np.array([0.5, 1.2]), 2.0)

    assert unclear == 0
    assert [(n.onset, n.offset, n.pitch) for n in notes] == [(0.5, 1.2, 69), (1.2, 2.0, 69)]
    assert [n.confidence for n in notes] == [0.75, 0.75]
    assert all(n.origin == "audio" and n.string is None and n.fret is None and n.alternatives == () for n in notes)
    # plain Python numbers: the check refuses numpy ones
    write(NoteFile("a.wav", 2.0, InstrumentProfile.create(), notes, made_by=[Maker("test", "1")]), tmp_path / "a.json")


def test_silence_gives_nothing():
    empty = np.array([])
    assert notes_from_pitch(empty, empty, empty, empty, 3.0) == ([], 0)


def test_an_attack_without_a_clear_pitch_is_counted_and_ends_the_note_before_it():
    frames = track((1.0, 110.0, 0.9), (1.0, 300.0, 0.2), (1.0, 220.0, 0.8))
    notes, unclear = notes_from_pitch(*frames, [0.0, 1.0, 2.0], 3.0)
    assert [(n.onset, n.offset, n.pitch) for n in notes] == [(0.0, 1.0, 45), (2.0, 3.0, 57)]
    assert unclear == 1


def test_an_attack_without_any_frame_is_counted():
    # the detector has already dropped the unclear frames
    notes, unclear = notes_from_pitch(*track((1.0, 110.0, 0.9)), [0.0, 1.5], 2.0)
    assert [n.pitch for n in notes] == [45]
    assert unclear == 1


def test_median_pitch_and_mean_confidence_of_the_clear_frames():
    frames = track((0.6, 196.0, 0.9), (0.2, 392.0, 0.6), (0.2, 50.0, 0.1))
    [note], _ = notes_from_pitch(*frames, [0.0], 1.0)
    assert note.pitch == 55
    assert note.confidence == pytest.approx((3 * 0.9 + 0.6) / 4)


@pytest.mark.parametrize("cents, pitch", [(-49, 60), (0, 60), (49, 60), (51, 61)])
def test_the_nearest_midi_number(cents, pitch):
    hz = 440 * 2 ** ((60 - 69 + cents / 100) / 12)
    [note], _ = notes_from_pitch(*track((1.0, hz, 0.9)), [0.0], 1.0)
    assert note.pitch == pitch


def test_an_attack_at_the_end_of_the_file_makes_no_note():
    notes, unclear = notes_from_pitch(*track((2.0, 110.0, 0.9)), [0.0, 1.5], 1.5)
    assert [(n.onset, n.offset) for n in notes] == [(0.0, 1.5)]
    assert unclear == 1
