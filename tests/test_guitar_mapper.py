"""The mapper from pitch to string and fret. String 0 is the lowest-pitched."""
from math import log2

import pytest

from src.transcription.guitar_mapper import GuitarMapper

FIRST_WRONG = 73  # MIDI number of C#5


def midi(frequency):
    return round(69 + 12 * log2(frequency / 440))


def positions_that_lose_their_pitch(wanted):
    """Gives every position whose pitch is wanted to a fresh mapper. Another place with the same pitch is fine."""
    wrong = []
    for string in GuitarMapper().fretboard:
        for place in string:
            if wanted(midi(place["frequency"])):
                found = GuitarMapper()._find_best_position(place["frequency"])
                if found is None or midi(found["frequency"]) != midi(place["frequency"]):
                    wrong.append((place["string"], place["fret"]))
    return wrong


def test_open_strings_have_standard_pitches():
    assert [midi(string[0]["frequency"]) for string in GuitarMapper().fretboard] == [40, 45, 50, 55, 59, 64]


def test_low_and_middle_pitches_are_kept():
    assert positions_that_lose_their_pitch(lambda pitch: pitch < FIRST_WRONG) == []


@pytest.mark.xfail(strict=True, reason="mission 1, finding 2: notes come out an octave or two too low")
def test_high_pitches_are_kept():
    assert positions_that_lose_their_pitch(lambda pitch: pitch >= FIRST_WRONG) == []
