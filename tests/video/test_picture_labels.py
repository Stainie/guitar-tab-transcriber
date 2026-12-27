"""What is written on the debug pictures: names from the profile, at the string with the index of the notes."""
import cv2
import numpy as np
import pytest

from src.notes import InstrumentProfile
from src.video.finger_mapper import FingerMapper
from src.video.fretboard_detector import FretboardDetector
from src.video.string_state_detector import StringStateDetector

FRAME = np.zeros((300, 400, 3), np.uint8)


@pytest.fixture
def written(monkeypatch):
    """{text: height in the picture}"""
    texts = {}
    monkeypatch.setattr(cv2, "putText", lambda image, text, place, *_: texts.update({text: place[1]}))
    return texts


def lines(profile):
    return [(50, 40 + 25 * i, 390, 40 + 25 * i) for i in range(profile.strings)]


@pytest.mark.parametrize("strings, tuning, names", [
    (4, None, "E A D G"),
    (6, None, "E A D G B e"),
    (6, "drop-d", "D A D G B E"),
    (8, None, "F# B E A D G B e"),
])
def test_a_line_has_the_name_of_its_string(written, strings, tuning, names):
    profile = InstrumentProfile.create(strings, tuning)
    strings = lines(profile)
    names = names.split()
    FretboardDetector(profile).draw_strings(FRAME, strings)
    assert list(written) == list(dict.fromkeys(names))  # from the top line down
    assert all(written[name] - 5 in [strings[i][1] for i, n in enumerate(names) if n == name] for name in written)


def test_a_finger_and_a_picked_string_have_the_same_name(written):
    profile = InstrumentProfile.create(4, "E1 Bb1 D2 G2", capo=2)
    mapper = FingerMapper(profile)
    mapper.calibrate({"bbox": (50, 30, 340, 120)}, lines(profile), FRAME.shape)
    x, y = mapper.fret_positions[5] + 2, lines(profile)[1][1]
    string, fret = mapper._find_closest_string((x, y)), mapper._find_closest_fret((x, y)) - profile.capo
    assert (string, fret) == (1, 3)

    finger = {"string": string, "fret": fret, "position": (x, y)}
    mapper.draw_finger_mappings(FRAME, [{"hand_type": "fretting", "finger_mappings": {"index": finger}}])
    StringStateDetector(profile).draw_string_activity(
        FRAME, {"active_strings": [string], "picking_detected": False, "strumming": False}, lines(profile))
    assert list(written) == ["I: Bb fret 3", "Picking: Strings Bb"]


def test_frets_are_numbered_from_the_capo(written):
    profile = InstrumentProfile.create(capo=2, frets=12)
    mapper = FingerMapper(profile)
    mapper.calibrate({"bbox": (50, 30, 340, 120)}, lines(profile), FRAME.shape)
    mapper.draw_fret_markers(FRAME)
    assert list(written) == ["3", "6", "9"]
