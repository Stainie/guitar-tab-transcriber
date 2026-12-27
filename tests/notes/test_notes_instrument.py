import itertools

import pytest

from src.notes.instrument import InstrumentError, InstrumentProfile, Position

STEPS = {"C": 0, "C#": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6,
         "G": 7, "G#": 8, "A": 9, "Bb": 10, "B": 11}


def midi(note):
    """Its own reading of a note name, so that the code under test isn't its own witness."""
    return 12 * (int(note[-1]) + 1) + STEPS[note[:-1]]


SIX = "E2 A2 D3 G3 B3 E4"
STANDARD = {4: "E1 A1 D2 G2", 5: "B0 E1 A1 D2 G2", 6: SIX, 7: "B1 " + SIX, 8: "F#1 B1 " + SIX}
NAMED = {("standard", n): [midi(x) for x in s.split()] for n, s in STANDARD.items()}
for n, notes in STANDARD.items():
    NAMED["half-step-down", n] = [midi(x) - 1 for x in notes.split()]
    NAMED["whole-step-down", n] = [midi(x) - 2 for x in notes.split()]
for name, n, notes in [
    ("drop-d", 4, "D1 A1 D2 G2"),
    ("drop-d", 6, "D2 A2 D3 G3 B3 E4"),
    ("drop-a", 5, "A0 E1 A1 D2 G2"),
    ("drop-a", 7, "A1 " + SIX),
    ("drop-e", 8, "E1 B1 " + SIX),
    ("drop-c", 6, "C2 G2 C3 F3 A3 D4"),
    ("dadgad", 6, "D2 A2 D3 G3 A3 D4"),
    ("open-g", 6, "D2 G2 D3 G3 B3 D4"),
    ("open-d", 6, "D2 A2 D3 F#3 A3 D4"),
    ("open-e", 6, "E2 B2 E3 G#3 B3 E4"),
]:
    NAMED[name, n] = [midi(x) for x in notes.split()]


@pytest.mark.parametrize("capo", range(8))
@pytest.mark.parametrize("name,strings", sorted(NAMED))
def test_every_position_of_every_named_tuning(name, strings, capo):
    profile = InstrumentProfile.create(strings=strings, tuning=name, capo=capo)
    open_notes = NAMED[name, strings]
    assert list(profile.tuning) == open_notes
    assert (profile.strings, profile.capo, profile.frets, profile.last_fret) == (strings, capo, 22, 22 - capo)
    assert profile.name == name

    expected = {Position(s, f): open_notes[s] + capo + f
                for s, f in itertools.product(range(strings), range(22 - capo + 1))}
    for position, pitch in expected.items():
        assert profile.pitch_at(position.string, position.fret) == pitch
    for pitch in range(128):
        assert profile.positions(pitch) == [p for p, q in expected.items() if q == pitch]


def test_string_names_are_open_strings_without_capo():
    assert InstrumentProfile.create(tuning="half-step-down", capo=3).string_names() == \
        ["Eb", "Ab", "C#", "F#", "Bb", "Eb"]
    assert InstrumentProfile.create(tuning="C2 D2 E2 F2 F#2 G2 A2 B2").string_names() == \
        ["C", "D", "E", "F", "F#", "G", "A", "B"]


@pytest.mark.parametrize("position", [(-1, 0), (6, 0), (0, -1), (0, 20)])
def test_pitch_at_refuses_a_place_that_is_not_there(position):
    with pytest.raises(InstrumentError):
        InstrumentProfile.create(capo=3).pitch_at(*position)


def test_defaults():
    profile = InstrumentProfile.create()
    assert (profile.strings, profile.name, profile.capo, profile.frets) == (6, "standard", 0, 22)


@pytest.mark.parametrize("text", ["D2 A2 D3 G3 B3 E4", "D2,A2,D3,G3,B3,E4", " d2, a2, d3, g3, b3, e4 "])
def test_tuning_from_notes(text):
    profile = InstrumentProfile.create(tuning=text)
    assert list(profile.tuning) == NAMED["drop-d", 6]
    assert profile.name is None


def test_notes_set_the_number_of_strings_and_take_flats_and_sharps():
    assert InstrumentProfile.create(tuning="Bb0 Eb1 G#1 C#2").tuning == (22, 27, 32, 37)


def test_name_is_not_case_sensitive():
    assert InstrumentProfile.create(tuning="DADGAD").name == "dadgad"


@pytest.mark.parametrize("arguments,words", [
    (dict(strings=3), ["4 to 8"]),
    (dict(strings=9), ["4 to 8"]),
    (dict(tuning="E2 A2 D3"), ["4 to 8"]),
    (dict(tuning="E2"), ["4 to 8"]),
    (dict(tuning="drop-z"), ["drop-z", "standard", "dadgad"]),
    (dict(strings=4, tuning="nonsense"), ["drop-d", "half-step-down"]),
    (dict(tuning="drop-a"), ["drop-a", "5", "7"]),
    (dict(strings=8, tuning="drop-d"), ["drop-d", "4", "6"]),
    (dict(strings=7, tuning="E2 A2 D3 G3 B3 E4"), ["7", "6"]),
    (dict(tuning="E A D G B E"), ["octave", "E2"]),
    (dict(tuning="E2 A2 D G3 B3 E4"), ["octave", "E2"]),
    (dict(tuning="E2 A2 H3 G3 B3 E4"), ["H3"]),
    (dict(tuning="G4 C4 E4 A4"), ["lowest"]),
    (dict(tuning="C9 C9 C9 A9"), ["A9"]),
    (dict(tuning=""), ["tuning"]),
    (dict(capo=22), ["capo", "22"]),
    (dict(capo=12, frets=12), ["capo", "12"]),
    (dict(capo=-1), ["capo"]),
    (dict(frets=0), ["1 to 36"]),
    (dict(frets=37), ["1 to 36"]),
])
def test_errors_say_what_is_wrong(arguments, words):
    with pytest.raises(InstrumentError) as error:
        InstrumentProfile.create(**arguments)
    assert isinstance(error.value, ValueError)
    for word in words:
        assert word in str(error.value)
    assert "\n" not in str(error.value)


def test_names_listed_for_an_unknown_name_fit_the_number_of_strings():
    with pytest.raises(InstrumentError) as error:
        InstrumentProfile.create(strings=4, tuning="nonsense")
    assert "dadgad" not in str(error.value)


def test_equal_strings_are_allowed():
    assert InstrumentProfile.create(tuning="E2 E2 D3 G3").strings == 4
