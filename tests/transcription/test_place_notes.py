import itertools
import random
import time

import pytest

from src.notes import InstrumentProfile, Maker, Note, NoteFile, Position, read, write
from src.notes.instrument import TUNINGS
from src.transcription.guitar_mapper import place_notes

INSTRUMENTS = [(strings, name) for name, by_strings in TUNINGS.items() for strings in by_strings]


def melody(pitches, step=0.25):
    return [Note(i * step, (i + 1) * step, pitch) for i, pitch in enumerate(pitches)]


def chord(pitches, onset=0.0, offset=1.0):
    return [Note(onset, offset, pitch) for pitch in pitches]


def places(notes):
    return [(n.string, n.fret) for n in notes]


def assert_valid(notes, profile, tmp_path):
    """`write` runs the check and refuses the file on any violation."""
    duration = max(n.offset for n in notes)
    path = tmp_path / "notes.json"
    write(NoteFile("test.wav", duration, profile, notes, made_by=[Maker("test", "1")]), path)
    assert len(read(path).notes) == len(notes)


def reach(notes):
    fretted = [n.fret for n in notes if n.fret] or [0]
    return max(fretted) - min(fretted)


@pytest.mark.parametrize("strings, name", INSTRUMENTS)
def test_every_place_on_every_instrument_keeps_its_pitch(strings, name, tmp_path):
    for capo in range(8):
        profile = InstrumentProfile.create(strings, name, capo)
        neck = {}  # pitch -> every string and fret that sounds it
        for string in range(profile.strings):
            for fret in range(profile.last_fret + 1):
                neck.setdefault(profile.pitch_at(string, fret), set()).add(Position(string, fret))

        singles = []
        for number, (pitch, everywhere) in enumerate(sorted(neck.items())):
            [note] = place_notes([Note(number, number + 1, pitch)], profile)
            assert (note.onset, note.offset, note.pitch) == (number, number + 1, pitch)
            assert {Position(note.string, note.fret), *note.alternatives} == everywhere
            singles.append(note)
        assert_valid(singles, profile, tmp_path)

        up = sorted(neck)
        scale = place_notes(melody(up + up[::-1]), profile)
        assert [n.pitch for n in scale] == up + up[::-1]
        assert all(n.string is not None for n in scale)
        assert_valid(scale, profile, tmp_path)


def test_the_28_high_positions_that_used_to_come_out_an_octave_low():
    profile = InstrumentProfile.create()
    high = [(string, fret) for string in range(6) for fret in range(23) if profile.pitch_at(string, fret) >= 73]
    assert len(high) == 28
    for string, fret in high:
        pitch = profile.pitch_at(string, fret)
        [note] = place_notes([Note(0.0, 1.0, pitch)], profile)
        assert note.pitch == pitch
        assert profile.pitch_at(note.string, note.fret) == pitch
        assert Position(string, fret) in (Position(note.string, note.fret), *note.alternatives)


def test_open_e_chord():
    placed = place_notes(chord([40, 47, 52, 56, 59, 64]), InstrumentProfile.create())
    assert places(placed) == [(0, 0), (1, 2), (2, 2), (3, 1), (4, 0), (5, 0)]


def test_barre_f():
    placed = place_notes(chord([41, 48, 53, 57, 60, 65]), InstrumentProfile.create())
    assert places(placed) == [(0, 1), (1, 3), (2, 3), (3, 2), (4, 1), (5, 1)]


def test_a_chord_on_all_8_strings():
    profile = InstrumentProfile.create(8)
    frets = [5, 7, 7, 5, 7, 6, 5, 8]
    placed = place_notes(chord([profile.pitch_at(s, f) for s, f in enumerate(frets)]), profile)
    assert {n.string for n in placed} == set(range(8))
    assert reach(placed) <= 4


@pytest.mark.parametrize("gap", [0.006, 0.01, 0.025])
@pytest.mark.parametrize("pitches", [(45, 52, 57, 61, 64, 69), (43, 50, 55, 59, 62, 67), (47, 54, 59, 62, 66, 71)])
def test_a_strum_has_the_shape_of_the_chord_struck_at_once(pitches, gap):
    profile = InstrumentProfile.create()
    strummed = place_notes([Note(1 + i * gap, 2.0, pitch) for i, pitch in enumerate(pitches)], profile)
    assert places(strummed) == places(place_notes(chord(pitches), profile))
    assert {n.string for n in strummed} == set(range(6))
    assert all(n.offset == 2.0 for n in strummed)


def test_a_note_outside_the_instrument_does_not_split_a_strum():
    pitches = (45, 52, 57, 20, 61, 64, 69)
    placed = place_notes([Note(i * 0.025, 2.0, pitch) for i, pitch in enumerate(pitches)], InstrumentProfile.create())
    assert places(placed) == [(0, 5), (1, 7), (2, 7), (None, None), (3, 6), (4, 5), (5, 5)]
    assert all(n.offset == 2.0 for n in placed)


def test_two_quick_attacks_on_one_string_are_no_chord():
    placed = place_notes([Note(0.0, 0.025, 40), Note(0.025, 1.0, 40)], InstrumentProfile.create())
    assert [(n.onset, n.offset, n.string, n.fret) for n in placed] == [(0.0, 0.025, 0, 0), (0.025, 1.0, 0, 0)]


def test_a_very_short_note_and_one_at_the_same_moment_are_a_chord(tmp_path):
    profile = InstrumentProfile.create()
    placed = place_notes([Note(1.0, 1.00003, 40), Note(1.0, 2.0, 41)], profile)
    assert len([n for n in placed if n.string is not None]) == 1  # both exist on the lowest string only
    assert_valid(placed, profile, tmp_path)


def test_a_chord_no_hand_can_hold_is_still_placed():
    placed = place_notes(chord([41, 86]), InstrumentProfile.create())
    assert places(placed) == [(0, 1), (5, 22)]


def test_random_chords_against_every_possible_way():
    rng = random.Random(7)
    profile = InstrumentProfile.create(4)
    holdable = 0
    for _ in range(300):
        root = rng.randint(28, 55)
        pitches = sorted(rng.randint(root, root + 14) for _ in range(rng.randint(2, 4)))
        ways = []  # (notes placed, reach)
        for way in itertools.product(*([None, *profile.positions(pitch)] for pitch in pitches)):
            used = [p for p in way if p]
            if len({p.string for p in used}) == len(used):
                frets = [p.fret for p in used if p.fret] or [0]
                ways.append((len(used), max(frets) - min(frets)))
        most = max(count for count, _ in ways)
        used = [n for n in place_notes(chord(pitches), profile) if n.string is not None]
        assert len({n.string for n in used}) == len(used) == most
        if min(span for count, span in ways if count == most) <= 4:
            holdable += 1
            assert reach(used) <= 4
    assert 50 < holdable < 300


def test_as_many_notes_of_a_chord_as_there_are_strings_for():
    # 40 and 41 exist on the lowest string only
    placed = place_notes(chord([40, 41, 45]), InstrumentProfile.create())
    assert [n.pitch for n in placed] == [40, 41, 45]
    assert sorted(n.string for n in placed if n.string is not None) == [0, 1]
    [left] = [n for n in placed if n.string is None]
    assert left.fret is None and left.alternatives == ()


def test_a_riff_on_the_lowest_string_stays_there():
    riff = [40, 41, 43, 44, 41, 40]
    placed = place_notes(melody([86, 83, 79] * 5 + riff + [81, 84, 86] * 5), InstrumentProfile.create())
    assert places(placed[15:21]) == [(0, pitch - 40) for pitch in riff]


def test_the_hand_stays_up_the_neck_for_one_low_fret():
    """Bb4 has fret 6 on the top string, but between two runs around fret 12 the hand doesn't go there."""
    placed = place_notes(melody([79, 76, 79, 76, 70, 76, 79, 76, 79]), InstrumentProfile.create())
    assert places(placed)[4] == (4, 11)


def test_an_open_string_does_not_move_the_hand():
    without = place_notes(melody([79, 76, 79, 76]), InstrumentProfile.create())
    placed = place_notes(melody([79, 76, 40, 79, 76]), InstrumentProfile.create())
    assert places(placed)[2] == (0, 0)
    assert places(placed[:2] + placed[3:]) == places(without)


def test_a_later_note_ends_the_one_that_rings_on_its_string(tmp_path):
    profile = InstrumentProfile.create()
    placed = place_notes([Note(0.0, 3.0, 40), Note(1.0, 3.0, 43), Note(2.0, 3.0, 64)], profile)
    assert [(n.string, n.onset, n.offset) for n in placed] == [(0, 0.0, 1.0), (0, 1.0, 3.0), (5, 2.0, 3.0)]
    assert_valid(placed, profile, tmp_path)


def test_out_of_range_notes_keep_no_position_and_an_old_position_is_replaced():
    profile = InstrumentProfile.create(4, capo=2)
    old = Note(0.0, 1.0, 30, string=3, fret=19, confidence=0.5, origin="audio", alternatives=[Position(2, 9)])
    low = Note(1.0, 2.0, 29, string=0, fret=1, alternatives=[Position(1, 0)])
    assert place_notes([low, old], profile) == [
        Note(0.0, 1.0, 30, string=0, fret=0, confidence=0.5, origin="audio"),
        Note(1.0, 2.0, 29),
    ]


def test_nothing_in_nothing_out():
    assert place_notes([], InstrumentProfile.create()) == []


@pytest.mark.parametrize("strings", [4, 6, 8])
def test_5000_random_notes_are_fast_and_valid(strings, tmp_path):
    rng = random.Random(strings)
    profile = InstrumentProfile.create(strings)
    low, high = profile.tuning[0], profile.tuning[-1] + profile.last_fret
    notes, onset = [], 0.0
    while len(notes) < 5000:
        onset += rng.choice([0.02, 0.04, 0.125, 0.5])
        for _ in range(rng.choice([1, 1, 1, 2, 3, strings, strings + 2])):
            start = onset + rng.uniform(0, 0.02)
            notes.append(Note(start, start + rng.uniform(0.01, 2), rng.randint(low - 2, high + 2)))
    notes = notes[:5000]

    started = time.perf_counter()
    placed = place_notes(notes, profile)
    seconds = time.perf_counter() - started

    assert_valid(placed, profile, tmp_path)
    assert [(n.onset, n.pitch) for n in placed] == sorted((n.onset, n.pitch) for n in notes)
    assert seconds < 5


def test_strings_tuned_alike_do_not_blow_up():
    profile = InstrumentProfile((40,) * 8)
    started = time.perf_counter()
    placed = place_notes(chord(range(45, 53)), profile)
    assert {n.string for n in placed} == set(range(8))
    assert time.perf_counter() - started < 5
