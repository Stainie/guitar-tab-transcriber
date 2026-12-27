import random
import re

import pytest

from src.notes import InstrumentProfile, Message, Note, NoteFile
from src.transcription.guitar_mapper import place_notes
from src.transcription.tab_generator import render_tab


def tab(notes, profile=None, duration=8.097, messages=(), name="song.mp4"):
    return render_tab(NoteFile(name, duration, profile or InstrumentProfile.create(), notes, messages))


def at(onset, string, fret, profile=None, length=0.05):
    profile = profile or InstrumentProfile.create()
    return Note(onset, onset + length, profile.pitch_at(string, fret), string, fret)


def read_back(text, strings):
    """[(column, string, fret)] over the whole tab, in reading order."""
    found, start = [], 0
    lines = [line for line in text.splitlines() if re.match(r"[A-Ga-g][#b]? *\|", line)]
    assert len(lines) % strings == 0
    for first in range(0, len(lines), strings):
        block = [line.split("|")[1] for line in lines[first:first + strings]]
        assert len({len(line) for line in block}) == 1
        for row, line in enumerate(block):
            assert re.fullmatch(r"[-\d]+", line)
            found += [(start + m.start(), strings - 1 - row, int(m.group())) for m in re.finditer(r"\d+", line)]
        start += len(block[0])
    return sorted(found)


def test_the_example_of_the_contract():
    notes = [at(0.0, 4, 3), at(0.5, 4, 1), at(0.51, 5, 0), Note(4.2, 4.5, 28), Note(5.0, 5.5, 29)]
    message = Message("picture_not_used", "The picture was not used; add --video to try it.")
    assert tab(notes, messages=[message]) == """\
Guitar tab: song.mp4 (8.1 s)
6 strings, standard tuning (E2 A2 D3 G3 B3 E4), no capo
Note: the picture was not used; add --video to try it.

0:00
e|-----0---
B|-3---1---
G|---------
D|---------
A|---------
E|---------

Not placed: 0:04.2 E1, 0:05.0 F1
5 notes
"""


def test_a_bass_with_a_capo():
    profile = InstrumentProfile.create(4, "half-step-down", capo=3)
    assert tab([at(0.25, 0, 12, profile)], profile) == """\
Guitar tab: song.mp4 (8.1 s)
4 strings, half-step-down tuning (Eb1 Ab1 C#2 F#2), capo on fret 3

0:00
F#|--------
C#|--------
Ab|--------
Eb|---12---

1 note
"""


def test_8_strings_and_a_tuning_without_a_name():
    profile = InstrumentProfile.create(tuning="F#1 B1 E2 A2 D3 G3 B3 E4")
    assert tab([at(0.0, 0, 0, profile), at(0.0, 7, 10, profile)], profile) == """\
Guitar tab: song.mp4 (8.1 s)
8 strings, tuned to F#1 B1 E2 A2 D3 G3 B3 E4, no capo

0:00
e |-10---
B |------
G |------
D |------
A |------
E |------
B |------
F#|-0----

2 notes
"""


def test_an_empty_file_shows_its_messages():
    messages = [Message("no_sound", "The file has no sound."), Message("no_notes", "CREPE found nothing."),
                Message("x", "E1 is too low.")]
    assert tab([], messages=messages) == """\
Guitar tab: song.mp4 (8.1 s)
6 strings, standard tuning (E2 A2 D3 G3 B3 E4), no capo
Note: the file has no sound.
Note: CREPE found nothing.
Note: E1 is too low.

0 notes
"""


def test_only_notes_out_of_range():
    text = tab([Note(59.96, 60.5, 28)], duration=70)
    assert text.endswith("no capo\n\nNot placed: 1:00.0 E1\n1 note\n")


@pytest.mark.parametrize("strings, seed", [(4, 1), (6, 2), (8, 3)])
def test_every_note_is_in_the_tab(strings, seed):
    rng = random.Random(seed)
    profile = InstrumentProfile.create(strings)
    notes, onset = [], 0.0
    for _ in range(600):
        onset += rng.choice([0.005, 0.031, 0.05, 0.1, 0.3, 3.0])
        for _ in range(rng.choice([1, 1, 2, 4])):
            notes.append(Note(onset, onset + 0.4, rng.randint(profile.tuning[0] - 3, profile.tuning[-1] + 25)))
    placed = place_notes(notes, profile)
    text = tab(placed, profile, duration=onset + 1)

    on_neck = [n for n in placed if n.string is not None]
    found = read_back(text, strings)
    column = {}
    for string in range(strings):
        ours = [n for n in on_neck if n.string == string]
        in_text = [(c, f) for c, s, f in found if s == string]
        assert [f for _, f in in_text] == [n.fret for n in ours]
        column.update({(n.onset, string): c for n, (c, _) in zip(ours, in_text)})
    # over all strings: a later note never stands left of an earlier one
    in_time = [column[key] for key in sorted(column)]
    assert in_time == sorted(in_time)

    listed = " ".join(text.split("Not placed:")[1].split())
    assert len(re.findall(r"\d+:\d\d\.\d [A-G]", listed)) == len(placed) - len(on_neck)
    assert max(map(len, text.splitlines())) <= 80
    assert text.endswith(f"\n{len(notes)} notes\n")


def test_a_strum_stands_in_one_column():
    frets = [5, 7, 7, 6, 5, 5]
    strum = [at(i * 0.025, string, fret, length=1.0) for i, (string, fret) in enumerate(enumerate(frets))]
    assert read_back(tab(strum), 6) == [(1, string, fret) for string, fret in enumerate(frets)]


def test_two_quick_attacks_on_one_string_both_show():
    text = tab([at(0.0, 5, 12, length=0.01), at(0.01, 5, 15, length=0.5), at(0.02, 4, 3)])
    assert read_back(text, 6) == [(1, 5, 12), (4, 4, 3), (4, 5, 15)]


def test_notes_on_one_string_that_overlap_as_far_as_the_format_allows_both_show():
    assert read_back(tab([at(0.0, 5, 12, length=0.011), at(0.01, 5, 15)]), 6) == [(1, 5, 12), (4, 5, 15)]


def test_a_fast_scale_of_two_digit_frets_then_a_rest():
    fast = [at(i / 12, i % 6, 10 + i % 12) for i in range(60)]
    text = tab([*fast, at(40.0, 0, 7)], duration=41)
    found = read_back(text, 6)
    assert [(s, f) for _, s, f in found] == [(i % 6, 10 + i % 12) for i in range(60)] + [(0, 7)]
    columns = [c for c, _, _ in found]
    assert all(later - earlier >= 3 for earlier, later in zip(columns, columns[1:]))
    assert max(map(len, text.splitlines())) <= 80
    assert columns[-1] == 1 + 40 * 8  # the rest has caught up
    # note i stands in column 1 + 3i at i/12 s; the blocks start at columns 0, 78, 156, 234 and 312
    assert re.findall(r"^\d+:\d\d$", text, re.M) == ["0:00", "0:02", "0:04", "0:18", "0:37"]


def test_blocks_start_with_the_time_of_their_first_column():
    text = tab([at(0.0, 0, 1), at(30.0, 0, 2)], duration=31)
    assert re.findall(r"^\d+:\d\d$", text, re.M) == ["0:00", "0:09", "0:19", "0:29"]


def test_long_texts_break_at_80_characters():
    messages = [Message("x", "Something " + "quite long " * 20)]
    lines = tab([], messages=messages, name="n" * 200 + ".mp4").splitlines()
    assert max(map(len, lines)) <= 80
    assert "".join(lines).count("n" * 200) == 1
    assert " ".join(lines).count("quite long") == 20
