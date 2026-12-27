import json
import math
import random

import pytest

from src.notes.instrument import InstrumentProfile, Position
from src.notes.notefile import (Maker, Message, Note, NoteFile, NoteFileError, NotJSONError,
                                check, read, write)


def valid():
    """A 6-string file with a capo on 2: string 1 open sounds B2 (47)."""
    return {
        "format": "guitar-tab-notes",
        "version": 1,
        "made_by": [{"name": "by hand", "version": "1"}],
        "source": {"name": "song.mp4", "duration": 8.0},
        "profile": {"tuning": [40, 45, 50, 55, 59, 64], "capo": 2, "frets": 22, "name": "standard"},
        "messages": [{"code": "no_picture", "text": "There is no picture."}],
        "notes": [
            {"onset": 0.5, "offset": 1.0, "pitch": 47, "string": 1, "fret": 0, "confidence": 0.9,
             "origin": "audio", "alternatives": [{"string": 0, "fret": 5}]},
            {"onset": 1.0, "offset": 1.5, "pitch": 49, "string": 1, "fret": 2},
            {"onset": 0.2, "offset": 8.0, "pitch": 30},
        ],
    }


def test_the_valid_example_is_valid():
    assert check(valid()) == []


def test_empty_notes_and_no_optional_fields_are_valid():
    data = valid()
    del data["messages"], data["profile"]["name"]
    data["notes"] = []
    assert check(data) == []


DELETE = object()


def broken(path, value):
    data = valid()
    target = data
    for key in path[:-1]:
        target = target[key]
    if value is DELETE:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return data


N0 = ("notes", 0)

# One row or more for every rule in data-model.md: path to change, new value, place expected.
BROKEN = [
    (("format",), "guitar-notes", "format"),
    (("format",), DELETE, "format"),
    (("version",), 2, "version"),
    (("version",), True, "version"),
    (("version",), 1.0, "version"),
    (("made_by",), [], "made_by"),
    (("made_by",), DELETE, "made_by"),
    (("made_by", 0, "name"), "", "made_by[0].name"),
    (("made_by", 0, "version"), 1, "made_by[0].version"),
    (("source", "name"), "data/input/song.mp4", "source.name"),
    (("source", "name"), "data\\song.mp4", "source.name"),
    (("source", "name"), " ", "source.name"),
    (("source", "duration"), DELETE, "source.duration"),
    (("source", "duration"), "8", "source.duration"),
    (("profile", "tuning"), [40, 45, 50], "profile.tuning"),
    (("profile", "tuning"), [40] * 9, "profile.tuning"),
    (("profile", "tuning"), [40, 45, 50, 55, 59, 128], "profile.tuning[5]"),
    (("profile", "tuning"), [40, 45.0, 50, 55, 59, 64], "profile.tuning[1]"),
    (("profile", "tuning"), [40, 45, 50, 55, 59, 58], "profile.tuning[5]"),
    (("profile", "capo"), -1, "profile.capo"),
    (("profile", "capo"), 22, "profile.capo"),
    (("profile", "capo"), 1.5, "profile.capo"),
    (("profile", "frets"), 0, "profile.frets"),
    (("profile", "frets"), 37, "profile.frets"),
    (("profile", "name"), None, "profile.name"),
    (("messages",), None, "messages"),
    (("messages", 0, "code"), "", "messages[0].code"),
    (("messages", 0, "text"), DELETE, "messages[0].text"),
    (("notes",), DELETE, "notes"),
    (("notes",), {}, "notes"),
    ((*N0, "onset"), -0.5, "notes[0].onset"),
    ((*N0, "offset"), 0.5, "notes[0].offset"),
    ((*N0, "offset"), DELETE, "notes[0].offset"),
    (("notes", 2, "offset"), 8.5, "notes[2].offset"),
    (("notes", 2, "pitch"), 128, "notes[2].pitch"),
    (("notes", 2, "pitch"), 30.0, "notes[2].pitch"),
    ((*N0, "fret"), DELETE, "notes[0].fret"),
    ((*N0, "string"), DELETE, "notes[0].string"),
    ((*N0, "string"), 6, "notes[0].string"),
    ((*N0, "string"), -1, "notes[0].string"),
    ((*N0, "fret"), 21, "notes[0].fret"),
    ((*N0, "fret"), -1, "notes[0].fret"),
    ((*N0, "pitch"), 48, "notes[0].pitch"),
    ((*N0, "confidence"), 1.1, "notes[0].confidence"),
    ((*N0, "confidence"), None, "notes[0].confidence"),
    ((*N0, "confidence"), True, "notes[0].confidence"),
    ((*N0, "origin"), "hand", "notes[0].origin"),
    ((*N0, "origin"), ["audio"], "notes[0].origin"),
    ((*N0, "alternatives"), {}, "notes[0].alternatives"),
    ((*N0, "alternatives"), [{"string": 0, "fret": 6}], "notes[0].alternatives[0]"),
    ((*N0, "alternatives"), [{"string": 0}], "notes[0].alternatives[0].fret"),
    ((*N0, "alternatives"), [{"string": 9, "fret": 5}], "notes[0].alternatives[0].string"),
    ((*N0, "alternatives"), [{"string": 1, "fret": 0}], "notes[0].alternatives[0]"),
    ((*N0, "alternatives"), [{"string": 0, "fret": 5}] * 2, "notes[0].alternatives[1]"),
    (("notes", 2, "alternatives"), [{"string": 0, "fret": 5}], "notes[2].alternatives"),
    (("notes", 1, "onset"), 0.9, "notes[1]"),
    (("extra",), 1, "extra"),
    (("source", "path"), "x", "source.path"),
    (("profile", "partial_capo"), 1, "profile.partial_capo"),
    ((*N0, "confidnce"), 0.5, "notes[0].confidnce"),
    ((*N0, "alternatives", 0, "cost"), 1, "notes[0].alternatives[0].cost"),
    ((*N0, "onset"), math.nan, "notes[0].onset"),
    (("source", "duration"), math.inf, "source.duration"),
    ((*N0, "onset"), 10 ** 400, "notes[0].onset"),
]


@pytest.mark.parametrize("path,value,place", BROKEN)
def test_one_broken_rule_gives_one_violation_at_its_place(path, value, place):
    violations = check(broken(path, value))
    assert [v.place for v in violations] == [place], violations


def test_the_report_reads_as_a_sentence():
    assert str(check(broken((*N0, "fret"), 25))[0]) == "notes[0].fret: 25 is above the last fret, 20"


def test_times_may_differ_by_a_millisecond():
    data = valid()
    data["notes"][0]["onset"] = -0.001
    data["notes"][1]["onset"] = 0.999
    data["notes"][2]["offset"] = 8.001
    assert check(data) == []


@pytest.mark.parametrize("path,value,place", [
    ((*N0, "onset"), -0.002, "notes[0].onset"),
    (("notes", 2, "offset"), 8.002, "notes[2].offset"),
    (("notes", 1, "onset"), 0.998, "notes[1]"),
])
def test_two_milliseconds_are_too_many(path, value, place):
    assert [v.place for v in check(broken(path, value))] == [place]


@pytest.mark.parametrize("path,value", [
    ((*N0, "confidence"), 0),
    ((*N0, "confidence"), 1),
    (("messages",), []),
    ((*N0, "alternatives"), []),
    (("notes", 2, "alternatives"), []),
])
def test_values_at_the_limit_are_accepted(path, value):
    assert check(broken(path, value)) == []


def test_the_lowest_and_highest_tuning_notes_are_accepted():
    data = valid()
    data["profile"]["tuning"] = [0, 45, 50, 55, 59, 127]
    data["notes"] = []
    assert check(data) == []


def test_a_note_inside_another_on_the_same_string_overlaps():
    data = valid()
    data["notes"] = [
        {"onset": 0.0, "offset": 5.0, "pitch": 47, "string": 1, "fret": 0},
        {"onset": 1.0, "offset": 2.0, "pitch": 47, "string": 1, "fret": 0},
        {"onset": 3.0, "offset": 4.0, "pitch": 47, "string": 1, "fret": 0},
    ]
    assert [v.place for v in check(data)] == ["notes[1]", "notes[2]"]


def test_all_violations_are_reported():
    data = valid()
    data["version"] = 3
    data["source"]["duration"] = -1
    data["notes"][0]["confidence"] = 2
    data["notes"][1]["origin"] = "midi"
    data["notes"][2]["pitch"] = 200
    assert [v.place for v in check(data)] == [
        "version", "source.duration", "notes[0].confidence", "notes[1].origin", "notes[2].pitch"]


@pytest.mark.parametrize("path,value,place", [
    (("profile",), DELETE, "profile"),
    (("profile",), [], "profile"),
    (("profile", "tuning"), "standard", "profile.tuning"),
    (("profile", "capo"), "2", "profile.capo"),
    (("profile", "frets"), None, "profile.frets"),
    (("source",), 5, "source"),
])
def test_a_broken_part_is_not_buried_under_follow_ups(path, value, place):
    assert [v.place for v in check(broken(path, value))] == [place]


@pytest.mark.parametrize("data", [
    None, 1, 1.5, True, "text", [], [1], {}, {"notes": [1, None, []]},
    {"format": [], "version": {}, "made_by": [1], "source": [], "profile": {"tuning": [None] * 6},
     "messages": [[]], "notes": [{"onset": "0", "offset": [], "pitch": {}, "string": "1",
                                  "fret": "0", "confidence": "x", "origin": {},
                                  "alternatives": [1]}]},
    {"version": 10 ** 5000, "notes": [{"pitch": 10 ** 5000, "string": 10 ** 5000, "fret": 0}]},
])
def test_check_never_raises(data):
    violations = check(data)
    assert violations
    assert all(str(v) for v in violations)


def note_file():
    return NoteFile(
        source_name="song.mp4",
        duration=8.097,
        profile=InstrumentProfile.create(capo=2),
        notes=[
            Note(onset=0.2, offset=0.9, pitch=30),
            Note(onset=0.51, offset=0.98, pitch=47, string=1, fret=0, confidence=0.91,
                 origin="audio", alternatives=[Position(0, 5)]),
            Note(onset=1.0, offset=1.25, pitch=49, string=1, fret=2),
        ],
        messages=[Message("no_picture", "There is no picture.")],
        made_by=[Maker("guitar-tab-transcriber", "0.1.0")],
    )


def test_write_then_read_gives_the_same(tmp_path):
    write(note_file(), tmp_path / "a.notes.json")
    assert read(tmp_path / "a.notes.json") == note_file()


def test_fields_with_nothing_to_say_are_left_out(tmp_path):
    empty = NoteFile("a.wav", 1.0, InstrumentProfile.create(tuning="E1 A1 D2 G2"),
                     [Note(0.0, 0.5, 30)], made_by=[Maker("by hand", "1")])
    write(empty, tmp_path / "a.json")
    data = json.loads((tmp_path / "a.json").read_text())
    assert "messages" not in data and "name" not in data["profile"]
    assert set(data["notes"][0]) == {"onset", "offset", "pitch"}
    assert read(tmp_path / "a.json") == empty


def test_read_sorts_by_onset_then_pitch(tmp_path):
    data = valid()
    data["notes"] = [{"onset": 1.0, "offset": 2.0, "pitch": 60}, {"onset": 1.0, "offset": 2.0, "pitch": 50},
                     {"onset": 0.0, "offset": 2.0, "pitch": 70}]
    (tmp_path / "a.json").write_text(json.dumps(data))
    assert [n.pitch for n in read(tmp_path / "a.json").notes] == [70, 50, 60]


def test_times_are_written_with_four_decimals_and_stay_valid(tmp_path):
    original = NoteFile(
        "a.wav", 2.000049, InstrumentProfile.create(),
        [Note(0.123456, 1.00095, 45, 1, 0), Note(0.99995, 2.000049, 46, 1, 1),
         Note(1.00001, 1.00004, 40, 0, 0)],
        made_by=[Maker("by hand", "1")])
    write(original, tmp_path / "a.json")
    data = json.loads((tmp_path / "a.json").read_text())
    assert data["notes"][0]["onset"] == 0.1235
    for note in data["notes"]:
        assert note["onset"] == round(note["onset"], 4) and note["offset"] == round(note["offset"], 4)
    assert check(data) == []


def one_string(duration, *times):
    return NoteFile("a.wav", duration, InstrumentProfile.create(),
                    [Note(onset, offset, 45, 1, 0) for onset, offset in times], made_by=[Maker("by hand", "1")])


def assert_survives_writing(original, folder):
    first, second = folder / "first.json", folder / "second.json"
    write(original, first)
    written = json.loads(first.read_text())
    again = read(first)
    write(again, second)
    assert second.read_bytes() == first.read_bytes()

    assert abs(again.duration - original.duration) <= 0.001
    assert len(written["notes"]) == len(original.notes)
    for key in ("onset", "offset"):
        before = sorted(getattr(note, key) for note in original.notes)
        after = sorted(note[key] for note in written["notes"])
        assert all(abs(old - new) <= 0.001 for old, new in zip(before, after))


@pytest.mark.parametrize("duration,times", [
    (10, [(5.12075, 5.42175), (5.42075, 5.72075)]),
    (7.26565, [(6.76565, 7.26665)]),
    (5.73752, [(5.738474336534068, 5.738488463506611)]),
])
def test_a_file_that_uses_the_allowance_survives_writing(tmp_path, duration, times):
    assert_survives_writing(one_string(duration, *times), tmp_path)


def test_notes_out_of_order_give_the_same_bytes_when_written_again(tmp_path):
    assert_survives_writing(one_string(9, (5, 6), (1, 2), (3, 4)), tmp_path)


def test_whatever_passes_the_check_survives_writing(tmp_path):
    chance = random.Random(1)

    def overlap():
        t = chance.uniform(0.5, 9)
        return 10, [(t - 0.3, t + chance.uniform(0, 0.0012)), (t, t + 0.3)]

    def overlap_at_half_steps():
        t = (chance.randrange(5000, 90000) * 10 + 5) / 1e5
        return 10, [(t - 0.3, t + 0.001), (t, t + 0.3)]

    def end():
        duration = chance.randrange(100000, 900000) / 1e5
        return duration, [(duration - 0.5, duration + chance.randrange(-20, 120) / 1e5)]

    def start():
        return 2, [(-chance.uniform(0, 0.0012), chance.uniform(0.00001, 0.001))]

    def short_at_the_end():
        duration = chance.uniform(0.00001, 0.01) if chance.random() < 0.3 else chance.uniform(1, 9)
        onset = duration + chance.uniform(-0.0005, 0.0011)
        return duration, [(onset, onset + chance.uniform(1e-6, 2e-4))]

    def short_between_others():
        t = chance.uniform(0.5, 9)
        onset = t + chance.uniform(-0.001, 0.001)
        return 10, [(t - 0.3, t + chance.uniform(0, 0.001)), (onset, onset + chance.uniform(1e-6, 1e-4)), (t, t + 0.3)]

    for make in (overlap, overlap_at_half_steps, end, start, short_at_the_end, short_between_others):
        written = 0
        for _ in range(200):
            duration, times = make()
            original = one_string(duration, *times)
            try:
                write(original, tmp_path / "first.json")
            except NoteFileError:
                continue  # beyond the allowance
            assert_survives_writing(original, tmp_path)
            written += 1
        assert written > 60, make.__name__


def test_a_very_short_recording_keeps_a_duration(tmp_path):
    write(one_string(0.00004), tmp_path / "a.json")
    assert read(tmp_path / "a.json").duration == 0.0001


def test_write_refuses_and_writes_nothing(tmp_path):
    bad = NoteFile("a.wav", 1.0, InstrumentProfile.create(),
                   [Note(0.0, 2.0, 45, 1, 3)], made_by=[Maker("by hand", "1")])
    path = tmp_path / "a.json"
    with pytest.raises(NoteFileError) as error:
        write(bad, path)
    assert [v.place for v in error.value.violations] == ["notes[0].offset", "notes[0].pitch"]
    assert "notes[0].offset" in str(error.value) and "notes[0].pitch" in str(error.value)
    assert not path.exists()


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_read_reports_nan_and_infinity_and_names_the_file(tmp_path, token):
    text = json.dumps(valid()).replace('"duration": 8.0', f'"duration": {token}')
    (tmp_path / "bad.json").write_text(text)
    with pytest.raises(NoteFileError) as error:
        read(tmp_path / "bad.json")
    assert [v.place for v in error.value.violations] == ["source.duration"]
    assert "bad.json" in str(error.value)


@pytest.mark.parametrize("content", [b"", b"{", b"\xff\xfe\x00", b"[" * 100000, b"1" * 5000])
def test_read_of_something_that_is_not_json(tmp_path, content):
    (tmp_path / "bad.json").write_bytes(content)
    with pytest.raises(NoteFileError) as error:
        read(tmp_path / "bad.json")
    assert "bad.json" in str(error.value)
    if content != b"1" * 5000:  # a Python without the digit limit reads it as a number
        assert isinstance(error.value, NotJSONError)


def test_a_field_that_is_there_twice_is_named(tmp_path):
    text = json.dumps(valid()).replace('"capo": 2', '"capo": 2, "capo": 3')
    (tmp_path / "bad.json").write_text(text)
    with pytest.raises(NotJSONError, match='"capo" is there twice'):
        read(tmp_path / "bad.json")
