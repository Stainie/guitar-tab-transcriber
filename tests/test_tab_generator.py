"""The text tab: highest string on top, frets at their place in time."""
from src.transcription.tab_generator import TabGenerator


def strings_of(tab):
    return [line for line in tab.splitlines() if line[1:2] == "|"]


def test_lowest_string_is_the_bottom_line():
    tab = TabGenerator(chars_per_second=8).generate([{"string": 0, "fret": 3, "time": 1.0, "duration": 0.5}])
    lines = strings_of(tab)
    assert [line[0] for line in lines] == ["e", "B", "G", "D", "A", "E"]
    assert lines[5][2:].index("3") == 8
    assert all(set(line[2:]) == {"-"} for line in lines[:5])


def test_two_digit_fret_is_written_whole():
    tab = TabGenerator().generate([{"string": 5, "fret": 12, "time": 0.0, "duration": 0.5}])
    assert strings_of(tab)[0].startswith("e|12-")


def test_no_notes_gives_a_message():
    assert "No notes" in TabGenerator().generate([])
