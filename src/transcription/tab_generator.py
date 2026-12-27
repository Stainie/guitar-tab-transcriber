"""The text tab: a note file as a guitarist reads it."""
import re
import textwrap

import numpy as np

from src.notes import InstrumentProfile

from .chords import chords

WIDTH = 80
COLUMNS_PER_SECOND = 8
TAIL = 3  # dashes after the last number


def render_tab(note_file):
    """The whole text. Every note is in it, on its string or in the list of those without one."""
    others = sorted((note for note in note_file.notes if note.string is None), key=lambda n: (n.onset, n.pitch))
    count = len(note_file.notes)

    closing = [f"{count} note{'' if count == 1 else 's'}"]
    if others:
        # a no-break space keeps a time and its note on one line
        listed = ", ".join(f"{_minutes(note.onset)}\xa0{_pitch_name(note.pitch)}" for note in others)
        closing.insert(0, _wrap(f"Not placed: {listed}").replace("\xa0", " "))
    parts = ["\n".join(_header(note_file)), *_blocks(note_file), "\n".join(closing)]
    return "\n\n".join(parts) + "\n"


def _header(note_file):
    profile = note_file.profile
    notes = " ".join(map(_pitch_name, profile.tuning))
    tuning = f"{profile.name} tuning ({notes})" if profile.name else f"tuned to {notes}"
    capo = f"capo on fret {profile.capo}" if profile.capo else "no capo"
    return [_wrap(f"Guitar tab: {note_file.source_name} ({note_file.duration:.1f} s)"),
            _wrap(f"{profile.strings} strings, {tuning}, {capo}"),
            *(_wrap(f"Note: {_inside_a_sentence(message.text)}") for message in note_file.messages)]


def _wrap(text):
    return textwrap.fill(text, WIDTH, break_on_hyphens=False)


def _inside_a_sentence(text):
    """Without the capital of the first word, unless the word is a name such as CREPE or E1."""
    text = text.strip()
    return text[0].lower() + text[1:] if re.match(r"[A-Z][a-z']*(?![\w#])", text) else text


def _pitch_name(pitch):
    return f"{InstrumentProfile((pitch,)).string_names()[0]}{pitch // 12 - 1}"


def _minutes(seconds):
    minutes, tenths = divmod(max(round(seconds * 10), 0), 600)
    return f"{minutes}:{tenths // 10:02d}.{tenths % 10}"


def _blocks(note_file):
    """The tab lines, in blocks that fit the width; each a time and one line per string."""
    profile, columns = note_file.profile, _columns(note_file.notes)
    if not columns:
        return []
    last, _, fingers = columns[-1]
    lines = [["-"] * (last + _width(fingers) + TAIL) for _ in range(profile.strings)]
    for column, _, fingers in columns:
        for string, fret in fingers.items():
            lines[string][column:column + len(str(fret))] = str(fret)

    names = profile.string_names()
    if names[-1] in names[:-1]:
        names[-1] = names[-1].lower()
    padding = max(map(len, names))
    room = WIDTH - padding - 1

    # the time of every column: in between two numbers, in proportion
    times = np.interp(range(len(lines[0])), [0, *(c[0] for c in columns)], [0.0, *(c[1] for c in columns)])
    blocks, start = [], 0
    while start <= last:
        end = min(start + room, len(lines[0]))
        # numbers never touch, so two digits side by side are one number
        while end < len(lines[0]) and any(line[end - 1].isdigit() and line[end].isdigit() for line in lines):
            end -= 1
        rows = [f"{name:<{padding}}|{''.join(line[start:end])}" for name, line in zip(names, lines)]
        seconds = int(times[start] + 1e-6)  # a hair more, against 1.9999999
        blocks.append("\n".join([f"{seconds // 60}:{seconds % 60:02d}", *reversed(rows)]))
        start = end
    return blocks


def _columns(notes):
    """(column, seconds, {string: fret}) for the notes that stand under each other, from left to right."""
    stacks = []
    for chord in chords(notes):
        chord = [note for note in chord if note.string is not None]
        if chord:
            stacks.append((chord[0].onset, {}))
        for note in chord:
            if note.string in stacks[-1][1]:  # the format lets them overlap by a hair: both must show
                stacks.append((note.onset, {}))
            stacks[-1][1][note.string] = note.fret

    columns, free = [], 1
    for onset, fingers in stacks:
        column = max(1 + int(onset * COLUMNS_PER_SECOND), free)
        columns.append((column, onset, fingers))
        free = column + _width(fingers) + 1
    return columns


def _width(fingers):
    return max(len(str(fret)) for fret in fingers.values())
