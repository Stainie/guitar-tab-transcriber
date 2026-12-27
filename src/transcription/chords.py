"""Which notes belong together."""
CHORD = 300  # steps of 0.1 ms: the strings of one strum follow each other within 30 ms


def chords(notes):
    """Lists of notes struck together, all sorted by onset, then pitch.

    A note belongs to the chord when it starts within 30 ms of the note before it and no note of the chord has ended
    by then. Give it all notes, also those without a place on the neck: they are part of the strum.
    """
    groups = []
    before = first_end = 0
    for note in sorted(notes, key=lambda note: (note.onset, note.pitch)):
        onset = _steps(note.onset)
        end = max(_steps(note.offset), onset + 1)  # a shorter note is written with one step
        if groups and onset - before <= CHORD and first_end > onset:
            groups[-1].append(note)
            first_end = min(first_end, end)
        else:
            groups.append([note])
            first_end = end
        before = onset
    return groups


def _steps(seconds):
    """Times as a note file has them, 4 decimals, so that it gives the same chords after writing and reading."""
    return round(round(seconds, 4) * 10000)
