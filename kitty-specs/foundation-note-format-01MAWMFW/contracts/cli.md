# The command

```text
python main.py INPUT [--strings N] [--tuning NAME_OR_NOTES] [--capo FRET] [--frets N] [--video] [-o DIR]
```

| Argument | Meaning | Default |
|---|---|---|
| `INPUT` | video or audio file, anything ffmpeg reads | |
| `--strings` | 4 to 8 | from the notes in `--tuning`, else 6 |
| `--tuning` | a name (`drop-d`) or notes from low to high with octave (`"D2 A2 D3 G3 B3 E4"`; commas also work; `#` and `b`) | `standard` |
| `--capo` | fret of a capo over all strings. A partial capo isn't supported; the help and the error say so | 0 |
| `--frets` | frets on the neck | 22 |
| `--video` | also use the picture. Experimental: it adds wrong notes today | off |
| `-o`, `--output` | folder for the results, made if needed | `data/output` |

Writes `<name>.tab.txt` and `<name>.notes.json`, `<name>` being the input's name without its extension; files of an earlier run are replaced. Prints both
paths, the instrument, the number of notes and every message.

**Exit codes:** 0 done, also without sound, picture or notes (the messages say so). 2 wrong argument, missing or unreadable file: one line on
stderr, no traceback, nothing written.

```text
python -m src.notes FILE      checks a note file: "valid: 35 notes" and 0, or every violation and 1; 2 if it can't be read as JSON
```

## The text tab

```text
Guitar tab: song.mp4 (3.6 s)
6 strings, standard tuning (E2 A2 D3 G3 B3 E4), no capo
Note: assumed, as not given: 6 strings, standard tuning, no capo.
Note: the picture was not used; add --video to try it.
Note: 1 note the instrument can't play, E1; check --tuning and --capo.

0:00
e|-------------0----------------
B|----------1------1------------
G|-------2------------2---------
D|----2-------------------------
A|-0------------------------0---
E|------------------------------

Not placed: 0:02.8 E1
9 notes
```

- One line per string, highest on top; names from the tuning, padded to one width; the top line in lower case when another string has the same name.
- Lines break at 80 characters and never inside a fret number; each block starts with the time of its first column.
- About 8 characters a second. The notes of a chord share a column: each starts within 30 ms of the one before it, and none of them has ended by then. So a strum is one chord. A later note never stands left of an earlier one. Notes too close
  together push the rest to the right, with at least one `-` between two numbers on a string; time is caught up in the next rest.
- Every note is there: on a string, or under "Not placed" (outside the instrument, or no string left in its chord; the messages say which).
- No average confidence.
