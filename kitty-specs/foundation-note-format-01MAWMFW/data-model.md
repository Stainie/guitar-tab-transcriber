# Data model

`docs/note-format.md` (WP01) becomes the document for users. This page is what it must say.

## Note file, version 1

```json
{
  "format": "guitar-tab-notes",
  "version": 1,
  "made_by": [{"name": "guitar-tab-transcriber", "version": "0.1.0"}, {"name": "crepe-tiny", "version": "0.0.13"}],
  "source": {"name": "song.mp4", "duration": 8.097},
  "profile": {"tuning": [40, 45, 50, 55, 59, 64], "capo": 0, "frets": 22, "name": "standard"},
  "messages": [{"code": "picture_not_used", "text": "The picture was not used; add --video to try it."}],
  "notes": [
    {"onset": 0.51, "offset": 0.98, "pitch": 45, "string": 1, "fret": 0, "confidence": 0.91, "origin": "audio",
     "alternatives": [{"string": 0, "fret": 5}]}
  ]
}
```

| Field | Required | Rule |
|---|---|---|
| `format`, `version` | yes | exactly these |
| `made_by` | yes | at least one; `name` and `version` are non-empty text. By hand: name it so |
| `source` | yes | `name`: the file's name without folders. `duration`: seconds, above 0 |
| `profile.tuning` | yes | 4 to 8 MIDI numbers (0 to 127) of the open strings **without** capo; string 0, the lowest, first; never going down |
| `profile.capo` | yes | whole number, 0 = none, less than `frets`; covers all strings |
| `profile.frets` | yes | frets on the neck, counted from the nut, 1 to 36 |
| `profile.name` | no | text for people, not empty |
| `messages` | no | list of `code` and `text`, both non-empty text |
| `notes` | yes | may be empty; any order |
| `onset`, `offset` | yes | seconds from the start of the file; `0 <= onset < offset <= duration` |
| `pitch` | yes | whole MIDI number 0 to 127, as it sounds, capo included |
| `string`, `fret` | together or not at all | `0 <= string < number of strings`; `0 <= fret <= frets - capo`; `pitch = tuning[string] + capo + fret` |
| `confidence` | no | 0 to 1; absent = not measured |
| `origin` | no | `audio`, `video` or `both`; absent = not found by the program |
| `alternatives` | no | other places for the same pitch, `string` and `fret` as above, none twice, not the note's own; only on a note that has a position |

Between notes: two notes on one string don't overlap. Nothing else: unknown fields, `NaN`, `true` for a number are violations. An optional field
that has nothing to say is left out, not `null`. Times may differ by 0.001 s before that
counts; they are compared after rounding to the 4 decimals that are written, which allows 0.0001 more. No field may be there twice in one object. An empty list means the same as none.

The check reports **all** violations, each with its place, such as `notes[3].fret: 25 is above the last fret, 22`.

## In code

- `InstrumentProfile` (frozen): `tuning`, `capo`, `frets`, `name`; `strings`, `last_fret`, `pitch_at(string, fret)`, `positions(pitch)`,
  `string_names()`, and `InstrumentProfile.create(strings=None, tuning=None, capo=0, frets=22)` for the command.
- `Position` (frozen): `string`, `fret`.
- `Note` (frozen): the fields above; `alternatives` a tuple of `Position`.
- `Message` (frozen): `code`, `text`. `Maker` (frozen): `name`, `version`.
- `NoteFile`: `source_name`, `duration`, `profile`, `notes`, `messages`, `made_by`; `check(data) -> list[Violation]`, `read(path)`, `write(note_file, path)`.
  `read` and `write` refuse an invalid file with every violation in the error. `read` sorts by onset, then pitch.

## Tunings by name

Low to high. Names depend on the number of strings.

| Name | Strings: notes |
|---|---|
| `standard` | 4: E1 A1 D2 G2 · 5: B0 E1 A1 D2 G2 · 6: E2 A2 D3 G3 B3 E4 · 7: B1 + the six · 8: F#1 B1 + the six |
| `drop-d` | 4: D1 A1 D2 G2 · 6: D2 A2 D3 G3 B3 E4 |
| `drop-a` | 5: A0 E1 A1 D2 G2 · 7: A1 + the six |
| `drop-e` | 8: E1 B1 + the six |
| `half-step-down`, `whole-step-down` | 4 to 8: `standard` minus 1 or 2 |
| `drop-c` | 6: C2 G2 C3 F3 A3 D4 |
| `dadgad`, `open-g`, `open-d`, `open-e` | 6: D2 A2 D3 G3 A3 D4 · D2 G2 D3 G3 B3 D4 · D2 A2 D3 F#3 A3 D4 · E2 B2 E3 G#3 B3 E4 |

Rules for `create`: notes given without a number of strings set the number. A name without a number means 6 strings; if the name doesn't exist
for that number, the error names the numbers it does exist for. A number that contradicts the notes is an error.

## Codes for messages

| Code | When |
|---|---|
| `default_instrument` | strings, tuning or capo not given; says what was assumed |
| `no_sound`, `no_picture` | the file has none |
| `picture_not_used` | the file has a picture, and `--video` wasn't given |
| `sound_ends_early` | decoded sound ends more than 0.5 s before the file does |
| `picture_ends_early` | with `--video`: the picture could be read only up to a point more than 0.5 s before the end |
| `unclear_attacks` | attacks without a clear pitch, with their number |
| `out_of_range` | notes the instrument can't play, with number and lowest and highest pitch; check tuning and capo |
| `no_free_string` | notes in a chord for which no string was left |
| `no_notes` | nothing found |
