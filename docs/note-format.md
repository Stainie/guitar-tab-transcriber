# The note file, version 1

A note file says which notes are played in a recording, when, and where on the neck. The program writes one for every
file it transcribes (`<name>.notes.json`); an editor, a training set or a score can read it, and you can write one by
hand. It is JSON in UTF-8.

## Example

A 4-string bass in standard tuning with a capo on fret 2:

```json
{
  "format": "guitar-tab-notes",
  "version": 1,
  "made_by": [{"name": "by hand", "version": "1"}],
  "source": {"name": "bass-line.mp4", "duration": 8.0},
  "profile": {"tuning": [28, 33, 38, 43], "capo": 2, "frets": 20, "name": "standard"},
  "messages": [{"code": "no_picture", "text": "The file has no picture."}],
  "notes": [
    {"onset": 0.5, "offset": 1.0, "pitch": 35, "string": 1, "fret": 0, "confidence": 0.91, "origin": "audio",
     "alternatives": [{"string": 0, "fret": 5}]},
    {"onset": 1.0, "offset": 1.5, "pitch": 38, "string": 1, "fret": 3},
    {"onset": 1.0, "offset": 2.25, "pitch": 47, "string": 3, "fret": 2},
    {"onset": 2.5, "offset": 3.0, "pitch": 26}
  ]
}
```

The first note is fret 0 on string 1. String 1 is the A string (MIDI 33), the capo adds 2 and the fret adds 0, so the
note sounds as 35, a B1. The last note is lower than anything this instrument can play, so it has no string and fret.

## How strings and frets count

- **String 0 is the lowest-pitched string**, and the numbers go up with the pitch. Guitarists count the other way
  round: their "string 1" is the highest. On a 6-string guitar their string 6 is string 0 here.
- **Frets count from the capo**, as in a printed tab. Fret 0 is the open string, held by the capo if there is one.
- **Pitch is a MIDI number** as it sounds: 69 is the A at 440 Hz, 40 is the low E of a guitar. So

  `pitch = tuning[string] + capo + fret`

- **The tuning is given without the capo.** A guitar in standard tuning with a capo on 3 still has
  `[40, 45, 50, 55, 59, 64]`.

## Fields

No other field is allowed, anywhere, and no field may be there twice in one object. An optional field with nothing to
say is left out, not set to `null`; an empty `messages` or `alternatives` list is allowed and means the same as leaving
it out. A whole number is written without a decimal point (`5`, not `5.0`), and `true`, `false`, `NaN` and `Infinity`
are not numbers.

| Field | Required | Rule |
|---|---|---|
| `format` | yes | `"guitar-tab-notes"` |
| `version` | yes | `1` |
| `made_by` | yes | a list with at least one `{"name", "version"}`, both text and not empty: the program and models that made the notes. By hand, say so |
| `source.name` | yes | the recording's file name, without folders (no `/` or `\`), not empty |
| `source.duration` | yes | length of the recording in seconds, above 0 |
| `profile.tuning` | yes | 4 to 8 whole MIDI numbers (0 to 127), the open strings without capo, string 0 first; never going down |
| `profile.capo` | yes | whole number, 0 for none, below `frets`; it covers all strings |
| `profile.frets` | yes | whole number, the frets on the neck, counted from the nut, 1 to 36 |
| `profile.name` | no | text for people, such as the name of the tuning; not empty |
| `messages` | no | a list of `{"code", "text"}`, both text and not empty: what the reader should know about this transcription. Any code is allowed; the program's own are below |
| `notes` | yes | a list, in any order; may be empty |

And in each note:

| Field | Required | Rule |
|---|---|---|
| `onset`, `offset` | yes | seconds from the start of the file; `0 <= onset < offset <= duration` |
| `pitch` | yes | whole MIDI number from 0 to 127, as it sounds, capo included |
| `string`, `fret` | both or neither | whole numbers; `0 <= string <` number of strings; `0 <= fret <= frets - capo`; `pitch = tuning[string] + capo + fret` |
| `confidence` | no | 0 to 1. Absent means it was not measured |
| `origin` | no | `"audio"`, `"video"` or `"both"`: where the program found it. Absent means the program didn't, so a person did |
| `alternatives` | no | other places for the same pitch, not necessarily all, a list of `{"string", "fret"}` with the rules above; none twice, not the note's own; only a note that has a string and fret can have any |

Between notes: two notes on one string don't overlap; the next may start exactly where the one before it ends. A chord is several notes, each on its own string.

Times may be off by 0.001 s before that counts: an `onset` of -0.001, an `offset` 0.001 past the duration or two notes
on a string overlapping by 0.001 are accepted. The check rounds times to 4 decimals before it compares them, and lets
0.0001 more pass for that. The `offset` must still be after the `onset`, by however little. The program writes times
with 4 decimals.

## Message codes

What the program itself writes. `text` says it in words, with the numbers.

| Code | Meaning |
|---|---|
| `default_instrument` | strings, tuning or capo wasn't given and was assumed |
| `no_sound`, `no_picture` | the file has none |
| `picture_not_used` | the file has a picture, but `--video` wasn't given |
| `sound_ends_early`, `picture_ends_early` | it stops, or can't be used, more than 0.5 s before the end of the file |
| `unclear_attacks` | attacks were heard without a clear pitch |
| `out_of_range` | the instrument can't play some of the notes |
| `no_free_string` | a chord has more notes than there were strings left for them |
| `no_notes` | nothing was found |

## Tunings by name

A file stores numbers. The names below are what the program accepts in place of them, and depend on the number of
strings. Notes are listed from low to high; `C4` is MIDI 60.

| Name | Strings: notes |
|---|---|
| `standard` | 4: E1 A1 D2 G2; 5: B0 E1 A1 D2 G2; 6: E2 A2 D3 G3 B3 E4; 7: B1 and the six; 8: F#1 B1 and the six |
| `drop-d` | 4: D1 A1 D2 G2; 6: D2 A2 D3 G3 B3 E4 |
| `drop-a` | 5: A0 E1 A1 D2 G2; 7: A1 and the six |
| `drop-e` | 8: E1 B1 and the six |
| `half-step-down` | 4 to 8: `standard`, every string 1 lower |
| `whole-step-down` | 4 to 8: `standard`, every string 2 lower |
| `drop-c` | 6: C2 G2 C3 F3 A3 D4 |
| `dadgad` | 6: D2 A2 D3 G3 A3 D4 |
| `open-g` | 6: D2 G2 D3 G3 B3 D4 |
| `open-d` | 6: D2 A2 D3 F#3 A3 D4 |
| `open-e` | 6: E2 B2 E3 G#3 B3 E4 |

## Check a file

From the root of the repository:

```sh
python -m src.notes song.notes.json
```

A valid file gives `valid: 35 notes` and exit code 0. Otherwise every violation is printed with its place, such as
`notes[3].fret: 25 is above the last fret, 22` (exit code 1); `notes[3]` is the fourth note in the file. A file that is
missing, isn't JSON or has a field twice in one object gives exit code 2; for the last, the error names the field.

## Not possible yet

- **Bends** and other changes of pitch within a note.
- **A partial capo**, over some of the strings only.
- **Re-entrant tunings**, where a string is lower than the one before it, such as the usual ukulele tuning or Nashville
  tuning.
