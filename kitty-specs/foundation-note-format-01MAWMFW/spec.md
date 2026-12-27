# Foundation: a working command, an instrument profile and one note format

**Mission:** foundation-note-format-01MAWMFW
**Status:** Spec agreed 2026-12-27, not planned
**Created:** 2026-12-27
**Depends on:** nothing. **Blocks:** every other mission.

## Overview

The prototype has parts for audio, video and fusion, but no part agrees with the next on what a note is, and the command
that should tie them together doesn't run. This mission makes a small, solid base: one command that works, one description of
the instrument, one note format that every later part reads and writes, and tests that fail when something breaks. It
improves no accuracy. It makes accuracy work possible.

### What is wrong today (checked on 2026-12-27, commit f7a68e8)

| # | Finding | Where |
|---|---|---|
| 1 | The command fails on every input: an audio file is opened as video (`RuntimeError`), and for a video the result dictionary is written as text (`TypeError`) | `main.py:19-24`, `src/pipeline.py:114` |
| 2 | Given exact pitches, the mapper still moves 28 of 138 fretboard positions down one or two octaves: everything from C#5 (MIDI 73) up, so nothing above fret 8 on the high E string can come out right | `src/transcription/guitar_mapper.py:81`, `:187-192` |
| 3 | The optimiser moves a riff played on the low E string (frets 5 to 8) to the A string whenever most of the piece sits there | `src/fusion/position_optimizer.py:147-226` |
| 4 | Six strings and standard tuning are fixed in at least five files; there is no capo | `guitar_mapper.py:55`, `tab_generator.py:53`, `multimodal_fusion.py:47`, `position_optimizer.py:29`, `confidence_scorer.py:157` |
| 5 | Detected string lines are numbered from the top of the picture and compared with a tuning numbered from the lowest pitch; the labels drawn on the picture use the opposite order | `fretboard_detector.py:307`, `:357`, `finger_mapper.py:199` |
| 6 | Video analysis stops after 200 frames (8 s at 25 fps) without saying so, and keeps all of them in memory (2.4 GB at peak) | `src/pipeline.py:204` |
| 7 | "Calibration quality" is the constant 0.9 and onset strength the constant 5.0; both feed the confidence | `src/pipeline.py:237`, `:128` |
| 8 | There are no tests: `tests/` is empty, `test_*.py` in the root are scripts that need the demo clip | repository root |

## User scenarios

1. **Transcribe a file.** A guitarist runs one command on a video or audio file and gets a tab file and a note file. A file
   without a picture, or without sound, gives a clear message and whatever can still be done.
2. **Say what the instrument is.** The guitarist gives the number of strings, the tuning (a name such as `drop-d`, or the
   notes) and the capo fret. The tab shows those strings, and frets are counted from the capo.
3. **Build the next part.** The developer of a new audio model, video tracker or player reads and writes the one note
   format, checks a file against it, and needs nothing from the other parts.

### Edge cases

Bass with 4 or 5 strings; guitar with 7 or 8; open and drop tunings; a capo with one string left out (not supported: say so);
a note below the lowest string; silence; an unreadable file; a tuning with the wrong number of notes; a 10-minute file.

## Requirements

### Functional

| ID | Requirement | Status |
|---|---|---|
| FR-001 | One command transcribes a video or audio file and writes the tab as text and the notes as a file in the note format | Agreed |
| FR-002 | The command takes number of strings (4 to 8), tuning and capo fret; without them it uses six strings, standard tuning, no capo, and says so in the output | Agreed |
| FR-003 | An instrument profile holds strings, tuning, capo and number of frets; every part that maps between pitch and position gets it as input | Agreed |
| FR-004 | A note has onset and offset in seconds, pitch, string, fret, confidence and origin (audio, video, both); it may carry alternative positions. String 0 is the lowest-pitched; frets count from the capo | Agreed |
| FR-005 | A note file holds the profile, the notes, the source file's duration, and the version of the format and of the parts that made it; a check reports every violation with its position | Agreed |
| FR-006 | The mapper keeps the pitch it is given. Octave correction, if any, is a separate step that is off by default | Agreed |
| FR-007 | A capability that is missing for an input (no picture, no sound, analysis cut short) is reported in the output, never silent | Agreed |
| FR-008 | The text tab uses the profile's strings and shows every note; two notes that would land on the same place move apart instead of one disappearing | Agreed |
| FR-009 | A registry lists every model and dataset in use with source, licence, permitted use and how to get it; it starts with the models used today | Agreed |

### Non-functional

| ID | Requirement | Threshold | Status |
|---|---|---|---|
| NFR-001 | The mapper is right for exact pitches | 100% of positions on every supported profile keep their pitch | Agreed |
| NFR-002 | Tests run without demo clips, network or GPU | whole suite under 60 s on the development machine; also on GitHub Actions | Agreed |
| NFR-003 | Memory does not grow with the length of the file | peak below 3 GB for a 3-minute video | Agreed |
| NFR-004 | Installation is repeatable | a fresh clone runs the tests with the documented commands | Agreed |

### Constraints

| ID | Constraint | Status |
|---|---|---|
| C-001 | Python 3.10; no CUDA; runs on 7 GB of memory | Fixed |
| C-002 | The heuristics in `src/video` and `src/fusion` aren't improved here: later missions replace them. They may be switched off by default | Fixed |
| C-003 | The repository is public: no media, datasets, weights or personal notes | Fixed |

## Success criteria

- SC-1: the command finishes on all three demo clips and on a file without a picture, with exit code 0.
- SC-2: a scale over the whole neck, given as exact pitches, comes back unchanged for 4, 6, 7 and 8 strings, standard and drop
  tunings, and capo 0 to 7.
- SC-3: a second developer can write a valid note file from the documentation alone.

## Assumptions

- Audio-only is the default until the video part has proven its value: on the demo clip it now adds two wrong notes and
  changes nothing else.
- Unused dependencies (aubio, music21, scikit-image) go. aubio is GPL-3.0, which matters for the licence choice.

## Local first

Everything here runs on the development machine. No account, no key, no upload. Automatic tests on GitHub are free for a public
repository and need no secret.

## Open decisions (owner)

- **Licence of the repository.** It has none, so nobody may reuse it. Default: decide before the first outside
  contributor; until then avoid copyleft dependencies so that every choice stays open.

## Out of scope

Better pitch detection, better tracking, new output formats, a web page.
