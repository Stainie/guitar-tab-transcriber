# Implementation plan: foundation, a working command, an instrument profile and one note format

**Branch**: `feature/foundation-note-format` (planning base and merge target; the pull request goes to `main`)
**Date**: 2026-12-27 | **Spec**: [spec.md](spec.md) | **Decisions**: [research.md](research.md)

## Summary

A small package `src/notes` becomes the centre: the instrument profile, the note, the note file and its check. Everything else
reads or writes that. The mapper keeps every pitch, the text tab shows every note, and `main.py` runs from sound alone by default.
The old video and fusion code stays behind `--video`, gets the profile and streams its frames, and is otherwise left as it is.

## Technical context

**Language**: Python 3.10. **Run-time parts**: numpy, scipy, librosa, crepe with TensorFlow 2.15, ffmpeg and ffprobe; for `--video` also
OpenCV and MediaPipe. **Storage**: files (JSON and text). **Tests**: pytest; no TensorFlow, MediaPipe, network or demo clips.
**Target**: the development machine (12 cores, 7 GB, no CUDA) and GitHub Actions. **Type**: one command-line program.
**Limits**: suite under 60 s; under 3 GB for a 3-minute video.

## Charter check

No charter in this project; the rules are in `.claude/skills/tab-domain/SKILL.md`. Skipped.

## Structure

```text
main.py                          the command: arguments, messages, exit codes
src/media.py                     what is in a file: duration, sound, picture, start times (ffprobe)
src/notes/instrument.py          InstrumentProfile: tunings, capo, frets, pitch <-> position
src/notes/notefile.py            Note, NoteFile, read, write, check
src/notes/__main__.py            python -m src.notes FILE   checks a note file
src/audio/extractor.py           sound from a file, on the file's own clock (ffmpeg)
src/audio/pitch_detector.py      CREPE, in pieces
src/audio/onset_detector.py      unchanged
src/audio/note_events.py         pitch track + attacks -> notes without position
src/transcription/guitar_mapper.py   notes -> notes with string and fret; never changes a pitch
src/transcription/tab_generator.py   NoteFile -> text
src/pipeline.py                  runs it; heavy parts are imported when used
src/video/analysis.py            the old per-frame loop, streaming, behind --video
src/video/*, src/fusion/*        get the profile; otherwise as they are (C-002)
config/guitar_config.py          only the thresholds of src/video
data_registry/*.yaml             models in use, with licence
docs/note-format.md              the note format for other developers
tests/                           mirrors src/
```

## Work packages

One lane, in this order: every package uses the one before it.

| WP | What | Requirements |
|---|---|---|
| 01 | Instrument profile, note format, check, documentation | FR-003, FR-004, FR-005; SC-3 |
| 02 | Notes from a pitch track, mapper, text tab | FR-006, FR-008; NFR-001; SC-2 |
| 03 | Media, sound, pipeline, command | FR-001, FR-002, FR-007; NFR-003; SC-1 |
| 04 | Video and fusion behind `--video`, with profile and streaming | FR-003, FR-007; NFR-003 |
| 05 | Repeatable install, registry, documentation, clean-up; adapts the workflow that came with 97b9b90 | FR-009; NFR-002, NFR-004 |

## How it is proven

| Criterion | Proof |
|---|---|
| SC-1 | `main.py` on the three demo clips and on a generated sound file, exit code 0; done by the main session |
| SC-2, NFR-001 | Test over every position of every supported profile, capo 0 to 7 |
| SC-3 | The example in `docs/note-format.md` is extracted and checked by a test; a fresh agent writes a file from that document alone |
| NFR-002 | Suite timed here; GitHub Actions after the first push |
| NFR-003 | Peak memory on the demo clip looped to 3 minutes, without and with `--video` |
| NFR-004 | A fresh clone and a fresh environment run the documented commands |
