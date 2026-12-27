---
work_package_id: WP02
title: Notes from a pitch track, mapper and text tab
dependencies:
- WP01
requirement_refs:
- FR-006
- FR-008
- NFR-001
planning_base_branch: feature/foundation-note-format
merge_target_branch: feature/foundation-note-format
branch_strategy: Planning artifacts for this feature were generated on feature/foundation-note-format. During /spec-kitty.implement this WP may branch from a dependency-specific base, but completed changes must merge back into feature/foundation-note-format unless the human explicitly redirects the landing branch.
subtasks:
- T006
- T007
- T008
- T009
agent: "claude"
shell_pid: "76757"
history:
- timestamp: '2026-12-27T22:05:00Z'
  agent: claude
  action: Written in the tasks step
authoritative_surface: src/transcription/
execution_mode: code_change
owned_files:
- src/audio/note_events.py
- src/transcription/**
- tests/audio/test_note_events.py
- tests/transcription/**
tags: []
---
# WP02: Notes from a pitch track, mapper and text tab

**Risk path:** mapping between pitch, string, tuning and capo. **Decisions:** 5 to 8.

## Outcome

Exact pitches in, the same pitches out, each with a place on the neck that a hand can reach, for any supported instrument. The text tab shows every note.
`src/pipeline.py` still calls the old interfaces and breaks; WP03 replaces it. That is expected.

## Subtasks

- **T006 `src/audio/note_events.py`:** `notes_from_pitch(frequencies, confidences, times, onsets, end) -> (list[Note], int)`. Takes over the first pass of the old
  `GuitarMapper.map_to_guitar` (`src/transcription/guitar_mapper.py`) unchanged in meaning: from each attack to the next, median frequency and mean confidence of the frames in between.
  The pitch becomes the nearest MIDI number. The last note ends at `end`. The second value counts attacks without a clear pitch. Notes carry `origin="audio"` and no position.
- **T007 `src/transcription/guitar_mapper.py`, rewritten:** `place_notes(notes, profile) -> list[Note]`. Fills `string`, `fret` and `alternatives` (all other places for that pitch);
  never changes a pitch or an onset. A pitch outside the instrument keeps no position. Notes that start within 30 ms of the one before are a chord (changed after review, see `contracts/cli.md`): different strings, and as many of them placed as
  possible. One search over the whole piece (dynamic programming over the groups) that weighs low frets against movement of the hand; open strings don't move the
  hand; fretted notes of a chord lie within 4 frets when that can be done. When a later note takes a string that still rings, the earlier note ends there.
  Constants stand at the top with one line of reason each, and the comment that they aren't tuned. Work and memory stay in proportion to the number of notes: limit the number of
  candidates per chord. A note that arrives with a position is placed again.
- **T008 `src/transcription/tab_generator.py`, rewritten:** `render_tab(note_file) -> str`, exactly as in `contracts/cli.md`, "The text tab". No class, no printing.
- **T009** Remove what these two files no longer use. `config/guitar_config.py` belongs to WP04.

## Acceptance

1. Every string and fret of every named tuning for 4 to 8 strings, capo 0 to 7, given to `place_notes` as single notes: pitch unchanged, position valid, `NoteFile` check without
   violations -> test. Also the whole neck as one long scale, up and down (SC-2).
2. The 28 positions that were wrong before (standard tuning, MIDI 73 and up) are named in a test of their own.
3. An open E chord, a barre F and a full 8-string chord as simultaneous notes: all placed, all on different strings, fretted notes within 4 frets -> test.
4. A riff that can only be played on the lowest string stays there, whatever the rest of the piece does -> test.
5. 5,000 random notes with chords, on 4, 6 and 8 strings: under 5 s, and the check finds nothing -> test with a fixed seed.
6. Every note in the file is in the tab: random dense notes; the test reads the numbers back from the text, per string and in order, and compares -> test. Also: two numbers in one column block
   never touch; no line over 80 characters; a scale of two-digit frets at 12 notes a second.
7. The tab for 4 and 8 strings, a capo, an empty file with messages, and notes out of range look as in the contract -> tests against written-out text.
8. `notes_from_pitch`: a steady tone with two attacks, silence, an attack without a pitch -> tests with a known answer.

## Not in scope

Better detection of pitches or attacks; fingerings with finger numbers; rhythm or bars.

## Common to every package

- Read first, in `kitty-specs/foundation-note-format-01MAWMFW/`: `data-model.md` and `contracts/cli.md` (they are binding), and the rows of
  `research.md` named above. Where this page and they differ, they win; report it.
- Python: `<clone>/venv/bin/python`, run from the worktree's root: `<python> -m pytest -q tests`.
  `venv/` is shared: install or remove nothing. `python -m pytest` puts the root on the import path; no `pytest.ini`, `pyproject.toml` or `conftest.py` in the root.
- Unique names for test files over all folders; no `__init__.py` in `tests/`. Tests import no TensorFlow, MediaPipe or crepe, and need no demo clip or network.
- Change only the files listed under `owned_files`. Commit on the lane branch; don't push; no `spec-kitty` commands; nothing under `kitty-specs/`.
- Attribution line for commits: `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`

## Activity Log

- 2026-12-27T22:17:06Z – claude – shell_pid=73070 – Started implementation via action command
- 2026-12-27T22:23:10Z – claude – shell_pid=73070 – 423 tests pass
- 2026-12-27T22:23:12Z – claude – shell_pid=76757 – Started review via action command
- 2026-12-27T22:33:16Z – claude – shell_pid=76757 – Review 2 passed
- 2026-12-27T23:48:01Z – claude – shell_pid=76757 – Merged as 77c83cc | Done override: Merged into feature/foundation-note-format as 77c83cc
