---
work_package_id: WP01
title: Instrument profile and note format
dependencies: []
requirement_refs:
- FR-003
- FR-004
- FR-005
planning_base_branch: feature/foundation-note-format
merge_target_branch: feature/foundation-note-format
branch_strategy: Planning artifacts for this feature were generated on feature/foundation-note-format. During /spec-kitty.implement this WP may branch from a dependency-specific base, but completed changes must merge back into feature/foundation-note-format unless the human explicitly redirects the landing branch.
base_branch: kitty/mission-foundation-note-format-01MAWMFW
base_commit: fa91842eedc5b1913bb87b0344b07b10dc302655
created_at: '2026-12-27T22:03:24.012303+00:00'
subtasks:
- T001
- T002
- T003
- T004
- T005
shell_pid: "70930"
agent: "claude"
history:
- timestamp: '2026-12-27T22:05:00Z'
  agent: claude
  action: Written in the tasks step
authoritative_surface: src/notes/
execution_mode: code_change
owned_files:
- src/notes/**
- tests/notes/**
- docs/note-format.md
tags: []
---
# WP01: Instrument profile and note format

**Risk path:** note format, string and capo mapping. **Decisions:** 1 to 5, 8.

## Outcome

One package, `src/notes`, says what an instrument, a note and a note file are. Every later part imports it, and it imports nothing but the
standard library. Somebody who has only `docs/note-format.md` can write a valid file.

## Subtasks

- **T001 `src/notes/instrument.py`:** `Position`, `InstrumentProfile` and `create` as in `data-model.md`, with the named tunings. Errors are an
  `InstrumentError(ValueError)` with one sentence a guitarist understands: too few or many strings, unknown name (list the names for that number of strings),
  a name that exists only for other numbers, wrong number of notes, a note without octave (give an example), a tuning that goes down, a capo at or above the last
  fret, a negative capo. `positions(pitch)` goes from string 0 up. `string_names()`: C C# D Eb E F F# G Ab A Bb B, string 0 first, open strings without capo.
- **T002 `src/notes/notefile.py`, the check:** `check(data) -> list[Violation]` on plain parsed JSON. It never raises, whatever it gets (a list, a number,
  missing parts, text for numbers), reports every violation with its place, and doesn't bury one mistake under follow-ups: with a broken profile, skip the rules that need it.
- **T003 The dataclasses, `read` and `write`:** as in `data-model.md`. Times are written with 4 decimals; rounding must not make a valid file invalid.
  `read` turns `NaN` and `Infinity` in the text into violations and names the file in its error. `write` checks first and writes nothing if the check fails.
- **T004 `src/notes/__main__.py`:** `python -m src.notes FILE`, exit codes as in `contracts/cli.md`.
- **T005 `docs/note-format.md`:** for a developer who doesn't know this project: what it is for, one complete example (bass or 7 strings with a capo, so that the
  rule for pitch shows), every field with its rule, how string numbers and capo count (people count the other way round), the named tunings, how to check a file, what is
  not possible yet (bends, partial capo, re-entrant tunings). Repeat the rules there; don't link into `kitty-specs/`.

## Acceptance

1. For 4 to 8 strings, every named tuning, capo 0 to 7 and every string and fret: `pitch_at` equals open string + capo + fret, and `positions(pitch)` contains that
   position and only positions with that pitch -> parametrised test that computes the expected pitch from note names by itself, not through the code under test.
2. Each rule in the table of `data-model.md` has a test with a file that breaks only that rule and expects its place in the report.
3. Several violations in one file are all reported -> test.
4. `write` then `read` gives the same `NoteFile`, also with a note without position, without confidence and without origin -> test.
5. The example in `docs/note-format.md` passes the check -> test that takes the JSON block out of the document.
6. The command gives exit codes 0, 1 and 2 -> test.

## Not in scope

The mapper, the text tab, anything that uses the format; reading other formats; a JSON Schema file.

## Common to every package

- Read first, in `kitty-specs/foundation-note-format-01MAWMFW/`: `data-model.md` and `contracts/cli.md` (they are binding), and the rows of
  `research.md` named above. Where this page and they differ, they win; report it.
- Python: `<clone>/venv/bin/python`, run from the worktree's root: `<python> -m pytest -q tests`.
  `venv/` is shared: install or remove nothing. `python -m pytest` puts the root on the import path; no `pytest.ini`, `pyproject.toml` or `conftest.py` in the root.
- Unique names for test files over all folders; no `__init__.py` in `tests/`. Tests import no TensorFlow, MediaPipe or crepe, and need no demo clip or network.
- Change only the files listed under `owned_files`. Commit on the lane branch; don't push; no `spec-kitty` commands; nothing under `kitty-specs/`.
- Attribution line for commits: `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`

## Activity Log

- 2026-12-27T22:03:25Z – claude – shell_pid=63968 – Assigned agent via action command
- 2026-12-27T22:06:55Z – claude – shell_pid=63968 – 339 tests pass
- 2026-12-27T22:06:57Z – claude – shell_pid=66559 – Started review via action command
- 2026-12-27T22:10:00Z – claude – shell_pid=68460 – Started implementation via action command
- 2026-12-27T22:10:18Z – claude – shell_pid=68460 – Moved to planned
- 2026-12-27T22:10:20Z – claude – shell_pid=68746 – Started implementation via action command
- 2026-12-27T22:14:02Z – claude – shell_pid=68746 – Findings 1 to 5 fixed, 358 tests pass
- 2026-12-27T22:14:04Z – claude – shell_pid=70930 – Started review via action command
- 2026-12-27T22:17:04Z – claude – shell_pid=70930 – Review 2 passed
- 2026-12-27T23:47:59Z – claude – shell_pid=70930 – Merged as 77c83cc | Done override: Merged into feature/foundation-note-format as 77c83cc
