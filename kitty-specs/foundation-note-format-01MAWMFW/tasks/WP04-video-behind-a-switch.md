---
work_package_id: WP04
title: Video and fusion behind --video
dependencies:
- WP03
requirement_refs:
- FR-003
- FR-007
- NFR-003
planning_base_branch: feature/foundation-note-format
merge_target_branch: feature/foundation-note-format
branch_strategy: Planning artifacts for this feature were generated on feature/foundation-note-format. During /spec-kitty.implement this WP may branch from a dependency-specific base, but completed changes must merge back into feature/foundation-note-format unless the human explicitly redirects the landing branch.
subtasks:
- T015
- T016
- T017
- T018
agent: "claude"
shell_pid: "159865"
history:
- timestamp: '2026-12-27T22:05:00Z'
  agent: claude
  action: Written in the tasks step
authoritative_surface: src/video/
execution_mode: code_change
owned_files:
- src/video/**
- src/fusion/**
- config/**
- tests/video/**
- tests/fusion/**
tags: []
---
# WP04: Video and fusion behind --video

**Decisions:** 12 to 14. Read constraint C-002 in `spec.md`: the heuristics aren't improved, only fed with the right instrument and stopped from inventing.

## Outcome

`--video` runs the old video and fusion code over the whole file, with bounded memory, for the instrument that was given, and returns notes that pass the check.

## Subtasks

- **T015 `src/video/frame_extractor.py`:** a generator instead of a list, no limit on frames, time from the file (`CAP_PROP_POS_MSEC` plus the picture's own start from `MediaInfo`), not
  `frame / fps`; choose frames by that time, so that a variable frame rate works. Check what OpenCV subtracts before you add a start time.
- **T016 `src/video/analysis.py`:** `add_picture(path, info, notes, profile) -> (notes, messages, makers)`. Move the loop of the old `_process_video` there (`git show b4362f6:src/pipeline.py`), one frame at a time,
  including the debug pictures behind an argument `debug_dir=None`. Then fusion and the position optimiser, then translate to `Note`: pitch from string and fret; origin `audio`, `video` or `both` from
  `source`; `confidence` only CREPE's own; a note without a length ends at the next note, at the latest at the end of the file; overlaps on one string are cut as in decision 8; impossible places are dropped. No sound in the file: notes
  from the picture alone. Message `picture_ends_early` when needed.
- **T017 The instrument:** `FingerMapper`, `FretboardDetector`, `StringStateDetector`, `MultimodalFusion`, `PositionOptimizer` and `ConfidenceScorer` get the profile. No fixed 6, 5, 22, tuning or string names
  in `src/video` and `src/fusion`. Open strings include the capo; a fret seen in the picture counts from the nut, so subtract the capo and drop what lies behind it. Labels on the picture come from the
  profile, with the same index as the notes (decision 14). `config/guitar_config.py` keeps only thresholds of the video part.
- **T018 Invented numbers (decision 13):** the constants 0.9 and 5.0 go; the scorer averages over the factors that were measured. `get_fusion_stats` goes when nothing uses it.

## Acceptance

1. A generated video of 60 s, and one with a variable frame rate: frames come one at a time with times that match the file within 20 ms; the generator holds one frame -> test.
2. A stand-in for hands and fretboard, given to `add_picture`: 4, 6 and 8 strings, capo 0 and 3, results pass the check, origins right -> test.
3. String labels in the drawing follow the profile and match the note index -> test.
4. `git grep` finds no fixed number of strings, tuning or names in `src/` outside `src/notes` -> report the command and what is left.
5. One heavy run on the demo video with `--video` through `heavy.sh --need 2200`: exit code 0, whole clip analysed, number of notes and peak memory. Report the numbers; don't tune anything.
6. Tests use OpenCV but no MediaPipe: import MediaPipe only when hands are tracked.

## Not in scope

Finding the neck or fingers better, new weights, orientation of the neck, the new MediaPipe interface.

## Common to every package

- Read first, in `kitty-specs/foundation-note-format-01MAWMFW/`: `data-model.md` and `contracts/cli.md` (they are binding), and the rows of
  `research.md` named above. Where this page and they differ, they win; report it.
- Python: `<clone>/venv/bin/python`, run from the worktree's root: `<python> -m pytest -q tests`.
  `venv/` is shared: install or remove nothing. `python -m pytest` puts the root on the import path; no `pytest.ini`, `pyproject.toml` or `conftest.py` in the root.
- Unique names for test files over all folders; no `__init__.py` in `tests/`. Tests import no TensorFlow, MediaPipe or crepe, and need no demo clip or network.
- Change only the files listed under `owned_files`. Commit on the lane branch; don't push; no `spec-kitty` commands; nothing under `kitty-specs/`.
- Attribution line for commits: `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`

## Activity Log

- 2026-12-27T22:56:11Z – claude – shell_pid=141572 – Started implementation via action command
- 2026-12-27T23:05:16Z – claude – shell_pid=141572 – 551 tests pass
- 2026-12-27T23:05:18Z – claude – shell_pid=159865 – Started review via action command
- 2026-12-27T23:16:05Z – claude – shell_pid=159865 – Approved in review 1; its four findings fixed in 0f497d7
- 2026-12-27T23:48:04Z – claude – shell_pid=159865 – Merged as 77c83cc | Done override: Merged into feature/foundation-note-format as 77c83cc
