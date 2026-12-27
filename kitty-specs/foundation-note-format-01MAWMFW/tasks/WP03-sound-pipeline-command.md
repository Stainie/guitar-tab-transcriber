---
work_package_id: WP03
title: Media, sound, pipeline and command
dependencies:
- WP01
- WP02
requirement_refs:
- FR-001
- FR-002
- FR-007
- NFR-003
planning_base_branch: feature/foundation-note-format
merge_target_branch: feature/foundation-note-format
branch_strategy: Planning artifacts for this feature were generated on feature/foundation-note-format. During /spec-kitty.implement this WP may branch from a dependency-specific base, but completed changes must merge back into feature/foundation-note-format unless the human explicitly redirects the landing branch.
subtasks:
- T010
- T011
- T012
- T013
- T014
agent: "claude"
shell_pid: "134660"
history:
- timestamp: '2026-12-27T22:05:00Z'
  agent: claude
  action: Written in the tasks step
authoritative_surface: src/pipeline.py
execution_mode: code_change
owned_files:
- main.py
- src/pipeline.py
- src/media.py
- src/audio/extractor.py
- src/audio/pitch_detector.py
- src/audio/onset_detector.py
- tests/test_media.py
- tests/test_command.py
- tests/audio/test_extractor.py
- tests/audio/test_pitch_detector.py
- tests/test_pipeline.py
tags: []
---
# WP03: Media, sound, pipeline and command

**Decisions:** 5, 6, 9 to 12.

## Outcome

`python main.py song.mp4` works, from sound alone, for every kind of file, and says what it did and didn't do.

## Subtasks

- **T010 `src/media.py`:** `probe(path) -> MediaInfo` with ffprobe: duration, whether there is sound and a picture, and when each starts relative to the file's own start. A cover
  image in an audio file is not a picture. `MediaError` with one clear sentence for a missing file, a file ffmpeg can't read, or ffmpeg that isn't installed.
- **T011 `src/audio/extractor.py`, rewritten:** `extract(path, info) -> (samples, rate)`, mono float32 at 22,050 Hz from an ffmpeg pipe, second 0 = start of the file: silence in front
  when the sound starts later (`aresample=async=1:first_pts=0`; check that it does what is meant). Keep the normalising. No pydub, no temporary files.
- **T012 `src/audio/pitch_detector.py`:** same result as today, in pieces (decision 10): resample and pad once as `crepe.core.get_activation` does, call it with `center=False` on pieces of
  about 30 s cut on frame borders, join the activations, then `crepe.core.to_viterbi_cents` once. Keep model, step and the 0.5 threshold. Import crepe inside the method. Look at the source in
  `venv/lib/python3.10/site-packages/crepe/core.py`. `onset_detector.py`: import librosa inside the method if that saves time at start; nothing else.
- **T013 `src/pipeline.py`, rewritten:** `TranscriptionPipeline(profile=None, use_video=False)` with replaceable pitch and onset detectors for tests; `process(path) -> NoteFile`. Steps: probe, extract,
  detect, `notes_from_pitch`, `place_notes`, messages by the codes in `data-model.md`. `made_by` names the program (`VERSION = "0.1.0"`), the CREPE model with the package's version, and librosa.
  With `use_video` and a picture: `from src.video.analysis import add_picture` at that moment, then
  `notes, messages, makers = add_picture(path, info, notes, profile)`; it gets notes with positions and returns notes with positions. WP04 writes that module; test the call with a stand-in.
- **T014 `main.py`, rewritten** to `contracts/cli.md`, `default_instrument` message included. `--help` must not load librosa or TensorFlow. Keep TensorFlow's chatter off the screen.

## Acceptance

1. Generated files (ffmpeg's `sine` and `testsrc`): audio only, video with sound, video without sound, sound that starts 0.5 s late, sound that ends early, an MP3 with a cover, a text file named `.mp4`, a
   missing file. For each the messages, files and exit code of the contract, without traceback -> tests with a stand-in pitch detector.
2. The late sound comes out late: a click at a known place is found within 20 ms on the file's clock -> test.
3. Importing `src.pipeline` and running `main.py --help` load no TensorFlow, MediaPipe or OpenCV -> test in a subprocess.
4. The pieces for CREPE are cut right: with a stand-in for the model, joined pieces equal one whole, for lengths just under, on and over a border -> test. The real comparison is a heavy run: do it once
   on a demo clip through `heavy.sh --need 1800` with a piece length of 2 s against `crepe.predict`, and report the largest difference.
5. Strings, tuning and capo reach the output: `--strings 7 --tuning drop-a --capo 2` shows in the tab's header, in the profile and in the positions -> test.
6. All three demo clips finish with exit code 0 through `heavy.sh --need 1800`; report the number of notes and the peak memory. Before this mission: 35, 43 and 8 notes.
7. Tests that need ffmpeg fail, not skip, when it isn't there: the program needs it too.

8. `tests/test_pipeline.py` came with the CI workflow (main, 97b9b90) and is marked `heavy`: GitHub runs it with the real models. Rewrite its first test for the new
   interface (two plucked notes give pitches 45 and 50, and both show in the tab) and keep the second. Light tests of the pipeline go into `tests/test_pipeline_parts.py`. Run the heavy ones once:
   `heavy.sh --need 1800 <python> -m pytest -q -m heavy`.

## Not in scope

Better detection; `src/video`, `src/fusion`, `config/` (WP04); requirements and README (WP05).

## Common to every package

- Read first, in `kitty-specs/foundation-note-format-01MAWMFW/`: `data-model.md` and `contracts/cli.md` (they are binding), and the rows of
  `research.md` named above. Where this page and they differ, they win; report it.
- Python: `<clone>/venv/bin/python`, run from the worktree's root: `<python> -m pytest -q tests`.
  `venv/` is shared: install or remove nothing. `python -m pytest` puts the root on the import path; no `pytest.ini`, `pyproject.toml` or `conftest.py` in the root.
- Unique names for test files over all folders; no `__init__.py` in `tests/`. Tests import no TensorFlow, MediaPipe or crepe, and need no demo clip or network.
- Change only the files listed under `owned_files`. Commit on the lane branch; don't push; no `spec-kitty` commands; nothing under `kitty-specs/`.
- Attribution line for commits: `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`

## Activity Log

- 2026-12-27T22:33:03Z – claude – shell_pid=83728 – Started implementation via action command
- 2026-12-27T22:39:02Z – claude – shell_pid=83728 – 494 tests pass; demo clips 35/43/8 notes
- 2026-12-27T22:39:03Z – claude – shell_pid=96493 – Started review via action command
- 2026-12-27T22:44:40Z – claude – shell_pid=96493 – Moved to planned
- 2026-12-27T22:44:43Z – claude – shell_pid=105830 – Started implementation via action command
- 2026-12-27T22:53:21Z – claude – shell_pid=105830 – Findings 1 to 5 fixed, 512 tests pass
- 2026-12-27T22:53:23Z – claude – shell_pid=134660 – Started review via action command
- 2026-12-27T22:56:09Z – claude – shell_pid=134660 – Review 2 passed; its last finding fixed
- 2026-12-27T23:48:02Z – claude – shell_pid=134660 – Merged as 77c83cc | Done override: Merged into feature/foundation-note-format as 77c83cc
