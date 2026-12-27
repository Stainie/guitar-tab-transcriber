---
work_package_id: WP05
title: Install, registry, documentation and clean-up
dependencies:
- WP04
requirement_refs:
- FR-009
- NFR-002
- NFR-004
planning_base_branch: feature/foundation-note-format
merge_target_branch: feature/foundation-note-format
branch_strategy: Planning artifacts for this feature were generated on feature/foundation-note-format. During /spec-kitty.implement this WP may branch from a dependency-specific base, but completed changes must merge back into feature/foundation-note-format unless the human explicitly redirects the landing branch.
subtasks:
- T019
- T020
- T021
- T022
agent: "claude"
shell_pid: "200478"
history:
- timestamp: '2026-12-27T22:05:00Z'
  agent: claude
  action: Written in the tasks step
authoritative_surface: data_registry/
execution_mode: code_change
owned_files:
- requirements.txt
- requirements-dev.txt
- data_registry/**
- tests/test_registry.py
- README.md
- CLAUDE.md
- .claude/skills/tab-domain/SKILL.md
- test_fusion_phase3.py
- test_video_phase2.py
- debug_fusion.py
- diagnose_mapping.py
- validate_setup.py
tags: []
---
# WP05: Install, registry, documentation and clean-up

**Decisions:** 15 to 17, and "Licences" in `research.md`.

## Outcome

Somebody new clones, installs, tests and runs with what the README says, and sees which models are used under which licence.

## Subtasks

- **T019 Requirements:** `requirements.txt` has what `src/` and `main.py` import, pinned to the versions in `venv`; aubio, music21, scikit-image and pydub go, and whatever else nothing imports.
  `requirements-dev.txt`: only what the tests import (`opencv-python-headless`, PyYAML and pytest among them), same versions. `crepe` builds with `pkg_resources`, which new setuptools versions no longer have: the documented
  command must work anyway in a new environment; prove it. Make environments in the scratch folder named in your prompt, one at a time.
  **Since 97b9b90 on main** there are `constraints.txt` (all versions), `pyproject.toml` (pytest, ruff, `setuptools<81` for builds) and `.github/workflows/ci.yml`. Use them, don't make others: take the removed packages out of
  `constraints.txt`, together with what only they needed, and add what is missing (PyYAML, opencv-python-headless); both requirements files start with `-c constraints.txt`, so that a plain `pip install -r` is right; the `unit`
  job installs `requirements-dev.txt`, and ffmpeg when the runner has none. librosa 0.10.1 and crepe need `pkg_resources` while running too, so `setuptools<81` is a run-time requirement.
- **T020 `data_registry/`:** `README.md` with the fields, then `crepe.yaml` and `mediapipe-hands.yaml`. Fields: name, kind (model or dataset), used_for, version, origin, licence, licence_url, read_on, allows (use, training,
  published weights, commercial use: yes, no or unknown), credit, how_to_get, files with sha256, remarks. Unknown is an answer; don't guess. The facts are in `research.md`; the files are in the packages under
  `venv/lib/python3.10/site-packages`. `tests/test_registry.py`: every entry has every field, and every model that `src/` loads has an entry.
- **T021 Clean-up:** remove the five scripts of decision 15.
- **T022 Documentation:** a new `README.md` (what it is, honest state, install, use, instruments, output, tests, licence), in plain English; no accuracy claim. `CLAUDE.md`: state of the code, table, commands and the lines about fixed tunings made true, no longer than now;
  the same for `.claude/skills/tab-domain/SKILL.md` where it names `config/guitar_config.py`.

## Acceptance

1. A fresh environment from `requirements-dev.txt` runs the whole suite, under 60 s -> report the time.
2. A fresh environment from `requirements.txt` runs `main.py` on a demo clip through `heavy.sh --need 1800` -> report.
3. `git grep -n` finds no mention of a removed file or package outside `kitty-specs/` -> report.
4. The registry test passes, and fails when an entry is removed -> try it.

## Not in scope

Entries for data that isn't used yet; new jobs in the workflow.

## Common to every package

- Read first, in `kitty-specs/foundation-note-format-01MAWMFW/`: `data-model.md` and `contracts/cli.md` (they are binding), and the rows of
  `research.md` named above. Where this page and they differ, they win; report it.
- Python: `<clone>/venv/bin/python`, run from the worktree's root: `<python> -m pytest -q tests`.
  `venv/` is shared: install or remove nothing. `python -m pytest` puts the root on the import path; no `pytest.ini`, `pyproject.toml` or `conftest.py` in the root.
- Unique names for test files over all folders; no `__init__.py` in `tests/`. Tests import no TensorFlow, MediaPipe or crepe, and need no demo clip or network.
- Change only the files listed under `owned_files`. Commit on the lane branch; don't push; no `spec-kitty` commands; nothing under `kitty-specs/`.
- Attribution line for commits: `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`

## Activity Log

- 2026-12-27T23:16:07Z – claude – shell_pid=182122 – Started implementation via action command
- 2026-12-27T23:27:59Z – claude – shell_pid=182122 – 566 tests pass in a fresh environment
- 2026-12-27T23:28:01Z – claude – shell_pid=200478 – Started review via action command
- 2026-12-27T23:47:13Z – claude – shell_pid=200478 – Final review, round 2: approved
- 2026-12-27T23:48:06Z – claude – shell_pid=200478 – Merged as 77c83cc | Done override: Merged into feature/foundation-note-format as 77c83cc
