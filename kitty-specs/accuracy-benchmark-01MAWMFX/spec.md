# Accuracy benchmark: know how good it is, and against what

**Mission:** accuracy-benchmark-01MAWMFX
**Status:** Spec agreed 2026-12-27, not planned
**Created:** 2026-12-27
**Depends on:** foundation-note-format-01MAWMFW. **Runs beside:** training-data, tab-player-overlay.
**Blocks:** guitar-audio-model, audio-video-fusion.

## Overview

Until now progress was judged by looking at the tab of one 8-second clip and moving thresholds. No clip has a verified
answer, `verify_accuracy.py` compares only the first 30 notes, counts a neighbouring string as half right, and allows a
quarter of a second. This mission gives the project one honest number per question, on public data with verified strings
and frets, and measures today's code and the best ready-made models with it.

## User scenarios

1. **Compare.** The developer runs one command for a method and gets its scores next to the stored baselines.
2. **Understand errors.** The developer sees where the points are lost: missed, invented, wrong octave, right pitch on the wrong
   string; and how that differs between solos and chords.
3. **Don't get worse.** A change that lowers the score beyond a set margin is visible before it is merged.

### Edge cases

A piece without notes; a method that returns no strings (pitch only); equal notes in quick succession; several correct
fingerings for one phrase; a different number of strings in reference and result.

## Requirements

### Functional

| ID | Requirement | Status |
|---|---|---|
| FR-001 | Get GuitarSet with one command, check it is complete, and read it as notes in the project's format | Agreed |
| FR-002 | A fixed, written-down split by player: one player only for testing, one for validation, the rest for training. Published work often uses six folds; the report says which protocol a number follows | Agreed |
| FR-003 | Report note precision, recall and F1 for onset + pitch, and again with offsets, with the usual tolerances (50 ms, 50 cents) | Agreed |
| FR-004 | Report tablature precision, recall and F1 (string and fret also right) and the share of right pitches that sit on the right string | Agreed |
| FR-005 | Split the errors into missed, invented, octave, other pitch and wrong string; separate solo and chord pieces | Agreed |
| FR-006 | Measure these baselines: the current code, Basic Pitch, and the high-resolution guitar checkpoint of Riley et al., the last two with a simple position search | Agreed |
| FR-007 | Store each run with method, version, split, settings and scores, so that a table of all runs can be made at any time | Agreed |
| FR-008 | Measure video and fused results on the project's own audio + video test set as soon as it exists, with the same command | Agreed |
| FR-009 | Test material for a capo, drop and open tunings, bass and 7 or 8 strings, made from pitch-shifted or synthetic sound, reported apart from real recordings | Agreed |
| FR-010 | A results page in the repository with every measured method, the weak results included, that anybody can reproduce | Agreed |

### Non-functional

| ID | Requirement | Threshold | Status |
|---|---|---|---|
| NFR-001 | The metrics are right | equal to `mir_eval` to three decimals on shared metrics; hand-made cases for the tablature metrics | Agreed |
| NFR-002 | A quick check is quick | a fixed small subset runs in under 5 minutes on the development machine | Agreed |
| NFR-003 | Runs are repeatable | two runs of the same version differ by less than 0.001 in F1 | Agreed |

### Constraints

| ID | Constraint | Status |
|---|---|---|
| C-001 | The test player is used once per finished experiment; choices are made on validation data | Fixed |
| C-002 | Datasets stay outside git; GuitarSet (CC BY 4.0) is credited in the registry | Fixed |
| C-003 | One heavy job at a time on the development machine; full runs may take a night | Fixed |

## Success criteria

- SC-1: a table with the three baselines on the same split, with note F1 and tablature F1, solo and chords apart.
- SC-2: the measured scores of the ready-made models are close to their published ones, or the difference is explained.
- SC-3: the replaced script `verify_accuracy.py` is gone.

## For the planner

Published on GuitarSet, other protocols, so only an indication: Basic Pitch note F1 0.79 (0.84 on solos); Riley et al. 0.87 without
and 0.90 with GuitarSet in training; tablature F1 0.72 (TabCNN), 0.73 (FretNet), 0.85 (Noise2Fret, 2026).
Sources: [Basic Pitch](https://arxiv.org/pdf/2203.09893), [Riley et al.](https://arxiv.org/html/2402.15258v1),
[Noise2Fret](https://arxiv.org/html/2608.30854v1).

## Assumptions

- The annotations and the microphone recordings of GuitarSet are enough: 39 MB and 657 MB. Its licence, CC BY 4.0, was read at the
  source on 2026-12-27.
- The files of Riley et al. differ in what they were trained on (`guitar-fl.pth`, `guitar-gaps.pth`). Measure both and report them apart.
  Neither may have seen the test player; check that in the papers.

## Local first

Everything here runs on the development machine: the data is small and the ready-made models are used, not trained. No account.

## Out of scope

Training anything; collecting recordings; judging playability.
