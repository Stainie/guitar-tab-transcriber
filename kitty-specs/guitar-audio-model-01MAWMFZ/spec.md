# Guitar audio model: chords, not one pitch at a time

**Mission:** guitar-audio-model-01MAWMFZ
**Status:** Spec agreed 2026-12-27, not planned
**Created:** 2026-12-27
**Depends on:** foundation-note-format-01MAWMFW, accuracy-benchmark-01MAWMFX; uses training-data-01MAWMFY as it grows.
**Runs beside:** fretboard-hand-tracking. **Blocks:** audio-video-fusion.

## Overview

The pitch detector in use (CREPE) finds one pitch at a time. A guitar plays up to six or more, so chords, strumming and
ringing strings can never come out right, however well the rest works. This mission replaces it: first by the best
ready-made model that hears several notes at once, then by a model of our own that also hears **which string** was played.

## User scenarios

1. **Strummed chords.** A guitarist uploads a strummed progression and sees full chords in the tab.
2. **Fingerpicking.** Bass notes and melody that sound together both appear, with their own lengths.
3. **Another instrument.** With a capo, a drop tuning, a bass or a 7-string, the notes are still right.
4. **How sure is it?** Each note has a confidence that means something, and each string choice shows its alternatives.

### Edge cases

Distortion; a backing track or singing (say that the result is less reliable); fast runs; hammer-ons and pull-offs (no clear
onset); bends and vibrato (one note, not several); palm mutes; the same pitch on two strings.

## Requirements

### Functional

| ID | Requirement | Status |
|---|---|---|
| FR-001 | Find simultaneous notes with onset, offset and pitch, over the whole range of the instrument profile | Agreed |
| FR-002 | Give for each note a probability per string that fits the profile (tuning, capo, number of strings) | Agreed |
| FR-003 | Choose strings and frets for a whole phrase together, so that it can be played: hand position, stretch, open strings, one note per string at a time | Agreed |
| FR-004 | The first version uses a ready-made model behind a fixed interface, so that later ones can take its place | Agreed |
| FR-005 | Training runs from one command, the same on the development machine and on a rented GPU, saves its state, continues after a stop, and records data version, settings and scores | Agreed |
| FR-006 | Every released model has a card: data used, licence, scores on the benchmark, known weaknesses | Agreed |
| FR-007 | Confidence is calibrated on validation data | Agreed |

### Non-functional

| ID | Requirement | Threshold | Status |
|---|---|---|---|
| NFR-001 | Notes, onset + pitch, on the held-out GuitarSet player | F1 at least 0.85 | Agreed |
| NFR-002 | Tablature from sound alone, same player | F1 at least 0.70 | Agreed |
| NFR-003 | Tunings and capo | with shifted or re-tuned test data, note F1 drops by at most 0.05 | Agreed |
| NFR-004 | Speed without a GPU | at most twice the length of the recording on the development machine, below 3 GB | Agreed |
| NFR-005 | Confidence means something | expected calibration error at most 0.10 | Agreed |
| NFR-006 | Cost of training | 0 on the development machine, then free quotas; anything above that is asked first | Agreed |

### Constraints

| ID | Constraint | Status |
|---|---|---|
| C-001 | Weights that are published are trained on the release group only | Fixed |
| C-002 | Local first: a model small enough to train on the processor within a night (12 hours, below 5 GB) is trained here | Fixed, agreed 2026-12-27 |
| C-003 | The model can be exported to ONNX, so that it may later run in the browser. The limits on size and speed come from browser-inference-check | Fixed, agreed 2026-12-27 |
| C-004 | Ready-made weights whose training data has unclear rights may serve the proof of concept and comparisons, but not a public version | Fixed |

## Success criteria

- SC-1: the ready-made model with the phrase-wise position choice beats the current code on every metric of the benchmark.
- SC-2: the own model beats the ready-made one in tablature F1, or the mission reports why not and the ready-made one stays.
- SC-3: on the video test group of training-data, a strummed open chord shows at least four of its strings correctly in 8 of 10 cases.

## For the planner

- Work in steps that each end with a usable result: (1) ready-made notes + position search, (2) training that reproduces a
  published score, (3) string output, (4) other tunings through pitch-shifted and synthetic data.
- Candidates for step 1: the guitar checkpoint of [Riley et al.](https://huggingface.co/xavriley/midi-transcription-models) (MIT tag, about 95 MB;
  its files `guitar-fl.pth` and `guitar-gaps.pth` come from two papers, and the terms of the second one's data, GAPS, contradict each other) and [Basic Pitch](https://github.com/spotify/basic-pitch) (Apache-2.0, tiny).
- Not usable: TabCNN's code (no licence), MuScriptor's weights (non-commercial). YourMT3+ has GPL-3.0 code, which
  the project's own licence allows.
- Sound carries string information: in one study, giving a position model the audio added 4.8 points of tablature F1
  ([TART](https://arxiv.org/pdf/2609.11904)). The same study shows the risk: 54% end to end on unseen, noisy recordings.

## Local first

- Step 1 and the position search need no training at all. A string model of the size of TabCNN (under a million parameters) on 3
  hours of sound may well train on 12 processor cores: **time one pass over the data before anything else.**
- **Gate B, a GPU at Kaggle:** a run that is worth doing takes longer than a night or more than 5 GB, by measurement. The session then
  reports the measured time, what a GPU would change, and what to open. See [gates](../README.md#services-and-gates).

## Out of scope

Separating a guitar from a full band; naming techniques; other instruments.
