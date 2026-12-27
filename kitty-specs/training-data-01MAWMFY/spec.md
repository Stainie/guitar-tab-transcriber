# Training data: lawful, stored safely, with strings and frets

**Mission:** training-data-01MAWMFY
**Status:** Spec ready, not planned
**Created:** 2026-12-27
**Depends on:** foundation-note-format-01MAWMFW. **Runs beside:** accuracy-benchmark, tab-player-overlay.
**Blocks:** guitar-audio-model (partly), fretboard-hand-tracking, audio-video-fusion.

## Overview

The project wants to learn from sound and picture together. No open dataset was found that has audio, video and verified
strings and frets, and that may be used outside research. So the project uses open audio data for the sound part, and
makes a small collection of its own for the part nobody offers: people playing a known tab on camera. This mission
builds the collection, the way to record it, and one safe place for everything.

## User scenarios

1. **Record.** A guitarist gets a short tab with a click track, plays it in front of a phone, uploads the file, and signs
   a consent form that says what the recording may be used for.
2. **Label without typing.** Because the tab is known, the notes are aligned to the recording automatically; a person only
   confirms or rejects.
3. **Mark frames.** Someone marks the corners of the fretboard, some frets and the fingertips in selected frames.
4. **Train elsewhere.** A training job on a rented or free GPU gets exactly the version of the data it asks for.
5. **Withdraw.** A player takes back consent, and the recording disappears from the collection and its next version.

### Edge cases

Wrong notes in a take; a take that drifts from the click; headstock left and right, left-handed players, mirrored selfie
video, portrait and landscape; poor light; capo; a dataset whose pages state different licences.

## Requirements

### Functional

| ID | Requirement | Status |
|---|---|---|
| FR-001 | Every source has a registry entry before use: origin, licence with a link and the date it was read, what it allows (training, released weights, commercial use), credit line, how to get it | Proposed |
| FR-002 | Sources are in one of two groups, and tools enforce it: **release** (may train published weights) and **research only** (experiments and comparison; never in published weights) | Proposed |
| FR-003 | Read Guitar-TECHS into the project's note format, next to GuitarSet from the benchmark mission | Proposed |
| FR-004 | A recording guide: what to play (open position, up the neck, chords, capo, one alternative tuning), how to place the phone, a click track, a consent form | Proposed |
| FR-005 | From a known tab and a take, make time-aligned notes, and mark takes whose sound contradicts the tab | Proposed |
| FR-006 | Frame marks for the fretboard (corners, visible frets, nut side) and fingertips, with a small tool or an existing free one | Proposed |
| FR-007 | The collection has versions; a training job names the version it used | Proposed |
| FR-008 | Splits are by player; no player is in two splits | Proposed |
| FR-009 | One command puts a version on private cloud storage and gets it back, and checks that it is complete | Proposed |

### Non-functional

| ID | Requirement | Threshold | Status |
|---|---|---|---|
| NFR-001 | Own collection, first version | at least 60 takes, 30 minutes, 3 players, 3 guitars, both headstock sides; one player for testing only | Proposed |
| NFR-002 | Aligned labels are right | a hand check of 100 notes finds at least 98 with the right string and fret and an onset within 50 ms | Proposed |
| NFR-003 | Frame marks, first version | at least 1,500 frames from at least 40 different videos | Proposed |
| NFR-004 | Storage cost | 0 per month up to 100 GB | Proposed |

### Constraints

| ID | Constraint | Status |
|---|---|---|
| C-001 | No downloading from YouTube or other sites whose terms forbid it | Fixed unless the owner decides otherwise |
| C-002 | Recordings show identifiable people: written consent, private storage, deletion on request, no names in the repository | Fixed |
| C-003 | A licence is read at its source, not taken from a summary, before the entry says "release" | Fixed |

## Success criteria

- SC-1: a training job elsewhere fetches a version by name and starts without manual steps.
- SC-2: the test part of the own collection gives the benchmark its first audio + video numbers.
- SC-3: for every published model it can be shown on which sources it was trained.

## For the planner

- Release group, licence reported as CC BY 4.0: [GuitarSet](https://zenodo.org/records/3371780) (3 h acoustic, string and fret),
  [Guitar-TECHS](https://zenodo.org/records/14963133) (5 h electric, labels per string, up to 100 ms misaligned).
- Research only: [GuiFiR](https://github.com/kmu-ee-ailab/guifir_dataset) (1,030 clips of 10 s with **video**, fret per string and capo),
  [GOAT](https://zenodo.org/records/15690894) (on request),
  [SynthTab](https://github.com/yongyizang/SynthTab), [GAPS](https://zenodo.org/records/17152440), [IDMT-SMT-Guitar](https://zenodo.org/records/7544110).
- No licence found, so not at all: EGDB. Unclear rights: DadaGP and collections of tabs.
- Storage: private Hugging Face repositories are free to 100 GB, 1 TB costs $9 a month. The next cheapest is Backblaze B2, about $7 per TB.
  Kaggle and Modal can read both.

## Assumptions

- Exercises written for the project, scales and public-domain pieces, so that no song's copyright is involved.

## Open decisions (owner)

- **Where is the existing "learning database", and where does it come from?** On this machine there are three clips, about 20
  seconds. Default: it counts as research only until its origin is known.
- **Who plays?** The first version needs three players for about an hour each. Default: the owner first, then two others.
- **Scraping.** Default: no, for the reason in C-001. What is lost: volume. What replaces it: a few consenting players, and
  later, opt-in uploads by users.

## Out of scope

Training models; a public upload page; publishing the collection.
