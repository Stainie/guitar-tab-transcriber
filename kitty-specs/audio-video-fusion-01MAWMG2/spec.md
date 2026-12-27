# Audio and video together: the right note in the right place

**Mission:** audio-video-fusion-01MAWMG2
**Status:** Spec agreed 2026-12-27, not planned
**Created:** 2026-12-27
**Depends on:** guitar-audio-model-01MAWMFZ, fretboard-hand-tracking-01MAWMG0, and the video test group of
training-data-01MAWMFY. **Completes the proof of concept.**

## Overview

Most pitches exist in several places on the neck. Sound alone often can't tell which one was used; the hand can. This
mission joins both: the sound decides which notes there are, the picture decides where they were played, and the
rules of the hand keep the result playable. It replaces the present mix of fixed weights, boosts and special cases, and it
answers the question on which the project rests: **does the video make the tab better, and by how much?**

## User scenarios

1. **Same notes, other place.** The same melody played in open position and at the seventh fret gives two different, right tabs.
2. **Hand out of view.** Where the picture says nothing, the result is as good as from sound alone, never worse.
3. **Why this fret?** For each note the developer sees what the sound said, what the picture said, and what decided.
4. **One command.** Video in, with strings, tuning and capo; the video with its tab out.

### Edge cases

Sound and picture that contradict each other; a hand that moves before the note sounds; open strings while the hand is
elsewhere; a barre; a wrong capo setting; video that is late compared with the sound; two hands on the neck (tapping).

## Requirements

### Functional

| ID | Requirement | Status |
|---|---|---|
| FR-001 | Choose string and fret for whole phrases from the sound's string probabilities, the picture's finger and hand probabilities, and playability | Agreed |
| FR-002 | The picture never adds a note that wasn't heard, and never changes a note's pitch beyond a doubt the sound itself reported | Agreed |
| FR-003 | Uncertain or missing picture information counts for less, in proportion to its measured confidence | Agreed |
| FR-004 | Find and correct a constant delay between sound and picture | Agreed |
| FR-005 | Each note keeps its evidence and the next best positions, for the later editor | Agreed |
| FR-006 | Warn when sound and hand disagree all the time in one direction: probably the capo or tuning was entered wrong | Agreed |
| FR-007 | One command runs everything and writes the note file, the tab files and the video with its tab | Agreed |
| FR-008 | Weights are learned or chosen on validation data and stored with the model, not written into the code | Agreed |

### Non-functional

| ID | Requirement | Threshold | Status |
|---|---|---|---|
| NFR-001 | Value of the video, on the video test group of training-data | tablature F1 at least 5 points higher than from sound alone | Agreed |
| NFR-002 | No harm | with the picture removed or shuffled, tablature F1 at most 1 point below sound alone | Agreed |
| NFR-003 | Time | a 3-minute video in at most 15 minutes on the development machine, below 3 GB | Agreed |

### Constraints

| ID | Constraint | Status |
|---|---|---|
| C-001 | The test group is used once, at the end | Fixed |
| C-003 | Weights learned on research-only clips stay in experiments; a public version learns its few weights on the labelled free clips | Fixed |
| C-002 | Simple first: a search over positions with learned weights, before any neural network that joins both | Fixed |

## Success criteria

- SC-1: a table with sound alone, picture alone, and both, on the same test set.
- SC-2: if NFR-001 isn't met, the report says why, and the product ships with sound alone while the video serves as the
  background for the tab. That is a valid outcome.
- SC-3: The owner uploads three clips of their own and judges the result: which mistakes would need correcting by hand?
- SC-4: the old fusion code is removed.

## Local first

The search over positions and its few weights are learned on the processor. No account beyond what missions 3, 6 and 7 may have
opened by then.

## After this mission

The correction editor (tab-correction-editor) comes next: it uses the evidence and alternatives of FR-005.

## Assumptions

- The test group is small, about 100 clips of 10 seconds. Report the spread between players along with the average.

## Out of scope

Recognising capo and tuning by itself (the warning in FR-006 is the first step); editing; the website.
