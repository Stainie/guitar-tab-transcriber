# Tab player: the tab on your own video, in time

**Mission:** tab-player-overlay-01MAWMG1
**Status:** Spec agreed 2026-12-27, not planned
**Created:** 2026-12-27
**Depends on:** foundation-note-format-01MAWMFW only: it works on any valid note file, so also on hand-made ones.
**Runs beside:** accuracy-benchmark, training-data. **Blocks:** nothing.

## Overview

What the guitarist wants to see is their own video with the right tab moving along with it. Today's output is a text
file with one character per eighth of a second, without bars, that nobody can play along with. This mission makes the visible
half of the proof of concept: a local page that plays the video with the tab in sync, a video file with the tab in it, and
files that other tab programs can open.

## User scenarios

1. **Watch and follow.** The guitarist opens the result, presses play, and the tab runs along; the current notes are marked.
   Jumping, pausing and slowing down keep both together.
2. **Click a note.** The video jumps to it.
3. **Share.** The guitarist saves a video that has the tab in the picture.
4. **Go on elsewhere.** The guitarist saves a Guitar Pro or MIDI file and opens it in another program.
5. **See the doubt.** Notes the software isn't sure of look different.

### Edge cases

Portrait and landscape; no steady tempo or no tempo at all; 4 to 8 strings; a capo; very dense passages; a clip without notes;
a video that starts with silence; sound and picture that start at different moments; a phone's variable frame rate.

## Requirements

### Functional

| ID | Requirement | Status |
|---|---|---|
| FR-001 | A page plays a video with its note file and shows the tab in sync, for playing, pausing, jumping and speeds of 50 to 100% | Agreed |
| FR-002 | The tab shows the profile's strings with their tuning, the capo, chords, and note lengths | Agreed |
| FR-003 | Clicking a note moves the video there | Agreed |
| FR-004 | Uncertain notes are recognisable, also without colour | Agreed |
| FR-005 | One command writes a new video with the tab strip in the picture and the original sound | Agreed |
| FR-006 | The strip doesn't cover the guitar: below the picture by default, on it by choice | Agreed |
| FR-007 | Save as Guitar Pro, alphaTex, MIDI and text; times in seconds stay in the project's own file | Agreed |
| FR-008 | Estimate beat and bars when there is a steady tempo; otherwise show the tab along time, without bars | Agreed |
| FR-009 | When a fretboard grid exists for the video, draw the current notes on the neck too. Ready for it now, filled in after fretboard-hand-tracking | Agreed, second priority |

### Non-functional

| ID | Requirement | Threshold | Status |
|---|---|---|---|
| NFR-001 | In sync | the marked note is within 50 ms of its sound, at the start and at the end of a 3-minute clip | Agreed |
| NFR-002 | Smooth | no visible stutter in Chrome and Firefox on the development machine at 1080 x 1920 | Agreed |
| NFR-003 | Private | the page works without a network connection and sends nothing anywhere | Agreed |
| NFR-004 | Saving a video | a 3-minute clip in at most 5 minutes, below 3 GB | Agreed |

### Constraints

| ID | Constraint | Status |
|---|---|---|
| C-001 | No accounts, no server, no upload: that comes after the proof of concept | Fixed |
| C-002 | Built so that notes can later be edited: the page shows the note file, and a changed note file changes the page | Fixed |
| C-003 | The licences of the building blocks allow a public website | Fixed |

## Success criteria

- SC-1: The owner plays along with a hand-made tab on one of the demo clips and calls it in time.
- SC-2: the saved Guitar Pro file opens in an independent program with the same notes, strings and tuning.
- SC-3: two test videos, portrait and landscape, are readable on a phone.

## For the planner

- [alphaTab](https://github.com/CoderLine/alphaTab) (MPL-2.0; its credit must stay visible) shows tab, reads and writes Guitar Pro, and can
  [follow an external video](https://alphatab.net/docs/guides/audio-video-sync/). It isn't an editor. VexTab is free for non-commercial use only: avoid.
- Start with a hand-made note file for the demo clip. It also becomes the first smoke test with a known answer.

## Decided

- "Embedded, following and tracking the video" means first a strip that runs along with the video (FR-001, FR-005), then notes drawn
  on the moving neck (FR-009). Agreed 2026-12-27.

## Local first

Everything here runs on the development machine and in its browser. No account, no upload.

## Out of scope

Editing notes; uploads; hosting; standard notation; teaching features.
