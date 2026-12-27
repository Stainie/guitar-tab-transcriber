# Correction editor: fix a wrong note in seconds

**Mission:** tab-correction-editor-01MAWNH1
**Status:** Spec agreed 2026-12-27, not planned
**Created:** 2026-12-27
**Depends on:** tab-player-overlay-01MAWMG1. Uses the evidence from audio-video-fusion-01MAWMG2 when it is there.
**Comes:** first after the proof of concept.

## Overview

No program gets every note right. The best published result is about 85% of notes with the right string and fret, on clean
recordings; ordinary phone videos will be worse. So the tab becomes *correct* only when the guitarist can repair the rest
quickly. The editor is the tab player with editing: watch, hear a mistake, fix it, go on. It knows where the software was unsure
and what else it considered, so most repairs are one click.

## User scenarios

1. **Right note, wrong place.** The guitarist clicks a note, sees the other places on the neck where it exists, in order of likelihood, and
   picks one.
2. **Wrong note.** They drag it to another string, or type another fret, and hear the result.
3. **Wrong length or moment.** They drag the end or the whole note along the time line, with the video as the guide.
4. **Missing or invented note.** They add one by clicking a string at a moment, or delete one.
5. **From doubt to doubt.** One key jumps to the next note the software isn't sure of, and plays the video around it slowly.
6. **The capo was wrong.** They change capo or tuning and choose: keep the sound and recompute the frets, or keep the frets.
7. **Come back later.** Nothing is lost when the page closes, and every step can be undone.

### Edge cases

Two notes on one string at the same time; a chord moved as a whole; a fret above the end of the neck; hundreds of notes on
screen; undo after a change of tuning; the same file open twice; use with a keyboard only.

## Requirements

### Functional

| ID | Requirement | Status |
|---|---|---|
| FR-001 | Select one note, several, a chord or a stretch of time | Agreed |
| FR-002 | Change string, fret, start and length by dragging and by keyboard; add and delete notes | Agreed |
| FR-003 | Moving a note to another string keeps its pitch by default; changing the pitch is a separate, visible action | Agreed |
| FR-004 | Show the alternatives stored with a note, most likely first, and take one with a single click or key | Agreed |
| FR-005 | Jump to the next uncertain note; play the video around the selection in a loop, also at half speed | Agreed |
| FR-006 | Undo and redo everything, without a limit within a session | Agreed |
| FR-007 | Refuse what can't exist (two notes at once on one string, a fret beyond the neck) and say why | Agreed |
| FR-008 | Save on the own computer: the project's note file, with the original result kept next to the corrected one | Agreed |
| FR-009 | Change strings, tuning or capo afterwards, with the choice from scenario 6 | Agreed |
| FR-010 | All exports of the tab player use the corrected notes | Agreed |

### Non-functional

| ID | Requirement | Threshold | Status |
|---|---|---|---|
| NFR-001 | Speed of repairing | a trained user fixes a wrong position in at most 3 seconds, and a 1-minute tab with 15% wrong notes in at most 5 minutes | Agreed |
| NFR-002 | Reaction | a change is visible within 100 ms with 2,000 notes | Agreed |
| NFR-003 | Nothing gets lost | closing the page at any moment loses at most the last 5 seconds | Agreed |
| NFR-004 | Usable without a mouse and without seeing colours | every action has a key; doubt isn't shown by colour alone | Agreed |

### Constraints

| ID | Constraint | Status |
|---|---|---|
| C-001 | Works without a server or account; nothing is sent anywhere | Fixed |
| C-002 | Corrections are used for training only with separate consent, and that comes later | Fixed |
| C-003 | The same page as the tab player, not a second program | Fixed |

## Success criteria

- SC-1: the owner repairs three transcriptions of their own videos within the time of NFR-001.
- SC-2: a guitarist who hasn't seen it before repairs a wrong string, a wrong length and a missing note without help.
- SC-3: a corrected tab opens in another tab program with the same notes.

## For the planner

- alphaTab shows tab but doesn't edit. Dragging along real time is easier on a time line of our own than in a score; show the score from
  the same notes.
- Before planning, make two or three clickable sketches of the time line and let the owner choose.

## Local first

Everything here runs on the development machine and in its browser. No account.

## Out of scope

Working together, sharing, a library of tabs, standard notation, techniques such as bends and slides beyond showing them.
