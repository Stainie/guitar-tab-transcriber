# Fretboard and hand tracking: see where the hand is

**Mission:** fretboard-hand-tracking-01MAWMG0
**Status:** Spec agreed 2026-12-27, not planned
**Created:** 2026-12-27
**Depends on:** foundation-note-format-01MAWMFW, training-data-01MAWMFY (marked frames).
**Runs beside:** guitar-audio-model. **Blocks:** audio-video-fusion.

## Overview

The sound tells which notes were played. The picture tells **where** on the neck. For that, two things must be known in every
frame: where the strings and frets are, and where the fingertips are. The current code looks for a large rectangle once
and keeps it. On the demo clip that rectangle covers the guitar's body and the room behind it, one string line is found
instead of six, frets are counted from the wrong end, and the strumming hand is taken for the fretting hand. This mission
replaces it.

## User scenarios

1. **A phone video as people make them.** Portrait, a slightly tilted neck, headstock left or right, the guitar moving
   while it is played: a grid of strings and frets drawn on the video stays on the neck.
2. **Fingers on the grid.** For each moment the developer sees which string and fret each fretting finger is nearest to, and
   how sure that is.
3. **It knows when it doesn't know.** When the neck or hand is out of view or blurred, the result says so instead of guessing.

### Edge cases

Left-handed players; mirrored selfie video; part of the neck cut off, so fret 1 is not visible; a capo; frets hidden by the hand; a
second person or guitar in view; low light; 4 to 8 strings; barre chords, where one finger covers several strings.

## Requirements

### Functional

| ID | Requirement | Status |
|---|---|---|
| FR-001 | Per frame: where the neck is, as a mapping from picture to string and fret, including its direction (nut side, lowest string) | Agreed |
| FR-002 | The mapping follows the guitar through the clip and recovers after the neck was out of view | Agreed |
| FR-003 | Tell the fretting hand from the other one by its place on the neck, not by its place in the picture | Agreed |
| FR-004 | Per frame: for each fretting finger its position on the grid, and a probability per string and fret | Agreed |
| FR-005 | Per moment: the hand position (lowest and highest fret in reach), also when single fingers are unclear | Agreed |
| FR-006 | A measured confidence for neck and fingers; "not visible" is a valid answer | Agreed |
| FR-007 | A video with grid and fingers drawn in, to judge the result by eye | Agreed |
| FR-008 | Results use the time of the file, so that they line up with the sound | Agreed |

### Non-functional

| ID | Requirement | Threshold | Status |
|---|---|---|---|
| NFR-001 | Grid accuracy on videos of unseen players | the predicted fret line is within half a fret width in at least 90% of the frames where the neck is visible | Agreed |
| NFR-002 | Direction | nut side and string order right in at least 98% of the clips | Agreed |
| NFR-003 | Hand position | the fret of the index finger within one fret in at least 85% of the marked frames | Agreed |
| NFR-004 | Speed without a GPU | a 3-minute video in at most 10 minutes on the development machine, below 3 GB | Agreed |

### Constraints

| ID | Constraint | Status |
|---|---|---|
| C-001 | No part under a non-commercial licence (WiLoR, MANO). AGPL parts such as Ultralytics YOLO are allowed since the project is AGPL-3.0 itself, but an equally good part with a freer licence is preferred: it keeps a later change of licence possible | Fixed |
| C-004 | Printed tabs and diagrams are covered in every picture used for training or tests | Fixed |
| C-002 | Exportable to ONNX, and usable from the browser later, within the limits that browser-inference-check finds | Fixed, agreed 2026-12-27 |
| C-003 | Local first: train on the processor within a night (12 hours, below 5 GB) as long as that gives a useful model | Fixed, agreed 2026-12-27 |

## Success criteria

- SC-1: on the demo clip the drawn grid stays on the neck from start to end, seen by eye.
- SC-2: the thresholds above hold on players who are not in the training data.
- SC-3: the old detector, its fixed calibration and the fixed fret spacing are removed.

## For the planner

- **Stop early if it doesn't work.** GuiFiR has 2,591 frames with the corners of the neck and the fingertips marked, so this test needs no marking: does a
  small keypoint model find the neck on unseen players? Then try about 200 frames of free videos. If not, report that before building the rest.
- A guitar neck is flat and its fret spacing is known, so four to six points fix the whole grid. The strings are too thin
  to find reliably in phone video; derive them from the neck's edges.
- Hands: [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) (the code now uses its older, replaced
  interface). A camera can't see whether a finger presses or hovers: leave that to the sound.
- Comparable work: [audio-guided fret estimation](https://arxiv.org/html/2612.40560) (0.92 per finger, but one video, fixed camera),
  [TapToTab](https://arxiv.org/pdf/2409.08618), [GuiFiR](https://github.com/kmu-ee-ailab/guifir_dataset) (research only).

## Local first

- The early check, the hand tracker and the geometry all run on the development machine. A small keypoint model on
  reduced frames that starts from pretrained, freely licensed weights may train there too: time one pass first.
- **Gate B, a GPU at Kaggle,** opens on the same measured grounds as for the audio model. See [gates](../README.md#services-and-gates).

## Out of scope

Recognising the plucked string from the other hand; techniques; finger numbers in the tab.
