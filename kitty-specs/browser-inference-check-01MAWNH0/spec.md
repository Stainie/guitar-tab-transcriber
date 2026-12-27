# Browser check: can the models run on the visitor's own computer?

**Mission:** browser-inference-check-01MAWNH0
**Status:** Spec agreed 2026-12-27, not planned
**Created:** 2026-12-27
**Depends on:** nothing; best after foundation-note-format-01MAWMFW, for the note format. **Runs beside:** the other missions of wave 2.
**Informs:** guitar-audio-model, fretboard-hand-tracking and every later decision about hosting.

## Overview

The plan is to let the models run in the visitor's browser. Then hosting costs next to nothing, videos never leave the
visitor's computer, and "free for everybody" can last. Nobody has tried it for this project. If it doesn't work, the models may be
larger and a server is needed, and that is better known **before** models are trained than after. This is a small mission: a test
page, measurements, and a recommendation. It is not the website.

## User scenarios

1. **Try it.** Someone opens a local test page, picks a video of three minutes, and sees progress, then notes and hand positions.
2. **Know the limits.** The developer reads how large and slow a model may be, per part, and which operations to avoid.
3. **An older computer.** Without a usable graphics interface in the browser, the page still works, only slower, and says so.

### Edge cases

Firefox without WebGPU; a laptop with little memory; a phone; a 10-minute video; a tab in the background; a video format that the
browser can't open.

## Requirements

### Functional

| ID | Requirement | Status |
|---|---|---|
| FR-001 | A local page takes a video file, gets its sound and frames, and runs a ready-made note model and hand tracker on them | Agreed |
| FR-002 | It works in Firefox and in a Chromium browser, with a slower way when WebGPU is missing | Agreed |
| FR-003 | It measures time per step, memory at peak and size of the download, and writes them to a file | Agreed |
| FR-004 | Its notes are compared with those of the same model in Python on the same clip | Agreed |
| FR-005 | A report gives the limits for our own models (size, operations, time per minute of video) and recommends browser, server or both | Agreed |

### Non-functional

| ID | Requirement | Threshold for "yes, in the browser" | Status |
|---|---|---|---|
| NFR-001 | Time for a 3-minute video on the development machine | at most 6 minutes in total | Agreed |
| NFR-002 | Memory of the page | below 2 GB at peak | Agreed |
| NFR-003 | Download of all models | below 100 MB | Agreed |
| NFR-004 | Same result as in Python | note F1 between the two at least 0.98 | Agreed |

### Constraints

| ID | Constraint | Status |
|---|---|---|
| C-001 | Nothing leaves the computer: the page works without a network after its files are loaded | Fixed |
| C-002 | A test, not a product: no design, no editing, kept in a folder of its own | Fixed |
| C-003 | At most two work packages. If it needs more, report what stands in the way: that is an answer too | Fixed |

## Success criteria

- SC-1: a yes, no or partly for each part (sound, hands, neck), with measurements from two browsers.
- SC-2: the specs of guitar-audio-model and fretboard-hand-tracking get their limits from the report.

## For the planner

- [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html) (MIT), the
  [MediaPipe hand tracker for the web](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/web_js), and
  [Basic Pitch](https://github.com/spotify/basic-pitch) (Apache-2.0) as the note model: small and made for this.
- Most of the work is likely in getting sound and frames out of the file at the right times, not in the models.
- Speed on one computer says little about others: also measure with the processor alone.

## Local first

Everything here runs on the development machine and in its browsers. No account, no hosting.

## Out of scope

The website, uploads, accounts, our own models, phones beyond a first try.
