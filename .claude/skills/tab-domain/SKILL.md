---
name: tab-domain
description: >-
  The conventions and hard rules for guitar tab transcription code, in one page: string numbering, capo,
  time base, video orientation, honest evaluation, licences, limits of this machine. Read it before writing or
  reviewing code that touches notes, strings, frets, audio, video, metrics or datasets. Preloaded into the
  tab-implementer and tab-reviewer subagents, which run without CLAUDE.md.
user-invocable: false
---

# Domain rules

`CLAUDE.md` has the short version. Change both together.

## Notation

- **String index in code: 0 is the lowest-pitched string** (thickest, low E on a standard guitar), counting up to
  the highest. `config/guitar_config.py` already orders the tuning this way. People count the other way: string 1
  is the highest. Convert only when showing something to a person, and draw the highest string on top.
- **Number of strings, tuning and capo are input, never constants.** No `6`, no `range(6)`, no
  `['e','B','G','D','A','E']` in code that handles notes. Supported: 4 to 8 strings, any tuning.
- **Frets are written relative to the capo**, as in every published tab: `pitch = open string + capo + fret`.
  With a capo on 3, an open string is fret 0 and sounds three semitones higher.
- **Pitch is a MIDI number** (69 = A4 = 440 Hz), with bends as an offset in cents. Frequencies stay inside the audio
  code.
- **A note** has onset, offset, pitch, string, fret, confidence. A chord is several notes with their own strings, not
  one note. Two notes on one string can't overlap.
- One pitch usually exists in two to five places on the neck. "Right pitch, wrong string" is a different error from
  "wrong pitch" and is measured separately.

## Time and video

- Time is seconds from the start of the file, as a float. Take frame times from the file's own timestamps, not from
  `frame / fps`: phone video has a variable frame rate. Audio and video streams may start at different offsets.
- **Never assume the layout.** The headstock may be left or right, the player left-handed, the picture mirrored or
  portrait, the neck tilted, part of the neck out of view. The first demo clip has the headstock on the right, which
  the original code reads backwards.
- The guitar moves. A position found in one frame is not valid for the whole clip.
- Stream frames. A list of 200 full-HD portrait frames is 1.2 GB.

## Honest numbers

- No accuracy claim without: dataset, split, number of notes, metric, tolerance. Note metrics follow `mir_eval`
  (onset within 50 ms, pitch within 50 cents); tablature metrics also need the right string.
- Split by **player** and by **song** (GuitarSet: hold out a guitarist), never at random over clips of the same recording. Don't trust a
  dataset's own split: GuiFiR's has the same songs in training and test.
- Lesson videos print the tab in the picture. **Cover it before a model sees the frame**, or it learns to read the answer.
- Choose thresholds and weights on validation data. The test split is run once per finished experiment.
- The three clips in `data/input` are smoke tests. Never tune on them.
- A new method is compared with the current baseline re-run on the same split, not with an old number.
- Confidence comes from a measurement. A constant such as `0.9` or a "boost" factor is not a confidence.

## Data and licences

- Before a dataset, model or video is used: an entry in the registry with source, licence, what the licence allows
  (training, publishing weights, commercial use), and how to get it again. No entry, no use.
- Never commit media, datasets or weights: the repository is **public**. The same goes for personal notes, paths to
  private files, and names of people in recordings.
- Two groups, two folders: `release` may train published weights, `research` never. The form of the learning database is in
  `kitty-specs/training-data-01MAWMFY/spec.md`.
- The project is AGPL-3.0. Dependencies: MIT, BSD, Apache-2.0, MPL-2.0, LGPL, GPL-3.0 and AGPL-3.0 fit; the freest of equally good ones wins.
- Raw data is read-only. Derived data can be rebuilt from raw data by a command in the repository.

## Keys

- Keys, tokens and account details are in 1Password and nowhere else. Code reads them from environment variables; the repository
  holds only references (`op://…`, in `secrets.env`). No value in code, tests, logs, notebooks, prompts or commits.
- Code works without any key, unless its brief says otherwise: local first.

## This machine

- `venv/bin/python` (3.10). 7 GB of memory, 12 cores, an AMD RX 580: **no CUDA**. Small models may train on the
  processor when that takes at most a night (12 hours) and 5 GB; time one pass over the data first.
- Anything that loads TensorFlow, PyTorch, MediaPipe or a whole video runs through
  `.claude/skills/tab-develop/scripts/heavy.sh <command>`: one at a time over all sessions.
- The shell may be zsh: `$VAR` is not split into words and globs need quotes.
- Work only in the checkout you were given; others belong to other sessions. No `spec-kitty` state commands and no
  commits under `kitty-specs/` on a lane branch, no push to `main`.
