# Learning database: existing videos and sound, with their tabs

**Mission:** training-data-01MAWMFY
**Status:** Spec revised 2026-12-27, not planned
**Created:** 2026-12-27
**Depends on:** foundation-note-format-01MAWMFW. **Runs beside:** accuracy-benchmark, tab-player-overlay.
**Blocks:** guitar-audio-model (partly), fretboard-hand-tracking, audio-video-fusion.

## Overview

A model learns from examples *with the right answer*: this sound, this picture, this string and fret. A video alone has no answer.
Many guitar lessons do: they print the tab under the picture, with a cursor. One research dataset, GuiFiR, was made that way and has
1,030 clips with picture, sound and frets. That is enough for the proof of concept, so **nobody has to record anything now**.

GuiFiR may not be used for a commercial product or service, so what we publish learns from material that allows it: open sound datasets, and
freely licensed videos that we label ourselves. This mission turns all of that into one learning database on the development machine, in a
form that a hosting service takes over unchanged if that is ever needed.

## What goes in

| Source | Has | Size | Group | Used for |
|---|---|---|---|---|
| [GuiFiR](https://github.com/kmu-ee-ailab/guifir_dataset) | **Picture, sound and fret per string**, capo. 2,591 frames also have the corners of the neck and the fingertips | 1,030 clips of 10 s, 734 MB | Research only | Proof of concept: tracking, sound and picture together, the video test |
| [GuitarSet](https://zenodo.org/records/3371780) | Sound, string and fret | 3 h, 0.7 GB | Release (CC BY 4.0) | Sound model, benchmark |
| [Guitar-TECHS](https://zenodo.org/records/14963133) | Sound, string and fret, up to 100 ms misaligned | 5 h, 4.1 GB | Release (CC BY 4.0) | Sound model, electric guitar |
| Free videos from the Internet Archive and Wikimedia Commons | Picture and sound, no tab | about 850 candidates, see below | Release, after a check per video | Marks of neck and fingers; tabs by correcting our own output |

Together about 10 GB, with 30 GB free on the development machine.

## The form of the database

Files in folders plus one table. No database server: there is one user, and the content is media.

```text
datasets/                    outside git
  raw/<source>/              as downloaded, never changed, with checksums
  release/  research/        the two groups, each complete in itself:
    metadata.parquet           the table: one row per clip
    media/                     picture and sound per clip
    notes/                     the tab per clip, in the project's note format
    marks/                     corners of the neck and fingertips per frame
  cache/                     computed input for training; may be deleted at any time
data_registry/<source>.yaml  in git: origin, licence, how to get it, checksums
```

- **The table has** clip, source, licence and credit, file names, start and length, strings, tuning, capo, kind of guitar, side of the headstock,
  player number, song, split, areas of the picture to cover, and how sure the tab is: *checked by a person*, *from the source*, *automatic*, *none*.
- **Why this form:** Python, DuckDB and Hugging Face all read it. A folder with `metadata.parquet` and columns ending in `_file_name` is Hugging
  Face's own [layout for video](https://huggingface.co/docs/datasets/video_dataset), so moving online later is an upload, not a conversion.
- **Why two folders:** a job that trains a model for release gets the folder `release/` and can't see the other one.
- **Not chosen:** a hosted database (costs, an account, and it doesn't hold media well), one large archive (can't be corrected), separate formats
  per source (every model would need four readers).

## User scenarios

1. **Start from nothing.** One command per source fetches, checks and converts it. A deleted database can be made again.
2. **Ask.** "All clips with a capo, from sources allowed for release, with a checked tab" is one query.
3. **Add a free video.** Someone looks at a list of candidates with a preview, keeps or rejects each one, and gives the reason.
4. **Mark frames.** Someone marks the corners of the neck, some frets and the fingertips in selected frames.
5. **Label by correcting.** The program writes a first tab for a free clip; a guitarist corrects it instead of typing it.
6. **Remove.** A maker or a person in a video objects: the clip disappears from the database and its next version.

### Edge cases

A tab printed in the picture; chord diagrams and song text over the neck; a clip without sound or with other instruments on top; a tab
that doesn't match what is played; a licence on a page that the uploader had no right to give; a source that disappears.

## Requirements

### Functional

| ID | Requirement | Status |
|---|---|---|
| FR-001 | Every source has a registry entry before use: origin, licence with a link and the date it was read, what it allows (training, released weights, commercial use), credit line, how to get it | Agreed |
| FR-002 | Every clip is in one of two groups, and tools enforce it: **release** (may train published weights) and **research only** (experiments and comparison; never in published weights) | Agreed |
| FR-003 | The database has the form above, and one command checks it: files present, checksums right, notes inside the clip and possible on the instrument | Proposed |
| FR-004 | Read GuiFiR with picture, sound, frets and capo; read Guitar-TECHS next to GuitarSet from the benchmark mission | Proposed |
| FR-005 | **Printed tabs, chord diagrams and text are covered before a model or a tracker sees the picture.** Otherwise it learns to read the answer | Proposed |
| FR-006 | Mark clips whose sound contradicts their tab, and keep them out of training and tests | Proposed |
| FR-007 | List freely licensed candidates from the Internet Archive and Wikimedia Commons, let a person judge each one, and keep the page with its licence as it was on that day | Proposed |
| FR-008 | Frame marks for the neck (corners, visible frets, nut side) and fingertips, with a small tool or an existing free one that uploads nothing | Agreed |
| FR-009 | A tab for a free clip is made by correcting the program's own output, and says who or what made it | Proposed |
| FR-010 | Own splits, by player **and** by song: neither is in two splits | Proposed |
| FR-011 | The database has versions; a training job names the version it used | Agreed |
| FR-012 | Our own marks and corrections, a few MB, are kept in a second place after each working session. Everything else can be fetched again | Proposed |

### Non-functional

| ID | Requirement | Threshold | Status |
|---|---|---|---|
| NFR-001 | Test group with picture and sound | at least 100 clips of at least 5 players, none of them in training, each looked at by a person | Proposed |
| NFR-002 | Tabs are right | a hand check of 100 notes finds at least 98 with the right string and fret and an onset within 50 ms; for GuiFiR the found share is reported, whatever it is | Proposed |
| NFR-003 | Frame marks on free videos, first version | at least 1,500 frames from at least 40 different videos | Agreed |
| NFR-004 | Labelled free clips, first version | at least 30 clips of 10 seconds, at least 10 players, headstock on both sides | Proposed |
| NFR-005 | Cost | 0 | Agreed |

### Constraints

| ID | Constraint | Status |
|---|---|---|
| C-001 | Download only where the terms of the site **and** the licence of the video allow it. Not from YouTube (its terms forbid downloading and automated access, also for videos marked Creative Commons) or Pexels (its terms exclude machine learning) | Fixed, unless the owner decides otherwise |
| C-002 | People in videos are identifiable, also in freely licensed ones: media stay private, are deleted on request, and no names go into the repository | Fixed |
| C-003 | A licence is read at its source, not taken from a summary, before the entry says "release" | Fixed |

## Success criteria

- SC-1: a new checkout gets the whole database with one command per source, and the check passes.
- SC-2: the video test group gives the benchmark its first numbers for sound and picture together.
- SC-3: for every published model it can be shown on which sources it was trained.

## For the planner

Measured on 2026-12-27; check again.

- **GuiFiR.** In a sample of 21 clips all had sound, all show the headstock on the right, nearly all are acoustic, and one player appears in about
  nine. Frets go up to 18, hardly any above 12; about two thirds of the frames have a capo. **Its own split leaks:** all 13 songs of its validation part and 21 of the
  32 of its test part are also in its training part. It doesn't list players or source videos, so group them by eye. A frame's
  `frame_tab` holds the frets at that moment (0 open, 20 not played), not lengths. Find out its string order and whether frets count from the capo
  by comparing a few frames with the tab printed in them.
- **Its gaps can be filled partly:** a mirrored picture is a left-handed player. Electric guitar high up the neck, bass, and 7 or 8 strings
  need other sources.
- **Its [terms](https://github.com/kmu-ee-ailab/guifir_dataset/blob/main/DATASET_TERMS.md)** allow non-commercial research and publishing results. They
  exclude commercial products, services and training pipelines without written permission. Whether a free service with donations is commercial
  is unclear: the owner asks the makers.
- **Free videos.** The Internet Archive has 803 videos about guitar under CC BY, CC BY-SA or public domain, Wikimedia Commons about 50. In 60 random previews
  about 14 showed the neck closely enough, which suggests 100 to 250 usable ones; several come from one maker. The licence tag is set by the uploader and is
  sometimes plainly wrong, hence the check per video.
- Research only, for later: [GOAT](https://zenodo.org/records/15690894) (on request), [SynthTab](https://github.com/yongyizang/SynthTab),
  [GAPS](https://zenodo.org/records/17152440), [IDMT-SMT-Guitar](https://zenodo.org/records/7544110). No licence found, so not at all: EGDB. Unclear
  rights: DadaGP and collections of tabs. A set of 1,995 tablature frames on [Kaggle](https://www.kaggle.com/datasets/jacksonlightfoot/guitar-transcription-dataset)
  is reported as CC BY-NC-SA.
- **More, with permission.** Makers of lesson videos with a printed tab can give the original file and a written yes. A reader for printed tabs then
  labels hours of video by itself. That is the way to scale; it waits until the benchmark shows that more data helps.

## Local first

Everything here runs on the development machine. **Gate A, private storage at Hugging Face,** opens only when a training job elsewhere needs the
data or the disk is full. See [gates](../README.md#services-and-gates). The second place of FR-012 is the owner's Google Drive.

## Assumptions

- Using GuiFiR in private experiments for a proof of concept that isn't offered to anybody is non-commercial research.

## Decided on 2026-12-27

- **Existing videos instead of own recordings.** Recording comes back only if a measurement shows a gap that no existing source fills.
- There is no other learning database yet: this mission makes it.
- No external drive.

## Out of scope

Training models; a public upload page; publishing the database.
