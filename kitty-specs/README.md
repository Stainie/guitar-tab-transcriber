# Missions

The one list of what gets built, in which order, by which session. One mission is one Claude Code session in its own
checkout. Update the state here in the same PR that changes it.

**Goal of the proof of concept:** give the program a video of someone playing guitar, plus strings, tuning and capo, and get
the same video back with the right tab running along.

| Wave | # | Mission | Delivers | Needs | Gate | State |
| ---- | - | ------- | -------- | ----- | ---- | ----- |
| 1 | 1 | [foundation-note-format](foundation-note-format-01MAWMFW/spec.md) | A command that works, instrument profile, one note format, tests | – | – | Agreed |
| 2 | 2 | [accuracy-benchmark](accuracy-benchmark-01MAWMFX/spec.md) | Honest scores on public data, with baselines | 1 | – | Agreed |
| 2 | 3 | [training-data](training-data-01MAWMFY/spec.md) | The learning database: existing videos and sound with their tabs | 1 | maybe A | Agreed |
| 2 | 4 | [tab-player-overlay](tab-player-overlay-01MAWMG1/spec.md) | The tab running along with the video; Guitar Pro export | 1 | – | Agreed |
| 2 | 5 | [browser-inference-check](browser-inference-check-01MAWNH0/spec.md) | Whether models can run in the visitor's browser, and how large they may be | – | – | Agreed |
| 3 | 6 | [guitar-audio-model](guitar-audio-model-01MAWMFZ/spec.md) | Chords, and which string, from sound | 1, 2, 5, part of 3 | maybe B | Agreed |
| 3 | 7 | [fretboard-hand-tracking](fretboard-hand-tracking-01MAWMG0/spec.md) | Strings, frets and fingers in every frame | 1, 5, marked frames of 3 | maybe B | Agreed |
| 4 | 8 | [audio-video-fusion](audio-video-fusion-01MAWMG2/spec.md) | Both together, and proof that the video helps. **Completes the proof of concept** | 6, 7, video test group of 3 | – | Agreed |
| 5 | 9 | [tab-correction-editor](tab-correction-editor-01MAWNH1/spec.md) | Repair wrong notes by clicking and dragging | 4, better after 8 | – | Agreed |

Missions in one wave can run side by side. States: Agreed (spec), Planned, Building, In review, Merged.

**Fastest visible result:** 1, then 4, then step 1 of mission 6 (a ready-made model). That gives a usable audio-only version
on your own video before any training, without a single account.

## Start a session

Mission 1 can run in this checkout. For the others, each gets a folder of its own (after mission 1 is merged):

```bash
.claude/skills/tab-develop/scripts/new-clone.sh accuracy-benchmark
```

The script prints the command that starts the session. By hand, the prompt is the same for every mission:

> Run mission `<slug>`. Load the skill tab-develop and follow its mission recipe. Start with the spec's open decisions.

**Side by side on one machine:** at most two sessions at once on 7 GB of memory. Heavy jobs wait for each other through
`heavy.sh`; that works only if every session uses it. Missions 2 and 3 both touch the reading of datasets: 2 owns GuitarSet, 3 owns
the registry's groups and all other data. Mission 1 changes nearly every file, so nothing runs beside it.

## Decided on 2026-12-27

1. **Local first.** Everything runs on the development machine until a measurement shows that it can't. Then a gate opens.
2. Three small parts (sound, picture, both) instead of one large model. Ready-made first, then train what the benchmark shows is weak.
3. The learning database is made from **existing** videos and sound, downloaded where that is allowed; nobody records anything for now. Not from YouTube.
   Form: files plus one table, on the development machine. [Details](training-data-01MAWMFY/spec.md#the-form-of-the-database).
4. Published weights are trained on data that allows it. Data for research only stays in experiments.
5. Sound alone decides until mission 8 proves that the video adds at least 5 points.
6. The tab strip in time comes first, notes on the moving neck second.
7. Models in the visitor's browser are the goal, so they stay small and exportable. Mission 5 tests that early.
8. The correction editor is the first thing after the proof of concept.
9. Tunings, capo, bass and 7 or 8 strings count from the start. Sheet music for piano has no influence on any decision now.
10. Measured accuracy is published, the weak results included.
11. The licence is AGPL-3.0: free for everybody, and whoever offers a changed version must publish it too.

## Services and gates

No outside service is needed now. Nobody opens an account "to be ready": a session that reaches a gate stops that part, tells the
owner, and goes on with the rest.

| Gate | Service | Opens when | Missions | Cost |
| ---- | ------- | ---------- | -------- | ---- |
| A | Hugging Face: private storage for data and models | A job elsewhere needs the data, or the disk is full | 3 | 0 to 100 GB |
| B | Kaggle: GPU for training | A run worth doing takes over 12 hours or 5 GB here, **by measurement** | 6, 7 | 0, about 30 hours a week |
| C | Modal: GPU for scripted jobs | Kaggle's limits get in the way | 6, 7 | 0 within a monthly credit; a limit on spending is set first |
| D | Static hosting and a domain name | The website is started, after mission 9 | later | hosting about 0, a domain yearly |
| E | GitHub Sponsors or Liberapay: donations | The website is public | later | a share of the gifts |

**What the session says at a gate:** which service, why now (with the measured numbers), which free level, the most it can cost, and which
item with which fields to make in 1Password. Prices and limits are checked again at that moment.

**Keys** are in 1Password and nowhere else. The repository holds references (`op://…`), never values. How: skill `tab-experiment`.

## Later, not specified yet

| Subject | Note |
| ------- | ---- |
| Website with upload | Its shape follows from mission 5 |
| Recognise strings, tuning and capo | Starts from the warning in mission 8 |
| Learning from corrections | Only with the user's separate consent |
| Other instruments, sheet music for piano | The note format allows notes without string and fret |
