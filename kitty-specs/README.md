# Missions

The one list of what gets built, in which order, by which session. One mission is one Claude Code session in its own
checkout. Update the state here in the same PR that changes it.

**Goal of the proof of concept:** give the program a video of someone playing guitar, plus strings, tuning and capo, and get
the same video back with the right tab running along.

| Wave | # | Mission | Delivers | Needs | State |
| ---- | - | ------- | -------- | ----- | ----- |
| 1 | 1 | [foundation-note-format](foundation-note-format-01MAWMFW/spec.md) | A command that works, instrument profile, one note format, tests | – | Spec ready |
| 2 | 2 | [accuracy-benchmark](accuracy-benchmark-01MAWMFX/spec.md) | Honest scores on public data, with baselines | 1 | Spec ready |
| 2 | 3 | [training-data](training-data-01MAWMFY/spec.md) | Lawful data, own recordings with video, safe storage | 1 | Spec ready |
| 2 | 4 | [tab-player-overlay](tab-player-overlay-01MAWMG1/spec.md) | The tab running along with the video; Guitar Pro export | 1 | Spec ready |
| 3 | 5 | [guitar-audio-model](guitar-audio-model-01MAWMFZ/spec.md) | Chords, and which string, from sound | 1, 2, part of 3 | Spec ready |
| 3 | 6 | [fretboard-hand-tracking](fretboard-hand-tracking-01MAWMG0/spec.md) | Strings, frets and fingers in every frame | 1, marked frames of 3 | Spec ready |
| 4 | 7 | [audio-video-fusion](audio-video-fusion-01MAWMG2/spec.md) | Both together, and proof that the video helps | 5, 6, test set of 3 | Spec ready |

Missions in one wave can run side by side. States: Spec ready, Planned, Building, In review, Merged.

**Fastest visible result:** 1, then 4, then step 1 of mission 5 (a ready-made model). That gives a usable audio-only version
on your own video before any training.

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

## After the proof of concept

Not specified yet, on purpose: what comes out of mission 7 decides their shape.

| Subject | Note |
| ------- | ---- |
| Correction editor | Drag, change, lengthen notes. Even the best published models are wrong often enough to need it, so it comes first |
| Website with upload | Models in the visitor's browser would keep hosting near zero and videos private. Test that in one day before choosing |
| Recognise strings, tuning and capo | Starts from the warning in mission 7 |
| Learning from corrections | Only with the user's separate consent |
| Donations | GitHub Sponsors or Liberapay take the smallest share |
| Other instruments, sheet music for piano | The note format allows notes without string and fret |
