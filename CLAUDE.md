# Guitar tab transcriber

Turns a video of someone playing guitar into tablature that runs along with that video. It listens **and** looks: the sound
says which notes, the hand says where on the neck. Free for users. This repository is **public**, under AGPL-3.0.

**Now:** working towards a proof of concept on one computer: video in, plus number of strings, tuning and capo; the same video
with its tab out. No website, accounts or editor yet. What gets built and in which order: [`kitty-specs/README.md`](kitty-specs/README.md).

## State of the code (2026-12-28)

`main.py` works: video or audio in, text tab and note file out. It hears one note at a time (CREPE); no accuracy has ever been
measured. `--video` is experimental, off by default, and adds wrong notes. Details:
[mission 1](kitty-specs/foundation-note-format-01MAWMFW/spec.md). Don't build on `src/video` and `src/fusion` or tune their
thresholds (`config/`): missions 6 to 8 replace them and the pitch detector.

| Path | What it is |
| --- | --- |
| `src/notes` | Instrument profile and note file ([format](docs/note-format.md)) |
| `src/audio` | Sound (ffmpeg), pitch (CREPE), note onsets (librosa) |
| `src/video`, `src/fusion` | Hands (MediaPipe), fretboard (OpenCV), fixed weights |
| `src/transcription` | Pitch to string and fret, text tab |
| `src/pipeline.py` | Runs it all; `TranscriptionPipeline(profile, use_video=False)` |
| `data_registry/` | Models and datasets with their licences |
| `data/`, `venv/` | Not in git. Three demo clips, about 20 seconds in total |

## Commands

```bash
python3 -m venv venv && PIP_CONSTRAINT=constraints.txt PIP_BUILD_CONSTRAINT=constraints.txt \
  venv/bin/pip install -r requirements.txt -r requirements-dev.txt   # Python 3.10, about 3 GB; needs ffmpeg
venv/bin/python -m pytest -q                       # the light tests
H=.claude/skills/tab-develop/scripts/heavy.sh      # one heavy job at a time on this machine
$H venv/bin/python -m pytest -q -m heavy           # the tests with TensorFlow and MediaPipe
$H venv/bin/python main.py data/input/<clip>.mp4   # see --help
```

GitHub Actions ([`ci.yml`](.github/workflows/ci.yml)) runs both kinds of test, the linters and a check for files that don't belong in a
public repository, on every PR and on `main`. A new or newer dependency also changes `constraints.txt`.

## How work is done

- **Before the first edit to code, load the skill `tab-develop`.** It chooses between a direct change, a one-page brief with an
  implementer and a reviewer, and a Spec Kitty mission. Say which and why; don't ask the owner to choose.
- Metrics, training runs, datasets or models: skill `tab-experiment`.
- **Second brain:** an Obsidian vault next to the repository (`../guitar-tab-second-brain`) holds the vision, diary, research and open
  questions. Look there at the start of a subject; record at the end what a future session would miss. Skill `tab-second-brain`.
- Specs, plans and work packages are in `kitty-specs/`, made with Spec Kitty 3.1.9.
- Commit, push and open PRs when the owner asks. Merging to `main` is up to the owner. After a merge, delete the merged branch, here and on
  GitHub, once you have checked that nothing exists only there.

## Rules that are easy to break

The full list is in the skill `tab-domain`; read it before you write or review code about notes, video or metrics.

- String 0 in code is the **lowest-pitched** string. Frets count from the capo.
- Strings, tuning and capo are input. No `6`, no fixed string names.
- Never assume where the headstock is, that the player is right-handed, or that the guitar stays still.
- No accuracy claim without dataset, split, metric and baseline. The demo clips are smoke tests: never tune on them.
- No dataset, model or dependency without checking its licence at the source. Non-commercial data never trains published weights.
- No media, datasets, weights, personal notes or names of people in this repository.
- **Local first.** No outside service until a gate in `kitty-specs/README.md` opens by measurement. Then tell the owner what to open.
- Keys are in 1Password only. The repository holds `op://` references, never values. Never print or ask for a key.
- 7 GB of memory and no CUDA: heavy runs, small training runs included, only through `heavy.sh`.
