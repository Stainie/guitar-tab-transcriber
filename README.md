# Guitar tab transcriber

Give it a video or a recording of someone playing guitar or bass and it writes the tablature. It runs on your own
computer: no account, no website, nothing is uploaded.

**Where it stands.** This is an early prototype on the way to a proof of concept.

- **No accuracy has been measured.** Don't trust a tab it writes without checking it by ear.
- It hears **one note at a time**. It can't transcribe chords yet.
- `--video`, which also looks at the hands and the neck, is **experimental and off by default**. Today it adds wrong
  notes.

What gets built next, and in which order: [`kitty-specs/README.md`](kitty-specs/README.md).

## Install

You need Python 3.10 and [ffmpeg](https://ffmpeg.org/) (with `ffprobe`) on the PATH. So far it has only been run on
Linux. From the root of the repository:

```bash
python3 -m venv venv
PIP_CONSTRAINT=constraints.txt PIP_BUILD_CONSTRAINT=constraints.txt venv/bin/pip install -r requirements.txt
```

The download is large, mostly TensorFlow and MediaPipe. `crepe` is built on your computer and fetches its model weights
from GitHub while it is built. Its build needs an older `setuptools`: the two variables make sure that a newer pip uses
it too.

## Use

```bash
venv/bin/python main.py song.mp4
venv/bin/python main.py bass.wav --strings 4 --tuning drop-d
venv/bin/python main.py song.mp4 --tuning "D2 A2 D3 G3 A3 D4" --capo 3 -o results
```

| Argument | Meaning | Default |
|---|---|---|
| `INPUT` | video or audio file, anything ffmpeg reads | |
| `--strings` | 4 to 8 | from the notes in `--tuning`, else 6 |
| `--tuning` | a name, or the notes from low to high with octave | `standard` |
| `--capo` | fret of a capo over all strings; a partial capo isn't supported | 0, none |
| `--frets` | frets on the neck, counted from the nut | 22 |
| `--video` | also use the picture (experimental) | off |
| `-o`, `--output` | folder for the results, made if needed | `data/output` |

A 3-minute video takes 25 s and 1.2 GB of memory from sound alone, and 6 min 53 s and 1.4 GB with `--video`
(measured on the development machine, without a graphics card).

## Instruments

4 to 8 strings in any tuning that goes up from the lowest string to the highest. Re-entrant tunings, as on a ukulele,
are not supported. Notes can be written with `#` or `b`, separated by spaces or commas.

| Tuning name | For this many strings |
|---|---|
| `standard`, `half-step-down`, `whole-step-down` | 4 to 8 |
| `drop-d` | 4, 6 |
| `drop-a` | 5, 7 |
| `drop-e` | 8 |
| `drop-c`, `dadgad`, `open-g`, `open-d`, `open-e` | 6 |

## Output

For `song.mp4` it writes two files, replacing those of an earlier run.

**`song.tab.txt`**, the tab, with the highest string on top. Frets count from the capo:

```text
Guitar tab: song.mp4 (3.6 s)
6 strings, standard tuning (E2 A2 D3 G3 B3 E4), no capo
Note: assumed, as not given: 6 strings, standard tuning, no capo.
Note: the picture was not used; add --video to try it.
Note: 1 note the instrument can't play, E1; check --tuning and --capo.

0:00
e|-------------0----------------
B|----------1------1------------
G|-------2------------2---------
D|----2-------------------------
A|-0------------------------0---
E|------------------------------

Not placed: 0:02.8 E1
9 notes
```

Notes the instrument can't play are listed under "Not placed", not dropped or moved.

**`song.notes.json`**, every note with its times, pitch, string and fret. The format is described in
[`docs/note-format.md`](docs/note-format.md). To check a note file, also one written by hand:

```bash
venv/bin/python -m src.notes data/output/song.notes.json
```

A wrong argument or a file that can't be read gives one line that says why, and exit code 2. A file without sound or
without notes still gives both files, with a message.

## Tests

The tests need ffmpeg, but no demo clip and no network. Most of them need only a small environment:

```bash
python3 -m venv venv-test
venv-test/bin/pip install -r requirements-dev.txt
venv-test/bin/python -m pytest -q
```

The heavy tests load TensorFlow and MediaPipe. In the environment from "Install":

```bash
PIP_CONSTRAINT=constraints.txt PIP_BUILD_CONSTRAINT=constraints.txt venv/bin/pip install -r requirements-dev.txt
venv/bin/python -m pytest -q -m heavy
```

The tests say that the program does what it is meant to do with input whose answer is known. They say nothing about how
well it transcribes real playing.

## Models and licences

Every model the program uses has an entry in [`data_registry/`](data_registry/), with its source, its licence, what
that licence allows and what is still unknown.

The program itself is under the [GNU AGPL-3.0](LICENSE).
