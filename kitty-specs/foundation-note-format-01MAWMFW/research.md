# Decisions

Facts were read in the code or measured on 2026-12-27.

| # | Decision | Why | Not chosen |
|---|---|---|---|
| 1 | The note file is JSON with one whole number as version. A field that isn't in the document is a violation | People and every language can read it; a typing error such as `confidnce` is found | Parquet (not readable by eye), MIDI or JAMS (no string, fret, capo and profile together); minor versions |
| 2 | The profile stores the tuning as MIDI numbers, string 0 first. The command takes a name or notes with octave | One meaning in the file, the usual words at the command | Notes without octave: `A` on 7 strings is ambiguous |
| 3 | String 0 is the lowest, so a tuning may not go down from one string to the next. Re-entrant tunings (ukulele, Nashville) are refused with a message | Follows FR-004 | Sorting them silently |
| 4 | Default 22 frets, counted from the nut. The highest fret in a tab is `frets - capo`. `--frets` changes it | The present value; a capo doesn't make the neck longer | |
| 5 | `string` and `fret` may be left out, together. `confidence` may be left out: not measured. `origin` may be left out: not found by the program, so made by a person | Pitches outside the instrument are kept, not dropped or moved; no invented numbers; missions 3 and 4 need notes made by hand; the three values of FR-004 stay | A fourth origin |
| 6 | No octave correction at all | FR-006 allows none. On the three demo clips the old one never fires (0 of 86 notes), and it spoils 28 of 138 exact pitches | An optional step that nobody needs yet |
| 7 | The mapper is one search over the whole piece: low frets, little hand movement, strings all different within a chord. Its costs are plain and untuned | Replaces three passes with special cases; mission 2 needs "a simple position search" that takes chords; mission 6 replaces it | Keeping the old passes; learning anything now |
| 7a | A chord is a chain: each note within 30 ms of the one before it, none ended yet | A strum over six strings takes longer than 30 ms in total; found in the review of WP02 | 30 ms counted from the first note. Known limit: more than 33 notes a second that all ring on become one chord, and some stay unplaced |
| 8 | A second note on a ringing string ends the first | As on a real string, and FR-004's format requires it | |
| 9 | Sound comes from ffmpeg directly, with silence in front if the sound starts later than the file, and in every hole from 20 ms | Audio and video streams start at different moments (demo clip: 0.04 s apart); pydub loses that | pydub, librosa for reading files |
| 10 | CREPE runs in pieces of 30 s and is smoothed once over the whole. Each frame is normalised by itself, so the result is the same as in one piece | Memory | Overlapping pieces, results that differ at the seams |
| 11 | A file without sound or picture, or without notes, gives both output files, a message and exit code 0. An unreadable file or a wrong argument gives exit code 2 and one line, no traceback | FR-007, SC-1 | |
| 12 | `src/video` and `src/fusion` stay, behind `--video`, off by default. Mission 7 removes the detector, mission 8 the fusion | C-002; without sound the picture is "whatever can still be done" | Deleting them now; improving them |
| 13 | The two invented factors (0.9 and 5.0) leave the score; the average goes over what was measured. A note's confidence in the file is CREPE's own, or absent | Finding 7 | |
| 14 | Line 0 of the detected strings, the top one in the picture, stays string 0. The labels drawn on the picture were the wrong part and now come from the profile | Finding 5. In the usual picture the lowest string is on top. Other layouts: mission 7 | |
| 15 | Removed because they are broken by or repeated in this mission: `test_fusion_phase3.py`, `test_video_phase2.py`, `debug_fusion.py`, `diagnose_mapping.py`, `validate_setup.py`. `verify_accuracy.py` stays: mission 2 removes it | Git keeps them | |
| 16 | The GitHub workflow, `pyproject.toml` and `constraints.txt` come from a session of their own (on main as 97b9b90). This mission adapts them to its tests, cleans `requirements.txt` and adds `requirements-dev.txt`, a small list for the tests | Two versions of one workflow help nobody | |
| 17 | The registry is `data_registry/<name>.yaml`, one file per model or dataset | Mission 3 already names that place | |

## Licences, read at the source

- CREPE: MIT ([LICENSE](https://raw.githubusercontent.com/marl/crepe/master/LICENSE)). The README says nothing apart about the weights and names their
  training data: MIR-1K, Bach10, RWC-Synth, MedleyDB, MDB-STEM-Synth, NSynth. MDB-stem-synth is
  [CC BY-NC 4.0](https://zenodo.org/records/1481172). Using CREPE to detect pitch is fine; that its training data are partly non-commercial goes into the registry.
- MediaPipe: Apache-2.0 for the repository. The licence on the model card of the hand model wasn't found; the registry says so.
- librosa: ISC.

## Before the change

Sound only, commit 5979a7c, CREPE tiny: 35, 43 and 8 notes on the three clips, heard pitches 45 to 69, peak 1.0 GB for all three.
No accuracy follows from this: there is no reference.

## Found while building

- The demo video has a hole of 40 ms at the start of its sound (packets end at 0.023 s and go on at 0.063 s). The prototype closed it, so its notes came 40 ms before the picture. With the hole kept, the clip gives 33 notes instead
  of 35: three blips of 50 to 70 ms are gone and one note is new. The number depends on how the frames fall; it says nothing about accuracy.
- Files whose clock jumps (recordings joined byte by byte) are refused, with a command that converts them.
- For mission 6 (chords) and mission 8 (fusion): with `--video`, when two notes are heard at the same moment and the picture moves one of them to the string of the other, the other keeps its pitch, times and confidence but loses its string. That
  can't happen while one note at a time is heard.
- Memory and time on 185.7 s of video (a demo clip repeated), development machine without a graphics card: 1.2 GB and 25 s from sound alone, 1.4 GB and 6 min 53 s with `--video`.
