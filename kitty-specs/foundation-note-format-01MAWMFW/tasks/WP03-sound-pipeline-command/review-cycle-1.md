---
affected_files: []
cycle_number: 1
mission_slug: foundation-note-format-01MAWMFW
reproduction_command:
reviewed_at: '2026-12-27T22:44:40Z'
reviewer_agent: unknown
verdict: rejected
wp_id: WP03
---

# WP03, review 1: rejected. All REAL.

The reviewer's files and scripts are in the scratch folder `review03` (`t.py`, `b.py`, `heavy.py`, folders `b/` and `c/`).

1. **must-fix, `src/audio/extractor.py`, `aresample=…:async=1`:** ffmpeg fills only holes above `min_hard_comp`, 0.1 s by default. After a hole of 40 to 95 ms everything comes out 46 to 93 ms early, and many small holes add up. `min_hard_comp=0.01`
   repaired two files for the reviewer; try it, or a better way, on `hole80.mkv`, `holes20.mkv`, the slow clock, and every container that passed. Tests with one hole of 80 ms and with several of 10 ms: later clicks within 20 ms.
   Normal files must not get clicks or gaps from it: compare a plain wav, an mp4 with AAC and an mp3 with a decode without the filter.
2. **must-fix, `-copyts`:** when the file's clock jumps back (`cat a.ts a.ts > join.ts`), half the sound disappears without a word.
3. **should-fix:** a large jump forward (a 358 kB file with a gap of 3,000 s) makes an array of that length.
   **For 2 and 3 together:** we don't repair such clocks. `probe` finds them, from the times of the sound's packets (demuxing only, no decoding, memory not in proportion to the file's data), and raises `MediaError`:
   one sentence that the file's clock jumps, with the way out (convert it with ffmpeg first; try that the command you name works on `join.ts`). Back by more than 0.5 s, or forward by more than 600 s. Small steps back between
   packets that ffmpeg handles by itself are fine. Report what it costs in time on a ten-minute file.
4. **should-fix, `src/pipeline.py`:** ffprobe estimates the length of some files with sound only (raw AAC, VBR mp3 without a header) far too long: a wrong `duration` and a false `sound_ends_early`. With sound only, the decoded length is the duration.
5. **should-fix, `main.py`:** a file name that isn't valid UTF-8 (`uni\xff.wav`) gives a traceback after the note file was written. Such a name must work: characters that can't be shown are replaced in the texts and on the screen, not in the
   path. And in general: when one of the two files can't be written, there is one line, exit code 2, and no half result.
