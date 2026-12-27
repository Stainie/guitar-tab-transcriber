---
affected_files: []
cycle_number: 2
mission_slug: foundation-note-format-01MAWMFW
reproduction_command:
reviewed_at: '2026-12-27T22:10:18Z'
reviewer_agent: unknown
verdict: rejected
wp_id: WP01
---

# WP01, review 1: rejected. All REAL.

Paths from the worktree root. The reviewer's scripts: <scratch>/review01 (`fuzz.py`, `doc.py`, `mut.py`).

1. **must-fix, `src/notes/notefile.py` `write`/`_round_times`:** a NoteFile that passes the check can be written as a file that `read` refuses, when it uses the 0.001 s allowance:
   - overlap: notes on string 1 (5.12075, 5.42175) and (5.42075, 5.72075), duration 10
   - end: duration 7.26565, note (6.76565, 7.26665)
   - very short last note: duration 5.73752, note (5.738474336534068, 5.738488463506611)
   Wanted: whatever passes the check can be written, is read back without violations, and writing it again gives the same bytes. No time moves by more than 0.001 s. A sensible way: the check compares times
   rounded to the 4 decimals that are written, and a note that rounds to nothing gets its onset moved back when its offset can't move forward. Another way is fine if it is simpler.
   Test: the three cases, and a fuzz with a fixed seed that uses the allowance on purpose (overlaps, ends, starts, notes shorter than a step), under 2 s.
2. **`docs/note-format.md`:** say that `string`, `fret`, `frets` and the numbers in `tuning` are whole numbers without a decimal point, and that `profile.name`, when given, isn't empty.
3. **Empty lists and double keys:** the document says that an empty `messages` or `alternatives` list is allowed and means the same as leaving it out; the check allows an empty `alternatives` on a note without a position too.
   A field that is there twice in one object is an error that names the field, as unreadable JSON (exit code 2), and the document says so.
4. **Tests that miss a limit:** an excess of 0.002 s is refused for start, end and overlap; confidence 0 and 1, and tuning notes 0 and 127, are accepted; the minimum duration of one step in `write`.
5. **`src/notes/__main__.py`:** a field name that the terminal can't print (`{"\ud800": 1}`) gives a traceback. Print it escaped.
