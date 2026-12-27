# WP04, review 1: approved, with four findings to fix now. All REAL.

The reviewer's scripts are in the scratch folder `review04`. Solve 1 to 3 where `src/video/analysis.py` translates the result of the fusion (`_join`, `_note`, `_one_at_a_time`), not by changing the heuristics (C-002).

1. **A heard note disappears** when the picture's note wins (`video_priority`, `video_weighted`): E2 heard from 1.0 to 2.0 s, a finger seen on string 5, fret 3: only the G4 is left. Rule: every heard note comes out. When the fusion chose the picture's note
   instead, the heard one stays as it was heard, next to it. The number of notes with origin `audio` or `both` is never below the number of heard notes: test with random cases and a fixed seed.
2. **A finger that stays down cuts the heard note:** B2 heard from 1.0 to 2.0 s, the same place seen in 15 frames: the note ends at 1.067 s and 14 notes follow. Rule: a sighting never shortens a heard note. A `video` note that starts on a string while a heard note
   sounds there is dropped. A later heard note still ends an earlier one of any origin.
3. **The heard onset is replaced by the frame's time** when both agree (up to 0.15 s). Rule: a note with origin `both` has the onset and the end that were heard, unless a later heard note takes its string.
4. **`src/video/frame_extractor.py`:** false "its times don't fit the file" on complete AVI, mpg and vob files, because OpenCV gives the last frames position 0. Within half a second of the end that is no jump: stop quietly.
