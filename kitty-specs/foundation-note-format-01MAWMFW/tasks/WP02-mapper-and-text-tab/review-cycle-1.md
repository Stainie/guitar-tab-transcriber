# WP02, review 1: approved, with three findings. All REAL; fix them before WP03.

The reviewer's scripts are in the scratch folder `review02` (`fuzz.py`).

1. **A strum is one chord.** The rule was "within 30 ms of the first note", which splits a strum that is slower in total: the barre 45 52 57 61 64 69 with one string every 10 ms loses 61 after 10 ms and gets two shapes.
   New rule, also in `contracts/cli.md` now, for the mapper and the columns of the tab: a note belongs to the chord when it starts within 30 ms of the note **before** it, **and** no note of that chord has ended by then. Expected: the three
   strums of the review (this one, 43 50 55 59 62 67, 47 54 59 62 66 71), at 6, 10 and 25 ms per string, ringing to 2 s, give the same shape as the chord struck at once, with nothing cut, in one column.
2. **Two attacks in quick succession:** pitch 40 from 0 to 0.025 s, then 40 from 0.025 to 1.0 s: both on string 0 (follows from the second half of the rule above). For notes that keep no string, the tab's heading becomes **"Not placed:"** instead of
   "Not on this instrument:", because the reason may be either one; the messages say which.
3. **Test for the times above the blocks** when dense notes push the tab to the right: put it into the test of the fast scale. A time computed from the column alone must make it fail.
