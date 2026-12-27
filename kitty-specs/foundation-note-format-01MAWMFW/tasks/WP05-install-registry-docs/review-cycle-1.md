# WP05 and final review, round 1: rejected. All six findings real, all fixed

1. Home path in the history: the branch is pushed as one squashed commit on top of origin/main, never the working branches.
2. `verify_accuracy.py` refuses files with the format `guitar-tab-notes`; decision 15 stands. Test: `tests/test_verify_accuracy.py`.
3. `quickstart.md` has the README's install command.
4. State of the mission in `kitty-specs/README.md` and `spec.md`.
5. With `--video` the pitch of a heard note never changes: when the old fusion moves it by an octave, the note stays as it was heard.
6. The example tab in `README.md` and `contracts/cli.md` is output of `render_tab`, without a chord.

Also, from the SC-3 test: `docs/note-format.md` lists the message codes, says that `alternatives` may be incomplete and that notes on one string may touch.
