# Work packages: foundation-note-format

One lane, in order. Details are in the prompt files; the rules they share are in `data-model.md` and `contracts/cli.md`.

## WP01: Instrument profile and note format

**Prompt**: `tasks/WP01-instrument-and-note-format.md`
**Dependencies**: none

- [x] T001 Instrument profile and tunings (WP01)
- [x] T002 Check that reports every violation (WP01)
- [x] T003 Note, NoteFile, read and write (WP01)
- [x] T004 Command that checks a file (WP01)
- [x] T005 Documentation of the format (WP01)

## WP02: Notes from a pitch track, mapper and text tab

**Prompt**: `tasks/WP02-mapper-and-text-tab.md`
**Dependencies**: Depends on WP01

- [x] T006 Notes from pitch track and attacks (WP02)
- [x] T007 Mapper that keeps every pitch (WP02)
- [x] T008 Text tab that shows every note (WP02)
- [x] T009 Remove the old passes (WP02)

## WP03: Media, sound, pipeline and command

**Prompt**: `tasks/WP03-sound-pipeline-command.md`
**Dependencies**: Depends on WP01, WP02

- [x] T010 Probe a file (WP03)
- [x] T011 Sound on the file's clock (WP03)
- [x] T012 CREPE in pieces (WP03)
- [x] T013 Pipeline (WP03)
- [x] T014 Command (WP03)

## WP04: Video and fusion behind --video

**Prompt**: `tasks/WP04-video-behind-a-switch.md`
**Dependencies**: Depends on WP03

- [x] T015 Stream frames (WP04)
- [x] T016 add_picture (WP04)
- [x] T017 Instrument in all video and fusion parts (WP04)
- [x] T018 No invented numbers (WP04)

## WP05: Install, registry, documentation and clean-up

**Prompt**: `tasks/WP05-install-registry-docs.md`
**Dependencies**: Depends on WP04

- [x] T019 Requirements (WP05)
- [x] T020 Registry (WP05)
- [x] T021 Remove old scripts (WP05)
- [x] T022 README, CLAUDE.md, tab-domain (WP05)
