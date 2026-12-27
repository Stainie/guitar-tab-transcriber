#!/usr/bin/env python3
"""The command: python main.py INPUT. See --help."""
import argparse
import logging
import os
import sys
import tempfile
import warnings
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

from src.media import MediaError
from src.notes import InstrumentError, InstrumentProfile, Message, write
from src.pipeline import TranscriptionPipeline, note_name
from src.transcription.tab_generator import render_tab

NO_PARTIAL_CAPO = "A partial capo isn't supported."


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # one line, not the usage too
        self.exit(2, f"{self.prog}: {message}\n")


def _capo(text):
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a fret number. {NO_PARTIAL_CAPO}") from None


def _parser():
    parser = _Parser(prog="main.py", description="Write the guitar tab of a video or audio file.")
    parser.add_argument("input", metavar="INPUT", help="video or audio file, anything ffmpeg reads")
    parser.add_argument("--strings", type=int, help="4 to 8 (default: from the notes in --tuning, else 6)")
    parser.add_argument("--tuning", metavar="NAME_OR_NOTES",
                        help='a name (drop-d) or the notes from low to high with octave ("D2 A2 D3 G3 B3 E4") '
                             "(default: standard)")
    parser.add_argument("--capo", type=_capo, metavar="FRET",
                        help=f"fret of a capo over all strings (default: 0, none). {NO_PARTIAL_CAPO}")
    parser.add_argument("--frets", type=int, default=22, help="frets on the neck (default: 22)")
    parser.add_argument("--video", action="store_true",
                        help="also use the picture; experimental: it adds wrong notes today")
    parser.add_argument("-o", "--output", metavar="DIR", default="data/output",
                        help="folder for the results, made if needed (default: data/output)")
    return parser


def _quiet():
    """Keep what TensorFlow, MediaPipe and old packages say about themselves off the screen."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("GLOG_minloglevel", "2")
    for name in ("tensorflow", "absl"):
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")


def _instrument(profile):
    notes = " ".join(map(note_name, profile.tuning))
    tuning = f"{profile.name} tuning ({notes})" if profile.name else f"tuned to {notes}"
    capo = f"capo on fret {profile.capo}" if profile.capo else "no capo"
    return f"{profile.strings} strings, {tuning}, {capo}, {profile.frets} frets"


def _assumed(arguments, profile):
    """The message about what was not given, or nothing."""
    assumed = []
    if arguments.strings is None and (arguments.tuning is None or profile.name):
        assumed.append(f"{profile.strings} strings")
    if arguments.tuning is None:
        assumed.append("standard tuning")
    if arguments.capo is None:
        assumed.append("no capo")
    if not assumed:
        return []
    return [Message("default_instrument", f"Assumed, as not given: {', '.join(assumed)}.")]


def _save(note_file, notes_path, tab_path):
    """Write both files or neither: made aside first, then moved over those of an earlier run."""
    folder = notes_path.parent
    new_folders = [f for f in (folder, *folder.parents) if not f.exists()]
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".", dir=folder) as aside:
            new_notes, new_tab = Path(aside, "notes"), Path(aside, "tab")
            write(note_file, new_notes)
            new_tab.write_text(render_tab(note_file), encoding="utf-8")
            earlier = notes_path.read_bytes() if notes_path.is_file() else None
            os.replace(new_notes, notes_path)
            try:
                os.replace(new_tab, tab_path)
            except OSError:
                if earlier is None:
                    notes_path.unlink()
                else:
                    notes_path.write_bytes(earlier)
                raise
    except OSError:
        for new in new_folders:
            with suppress(OSError):
                new.rmdir()
        raise


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # a file name may hold what the screen can't show
        stream.reconfigure(errors="replace")
    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        profile = InstrumentProfile.create(arguments.strings, arguments.tuning, arguments.capo or 0, arguments.frets)
    except InstrumentError as error:
        parser.error(f"{error} {NO_PARTIAL_CAPO}" if "capo" in str(error) else str(error))
    folder = Path(arguments.output)
    try:
        if folder.exists() and not folder.is_dir():
            parser.error(f"{folder} is a file, not a folder for the results.")
    except OSError as error:  # inside a folder that is closed to us
        parser.error(f"The results can't be written in {folder}: {error.strerror}.")

    _quiet()
    try:
        note_file = TranscriptionPipeline(profile, use_video=arguments.video).process(arguments.input)
        note_file = replace(note_file, messages=(*_assumed(arguments, profile), *note_file.messages))
    except MediaError as error:
        parser.error(str(error))
    except OSError as error:
        parser.error(f"{error.filename or arguments.input}: {error.strerror or error}")

    stem = Path(arguments.input).stem
    tab_path, notes_path = folder / f"{stem}.tab.txt", folder / f"{stem}.notes.json"
    try:
        _save(note_file, notes_path, tab_path)
    except OSError as error:
        parser.error(f"The results can't be written in {folder}: {error.strerror or error}.")

    print(f"Tab:       {tab_path}")
    print(f"Note file: {notes_path}")
    print(f"Instrument: {_instrument(profile)}")
    print(f"Notes: {len(note_file.notes)}")
    for message in note_file.messages:
        print(f"Note: {message.text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
