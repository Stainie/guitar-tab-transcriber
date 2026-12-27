"""python -m src.notes FILE: check a note file."""
import argparse
import sys

from .notefile import NoteFileError, NotJSONError, read


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.notes", description="Check a note file.")
    parser.add_argument("file", help="the note file (.notes.json)")
    path = parser.parse_args(argv).file
    sys.stdout.reconfigure(errors="backslashreplace")  # a field name can hold anything; stderr does this by itself
    try:
        note_file = read(path)
    except (NotJSONError, OSError) as error:
        print(" ".join(str(error).split()), file=sys.stderr)
        return 2
    except NoteFileError as error:
        for violation in error.violations:
            print(violation)
        return 1
    count = len(note_file.notes)
    print(f"valid: {count} note{'' if count == 1 else 's'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
