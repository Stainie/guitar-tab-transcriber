"""What an instrument, a note and a note file are. Only the standard library is imported here.

The document for people who write or read the files is docs/note-format.md.
"""
from .instrument import InstrumentError, InstrumentProfile, Position
from .notefile import (Maker, Message, Note, NoteFile, NoteFileError, NotJSONError, Violation,
                       check, read, write)
