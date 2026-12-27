"""The instrument: strings, tuning, capo and frets, and what follows from them.

String 0 is the lowest-pitched one. Frets count from the capo. Pitches are MIDI numbers.
"""
import re
from dataclasses import dataclass

MIN_STRINGS, MAX_STRINGS = 4, 8
MAX_FRETS = 36

_STRING_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_LETTERS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NOTE = re.compile(r"([A-Ga-g])([#b]?)(-?\d)?")

_SIX = (40, 45, 50, 55, 59, 64)  # E2 A2 D3 G3 B3 E4
_STANDARD = {
    4: (28, 33, 38, 43),  # E1 A1 D2 G2
    5: (23, 28, 33, 38, 43),
    6: _SIX,
    7: (35, *_SIX),
    8: (30, 35, *_SIX),
}
# Name -> number of strings -> open strings, lowest first.
TUNINGS = {
    "standard": _STANDARD,
    "drop-d": {4: (26, 33, 38, 43), 6: (38, *_SIX[1:])},
    "drop-a": {5: (21, 28, 33, 38, 43), 7: (33, *_SIX)},
    "drop-e": {8: (28, 35, *_SIX)},
    "half-step-down": {n: tuple(p - 1 for p in open_) for n, open_ in _STANDARD.items()},
    "whole-step-down": {n: tuple(p - 2 for p in open_) for n, open_ in _STANDARD.items()},
    "drop-c": {6: (36, 43, 48, 53, 57, 62)},
    "dadgad": {6: (38, 45, 50, 55, 57, 62)},
    "open-g": {6: (38, 43, 50, 55, 59, 62)},
    "open-d": {6: (38, 45, 50, 54, 57, 62)},
    "open-e": {6: (40, 47, 52, 56, 59, 64)},
}


class InstrumentError(ValueError):
    """An instrument that can't be, said in one sentence a guitarist understands."""


@dataclass(frozen=True)
class Position:
    string: int
    fret: int


@dataclass(frozen=True)
class InstrumentProfile:
    tuning: tuple  # open strings without capo, string 0 first
    capo: int = 0
    frets: int = 22  # counted from the nut
    name: str = None

    def __post_init__(self):
        object.__setattr__(self, "tuning", tuple(self.tuning))

    @classmethod
    def create(cls, strings=None, tuning=None, capo=0, frets=22):
        """From what a person says: a tuning by name, or notes with octave from low to high."""
        if strings is not None and not MIN_STRINGS <= strings <= MAX_STRINGS:
            raise InstrumentError(f"An instrument needs {MIN_STRINGS} to {MAX_STRINGS} strings, not {strings}.")
        if not 1 <= frets <= MAX_FRETS:
            raise InstrumentError(f"A neck has 1 to {MAX_FRETS} frets, not {frets}.")
        if capo < 0:
            raise InstrumentError(f"The capo can't be on fret {capo}; use 0 for no capo.")
        if capo >= frets:
            raise InstrumentError(f"A capo on fret {capo} leaves nothing to play on a neck with {frets} frets.")
        open_strings, name = _tuning(strings, "standard" if tuning is None else tuning)
        return cls(open_strings, capo, frets, name)

    @property
    def strings(self):
        return len(self.tuning)

    @property
    def last_fret(self):
        """The highest fret in a tab, counted from the capo."""
        return self.frets - self.capo

    def pitch_at(self, string, fret):
        if not (0 <= string < self.strings and 0 <= fret <= self.last_fret):
            raise InstrumentError(f"There is no string {string}, fret {fret} on this instrument.")
        return self.tuning[string] + self.capo + fret

    def positions(self, pitch):
        """Every place that sounds this pitch, from string 0 up."""
        return [Position(string, pitch - open_ - self.capo)
                for string, open_ in enumerate(self.tuning)
                if 0 <= pitch - open_ - self.capo <= self.last_fret]

    def string_names(self):
        """Names of the open strings without capo, string 0 first."""
        return [_STRING_NAMES[pitch % 12] for pitch in self.tuning]


def _tuning(strings, text):
    """(open strings, name or None) for a name or a list of notes."""
    words = text.replace(",", " ").split()
    if not words:
        raise InstrumentError("The tuning is empty; give a name or the notes, such as E2 A2 D3 G3 B3 E4.")
    if len(words) == 1 and not _NOTE.fullmatch(words[0]):
        return _named(strings or 6, words[0].lower(), strings is None)

    open_strings = tuple(_pitch(word) for word in words)
    if strings is not None and len(open_strings) != strings:
        raise InstrumentError(f"{strings} strings need {strings} notes, but the tuning has {len(open_strings)}.")
    if not MIN_STRINGS <= len(open_strings) <= MAX_STRINGS:
        raise InstrumentError(f"An instrument needs {MIN_STRINGS} to {MAX_STRINGS} strings, "
                              f"but the tuning has {len(open_strings)} notes.")
    if any(higher < lower for lower, higher in zip(open_strings, open_strings[1:])):
        raise InstrumentError("Give the strings from the lowest to the highest; tunings where a string is lower "
                              "than the one before it aren't supported.")
    return open_strings, None


def _named(strings, name, assumed):
    by_strings = TUNINGS.get(name)
    if by_strings is None:
        names = ", ".join(n for n, tunings in TUNINGS.items() if strings in tunings)
        raise InstrumentError(f"There is no tuning called '{name}'; for {strings} strings there are {names}.")
    if strings not in by_strings:
        numbers = ", ".join(map(str, by_strings))
        hint = " (say how many strings)" if assumed else ""
        raise InstrumentError(f"The tuning {name} doesn't exist for {strings} strings, "
                              f"only for {numbers}{hint}.")
    return by_strings[strings], name


def _pitch(word):
    match = _NOTE.fullmatch(word)
    if not match:
        raise InstrumentError(f"'{word}' is not a note; write it like E2, F#3 or Bb1.")
    letter, accidental, octave = match.groups()
    if octave is None:
        raise InstrumentError(f"The note {word} has no octave; write it like E2, the lowest string of a guitar.")
    pitch = 12 * (int(octave) + 1) + _LETTERS[letter.upper()] + {"": 0, "#": 1, "b": -1}[accidental]
    if not 0 <= pitch <= 127:
        raise InstrumentError(f"The note {word} is outside the range of MIDI, C-1 to G9.")
    return pitch
