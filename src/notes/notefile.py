"""The note file, version 1: the check, the classes, reading and writing.

The rules are written out for people in docs/note-format.md.
"""
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .instrument import MAX_FRETS, MAX_STRINGS, MIN_STRINGS, InstrumentProfile, Position

FORMAT = "guitar-tab-notes"
VERSION = 1
ORIGINS = ("audio", "video", "both")
STEPS = 10000  # per second: times are written with 4 decimals, and compared as written
TOLERANCE = 11  # steps: 0.001 s, and one step that rounding two times can add


@dataclass(frozen=True)
class Violation:
    place: str
    message: str

    def __str__(self):
        return f"{self.place}: {self.message}"


class NoteFileError(ValueError):
    """A note file that breaks the rules; `violations` has every one of them."""

    def __init__(self, name, violations, problem=None):
        self.violations = violations
        lines = [problem] if problem else [f"  {violation}" for violation in violations]
        super().__init__("\n".join([f"{name}: not a valid note file", *lines]))


class NotJSONError(NoteFileError):
    """The file can't be read as JSON at all."""


@dataclass(frozen=True)
class Note:
    onset: float
    offset: float
    pitch: int
    string: int = None
    fret: int = None
    confidence: float = None
    origin: str = None
    alternatives: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "alternatives", tuple(self.alternatives))


@dataclass(frozen=True)
class Message:
    code: str
    text: str


@dataclass(frozen=True)
class Maker:
    name: str
    version: str


@dataclass(frozen=True)
class NoteFile:
    source_name: str
    duration: float
    profile: InstrumentProfile
    notes: tuple
    messages: tuple = ()
    made_by: tuple = ()  # at least one Maker before it can be written

    def __post_init__(self):
        for field in ("notes", "messages", "made_by"):
            object.__setattr__(self, field, tuple(getattr(self, field)))


def check(data):
    """Every violation in parsed JSON, whatever it holds. An empty list means valid."""
    report = _Report()
    if not isinstance(data, dict):
        report.add("file", "must be a JSON object")
        return report.violations
    report.fields(data, "", ("format", "version", "made_by", "source", "profile", "notes"), ("messages",))

    if "format" in data and data["format"] != FORMAT:
        report.add("format", f'must be "{FORMAT}"')
    if "version" in data and not (_is_whole(data["version"]) and data["version"] == VERSION):
        report.add("version", f"must be {VERSION}")
    if "made_by" in data:
        if data["made_by"] == []:
            report.add("made_by", "needs at least one entry")
        report.text_pairs(data["made_by"], "made_by", ("name", "version"))
    if "messages" in data:
        report.text_pairs(data["messages"], "messages", ("code", "text"))
    duration = _check_source(report, data)
    profile = _check_profile(report, data)
    if "notes" in data:
        _check_notes(report, data["notes"], duration, profile)
    return report.violations


def read(path):
    """The file as a NoteFile, notes sorted by onset, then pitch."""
    path = Path(path)
    raw = path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_object)
    except (ValueError, RecursionError) as error:
        raise NotJSONError(path, [], f"  can't be read as JSON ({error})") from None
    violations = check(data)
    if violations:
        raise NoteFileError(path, violations)

    profile = data["profile"]
    notes = [Note(**{**note, "alternatives": [Position(**p) for p in note.get("alternatives", ())]})
             for note in data["notes"]]
    return NoteFile(
        source_name=data["source"]["name"],
        duration=data["source"]["duration"],
        profile=InstrumentProfile(profile["tuning"], profile["capo"], profile["frets"], profile.get("name")),
        notes=sorted(notes, key=lambda note: (note.onset, note.pitch)),
        messages=[Message(**message) for message in data.get("messages", ())],
        made_by=[Maker(**maker) for maker in data["made_by"]],
    )


def _object(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f'the field "{key}" is there twice in one object')
        fields[key] = value
    return fields


def write(note_file, path):
    """Check, then write, in the order of `read`; an invalid NoteFile leaves no trace on disk."""
    data = _to_data(note_file)
    violations = check(data)
    if violations:
        raise NoteFileError(path, violations)
    _round_times(data)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _to_data(note_file):
    profile = note_file.profile
    data = {
        "format": FORMAT,
        "version": VERSION,
        "made_by": [{"name": m.name, "version": m.version} for m in note_file.made_by],
        "source": {"name": note_file.source_name, "duration": note_file.duration},
        "profile": _given(tuning=list(profile.tuning), capo=profile.capo, frets=profile.frets, name=profile.name),
    }
    if note_file.messages:
        data["messages"] = [{"code": m.code, "text": m.text} for m in note_file.messages]
    data["notes"] = [
        _given(onset=n.onset, offset=n.offset, pitch=n.pitch, string=n.string, fret=n.fret,
               confidence=n.confidence, origin=n.origin,
               alternatives=[{"string": p.string, "fret": p.fret} for p in n.alternatives] or None)
        for n in note_file.notes
    ]
    return data


def _given(**fields):
    return {key: value for key, value in fields.items() if value is not None}


def _round_times(data):
    """4 decimals, and the notes sorted by them. What would round to nothing keeps one step."""
    duration = _duration_steps(data["source"]["duration"])
    data["source"]["duration"] = duration / STEPS
    for note in data["notes"]:
        onset, offset = _steps(note["onset"]), _steps(note["offset"])
        if onset == offset:
            if offset < duration + TOLERANCE:
                offset += 1
            else:
                onset -= 1
        note["onset"], note["offset"] = onset / STEPS, offset / STEPS
    data["notes"].sort(key=lambda note: (note["onset"], note["pitch"]))


def _steps(seconds):
    return round(Fraction(seconds) * STEPS)  # exact, and no overflow for a huge number


def _duration_steps(seconds):
    return max(_steps(seconds), 1)


def _is_whole(value):
    # bool is an int to Python; the bound keeps huge numbers out of arithmetic and messages
    return isinstance(value, int) and not isinstance(value, bool) and abs(value) <= 10 ** 12


def _is_number(value):
    if isinstance(value, float):
        return math.isfinite(value)
    return _is_whole(value)


class _Report:
    def __init__(self):
        self.violations = []

    def add(self, place, message):
        self.violations.append(Violation(place, message))

    def fields(self, value, place, required, optional=()):
        """Is it an object? Says what is missing, unknown or null."""
        if not isinstance(value, dict):
            self.add(place, "must be an object")
            return False
        prefix = f"{place}." if place else ""
        for key in required:
            if key not in value:
                self.add(prefix + key, "is missing")
        for key in value:
            if key not in required and key not in optional:
                self.add(f"{prefix}{key}", "is not a field of this format")
        return True

    def text(self, value, key, place):
        if key in value and not (isinstance(value[key], str) and value[key].strip()):
            self.add(f"{place}.{key}", "must be text, and not empty")

    def text_pairs(self, entries, place, keys):
        if not isinstance(entries, list):
            self.add(place, "must be a list")
            return
        for index, entry in enumerate(entries):
            if self.fields(entry, f"{place}[{index}]", keys):
                for key in keys:
                    self.text(entry, key, f"{place}[{index}]")


def _check_source(report, data):
    """The duration, or None if there is none to hold the notes against."""
    if "source" not in data or not report.fields(data["source"], "source", ("name", "duration")):
        return None
    source = data["source"]
    report.text(source, "name", "source")
    name = source.get("name")
    if isinstance(name, str) and ("/" in name or "\\" in name):
        report.add("source.name", "must be the file's name without folders")
    duration = source.get("duration")
    if _is_number(duration) and duration > 0:
        return duration
    if "duration" in source:
        report.add("source.duration", "must be a number of seconds above 0")
    return None


def _check_profile(report, data):
    """(tuning, capo, frets), each None where the rules that need it have to be skipped."""
    tuning = capo = frets = None
    if "profile" in data and report.fields(data["profile"], "profile", ("tuning", "capo", "frets"), ("name",)):
        profile = data["profile"]
        report.text(profile, "name", "profile")
        if "tuning" in profile:
            tuning = _check_tuning(report, profile["tuning"])
        if "frets" in profile:
            if _is_whole(profile["frets"]) and 1 <= profile["frets"] <= MAX_FRETS:
                frets = profile["frets"]
            else:
                report.add("profile.frets", f"must be a whole number from 1 to {MAX_FRETS}")
        if "capo" in profile:
            if not (_is_whole(profile["capo"]) and profile["capo"] >= 0):
                report.add("profile.capo", "must be a whole number, 0 for none")
            elif frets is not None and profile["capo"] >= frets:
                report.add("profile.capo", f"must be below the number of frets, {frets}")
            else:
                capo = profile["capo"]
    return tuning, capo, frets


def _check_tuning(report, tuning):
    if not (isinstance(tuning, list) and MIN_STRINGS <= len(tuning) <= MAX_STRINGS):
        report.add("profile.tuning", f"must be a list of {MIN_STRINGS} to {MAX_STRINGS} MIDI numbers")
        return None
    wrong = [i for i, pitch in enumerate(tuning) if not (_is_whole(pitch) and 0 <= pitch <= 127)]
    for index in wrong:
        report.add(f"profile.tuning[{index}]", "must be a MIDI number, a whole number from 0 to 127")
    if wrong:
        return None
    down = [i for i in range(1, len(tuning)) if tuning[i] < tuning[i - 1]]
    for index in down:
        report.add(f"profile.tuning[{index}]",
                   "is lower than the string before it; the lowest string comes first")
    return None if down else tuning


def _check_notes(report, notes, duration, profile):
    if not isinstance(notes, list):
        report.add("notes", "must be a list")
        return
    on_strings = {}  # string -> [(onset, offset, index)] of the notes whose times make sense
    for index, note in enumerate(notes):
        place = f"notes[{index}]"
        if not report.fields(note, place, ("onset", "offset", "pitch"),
                             ("string", "fret", "confidence", "origin", "alternatives")):
            continue
        times = _check_times(report, note, place, duration)
        pitch = note.get("pitch")
        if not (_is_whole(pitch) and 0 <= pitch <= 127):
            if "pitch" in note:
                report.add(f"{place}.pitch", "must be a MIDI number, a whole number from 0 to 127")
            pitch = None
        position = None
        if "string" in note or "fret" in note:
            position = _check_position(report, note, place, profile)
            if position and pitch is not None:
                sounds = _sounding(position, profile)
                if sounds is not None and sounds != pitch:
                    report.add(f"{place}.pitch", f"is {pitch}, but string {position[0]}, "
                                                 f"fret {position[1]} sounds {sounds}")
                    pitch = None  # one mistake: don't hold the alternatives against it too
            if position and times:
                on_strings.setdefault(position[0], []).append((*times, index))
        if "confidence" in note:
            confidence = note["confidence"]
            if not (_is_number(confidence) and 0 <= confidence <= 1):
                report.add(f"{place}.confidence", "must be a number from 0 to 1; leave it out if not measured")
        if "origin" in note and note["origin"] not in ORIGINS:
            report.add(f"{place}.origin", f"must be one of {', '.join(ORIGINS)}")
        if "alternatives" in note:
            _check_alternatives(report, note, place, pitch, position, profile)
    _check_overlaps(report, on_strings)


def _check_times(report, note, place, duration):
    """(onset, offset) in steps if both are sound, else None."""
    for key in ("onset", "offset"):
        if key in note and not _is_number(note[key]):
            report.add(f"{place}.{key}", "must be a number of seconds")
    onset, offset = note.get("onset"), note.get("offset")
    good = True
    if _is_number(onset) and _steps(onset) < -TOLERANCE:
        report.add(f"{place}.onset", "is before the start of the file")
        good = False
    if _is_number(offset):
        if _is_number(onset) and offset <= onset:
            report.add(f"{place}.offset", "must be after the onset")
            good = False
        elif duration is not None and _steps(offset) > _duration_steps(duration) + TOLERANCE:
            report.add(f"{place}.offset", f"is after the end of the file, {duration} s")
            good = False
    return (_steps(onset), _steps(offset)) if good and _is_number(onset) and _is_number(offset) else None


def _check_position(report, holder, place, profile):
    """(string, fret) if both are sound, else None. For a note and for an alternative."""
    tuning, capo, frets = profile
    for key, other in (("string", "fret"), ("fret", "string")):
        if key not in holder:
            report.add(f"{place}.{key}", f"is missing; {key} and {other} go together")
    string, fret = holder.get("string"), holder.get("fret")
    strings = MAX_STRINGS if tuning is None else len(tuning)
    last_fret = MAX_FRETS if frets is None else frets - (capo or 0)

    if "string" in holder and not (_is_whole(string) and 0 <= string < strings):
        report.add(f"{place}.string", f"must be a whole number from 0 (the lowest string) to {strings - 1}")
        string = None
    if "fret" in holder:
        if not (_is_whole(fret) and fret >= 0):
            report.add(f"{place}.fret", "must be a whole number, 0 or more")
            fret = None
        elif fret > last_fret:
            report.add(f"{place}.fret", f"{fret} is above the last fret, {last_fret}")
            fret = None
    return None if string is None or fret is None else (string, fret)


def _sounding(position, profile):
    """The pitch at a sound position, or None if the profile is too broken to say."""
    tuning, capo, _ = profile
    if tuning is None or capo is None:
        return None
    return tuning[position[0]] + capo + position[1]


def _check_alternatives(report, note, place, pitch, own, profile):
    place = f"{place}.alternatives"
    if not isinstance(note["alternatives"], list):
        report.add(place, "must be a list")
        return
    if note["alternatives"] and "string" not in note and "fret" not in note:
        report.add(place, "only a note with a string and a fret can have them")
        return
    seen = set()
    for index, entry in enumerate(note["alternatives"]):
        here = f"{place}[{index}]"
        if not report.fields(entry, here, (), ("string", "fret")):
            continue
        position = _check_position(report, entry, here, profile)
        if position is None:
            continue
        sounds = _sounding(position, profile)
        if position == own:
            report.add(here, "is the note's own place")
        elif position in seen:
            report.add(here, "is there twice")
        elif pitch is not None and sounds is not None and sounds != pitch:
            report.add(here, f"sounds {sounds}, not the note's pitch, {pitch}")
        seen.add(position)


def _check_overlaps(report, on_strings):
    for string, spans in sorted(on_strings.items()):
        end, holder = -math.inf, None  # the note that rings longest so far
        for onset, offset, index in sorted(spans):
            if min(end, offset) - onset > TOLERANCE:
                report.add(f"notes[{index}]", f"overlaps notes[{holder}] on string {string}")
            if offset > end:
                end, holder = offset, index
