"""From a media file to a note file.

Nothing heavy is imported here: the detectors load their libraries when they run, the video code when it is asked for.
"""
import os
from dataclasses import replace
from importlib import metadata
from pathlib import Path

from src.audio.extractor import AudioExtractor
from src.audio.note_events import notes_from_pitch
from src.audio.onset_detector import OnsetDetector
from src.audio.pitch_detector import PitchDetector
from src.media import probe
from src.notes import InstrumentProfile, Maker, Message, NoteFile
from src.transcription.guitar_mapper import place_notes

VERSION = "0.1.0"
EARLY = 0.5  # seconds: sound that stops more than this before the file does is said
SHORTEST = 0.1  # seconds: less sound than this holds no note, and the libraries fail on it


class TranscriptionPipeline:
    def __init__(self, profile=None, use_video=False, pitch_detector=None, onset_detector=None):
        self.profile = profile or InstrumentProfile.create()
        self.use_video = use_video
        self.pitch_detector = pitch_detector or PitchDetector()
        self.onset_detector = onset_detector or OnsetDetector()

    def process(self, path):
        """The notes of the file at `path`, as a NoteFile. Raises MediaError if it can't be read."""
        path = Path(path)
        info = probe(path)
        notes, messages, makers = [], [], [Maker("guitar-tab-transcriber", VERSION)]

        if info.has_sound:
            samples, rate = AudioExtractor().extract(path, info)
            length = len(samples) / rate
            if not info.has_picture:  # what was decoded is all there is, and ffprobe only estimates some files
                info = replace(info, duration=length or info.duration)
            if info.duration - length > EARLY:
                messages.append(Message("sound_ends_early", f"The sound ends at {length:.1f} s, before the end "
                                                            f"of the file at {info.duration:.1f} s."))
            info = replace(info, duration=max(info.duration, length))
            if length >= SHORTEST:
                notes, unclear = self._listen(samples, rate, length)
                makers += [Maker(f"crepe-{self.pitch_detector.model_capacity}", _version("crepe")),
                           Maker("librosa", _version("librosa"))]
                if unclear:
                    attacks = "1 attack" if unclear == 1 else f"{unclear} attacks"
                    messages.append(Message("unclear_attacks", f"{attacks} had no clear pitch."))
        else:
            messages.append(Message("no_sound", "The file has no sound."))

        if not info.has_picture:
            messages.append(Message("no_picture", "The file has no picture."))
        elif not self.use_video:
            messages.append(Message("picture_not_used", "The picture was not used; add --video to try it."))

        notes = place_notes(notes, self.profile)
        if self.use_video and info.has_picture:
            from src.video.analysis import add_picture
            notes, more_messages, more_makers = add_picture(path, info, notes, self.profile)
            messages += more_messages
            makers += more_makers

        messages += self._about(notes)
        # a file name may hold bytes that are no text, and a backslash; a note file may not
        name = os.fsencode(path.name).decode("utf-8", "replace").replace("\\", "_")
        return NoteFile(name, info.duration, self.profile, notes, messages, makers)

    def _listen(self, samples, rate, end):
        frequencies, confidences, times = self.pitch_detector.detect(samples, rate)
        onsets = self.onset_detector.detect(samples, rate)
        return notes_from_pitch(frequencies, confidences, times, onsets, end)

    def _about(self, notes):
        """What there is to say about the notes themselves."""
        if not notes:
            return [Message("no_notes", "No notes were found.")]
        messages = []
        unplaced = [note.pitch for note in notes if note.string is None]
        outside = [pitch for pitch in unplaced if not self.profile.positions(pitch)]
        if outside:
            low, high = note_name(min(outside)), note_name(max(outside))
            which = low if len(outside) == 1 else f"from {low} to {high}"
            messages.append(Message("out_of_range", f"{_count(outside)} the instrument can't play, {which}; "
                                                    "check --tuning and --capo."))
        crowded = len(unplaced) - len(outside)
        if crowded:
            messages.append(Message("no_free_string",
                                    f"{_count(range(crowded))} in a chord for which no string was left."))
        return messages


def note_name(pitch):
    """A MIDI number as a guitarist writes it, such as E2."""
    return f"{InstrumentProfile((pitch,)).string_names()[0]}{pitch // 12 - 1}"


def _count(notes):
    return "1 note" if len(notes) == 1 else f"{len(notes)} notes"


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:  # a test with stand-ins, without the package
        return "unknown"
