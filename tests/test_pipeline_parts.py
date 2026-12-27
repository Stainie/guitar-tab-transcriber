"""The pipeline with stand-ins for the detectors and the video code."""
import subprocess
import sys
from types import ModuleType

import numpy as np
import pytest

import src.pipeline
from src.media import MediaInfo
from src.notes import InstrumentProfile, Maker, Message, Note
from src.pipeline import VERSION, TranscriptionPipeline


class Pitch:
    model_capacity = "tiny"

    def __init__(self, *spans):
        self.spans = spans  # (from, to, frequency)

    def detect(self, audio, rate):
        times = np.arange(0, len(audio) / rate, 0.01)
        frequencies = np.zeros(len(times))
        for start, end, frequency in self.spans:
            frequencies[(times >= start) & (times < end)] = frequency
        return frequencies, np.where(frequencies > 0, 0.9, 0.0), times


class Onsets:
    def __init__(self, *times):
        self.times = times

    def detect(self, audio, rate):
        return self.times


@pytest.fixture
def sound(tmp_path):
    path = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=3", str(path)], check=True)
    return path


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "a.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=d=3:s=64x64:r=10",
                    "-c:v", "mpeg4", str(path)], check=True)
    return path


def codes(note_file):
    return [message.code for message in note_file.messages]


def test_notes_and_what_is_said_about_them(sound):
    pitch = Pitch((0, 1, 110.0), (1, 2, 41.2))  # A2, then E1, which a guitar doesn't have
    result = TranscriptionPipeline(pitch_detector=pitch, onset_detector=Onsets(0, 1, 2)).process(sound)

    assert [(n.pitch, n.string, n.fret) for n in result.notes] == [(45, 1, 0), (28, None, None)]
    assert codes(result) == ["unclear_attacks", "no_picture", "out_of_range"]
    assert "1 attack " in result.messages[0].text and "E1" in result.messages[2].text
    assert result.made_by[0] == Maker("guitar-tab-transcriber", VERSION)
    assert [maker.name for maker in result.made_by[1:]] == ["crepe-tiny", "librosa"]
    assert (result.source_name, result.profile) == ("a.wav", InstrumentProfile.create())


def test_sound_longer_than_the_file_says_is_not_cut(sound, monkeypatch):
    monkeypatch.setattr(src.pipeline, "probe", lambda path: MediaInfo(2.5, sound_start=0.0))
    result = TranscriptionPipeline(pitch_detector=Pitch((0, 3, 110.0)), onset_detector=Onsets(0)).process(sound)
    assert (result.duration, result.notes[0].offset) == (pytest.approx(3), pytest.approx(3))


def test_sound_only_lasts_as_long_as_what_was_decoded(sound, monkeypatch):
    monkeypatch.setattr(src.pipeline, "probe", lambda path: MediaInfo(60.0, sound_start=0.0))  # a wrong estimate
    result = TranscriptionPipeline(pitch_detector=Pitch(), onset_detector=Onsets()).process(sound)
    assert (result.duration, codes(result)) == (pytest.approx(3), ["no_picture", "no_notes"])


def test_no_notes(sound):
    result = TranscriptionPipeline(pitch_detector=Pitch(), onset_detector=Onsets()).process(sound)
    assert (result.notes, codes(result)) == ((), ["no_picture", "no_notes"])


@pytest.mark.parametrize("use_video", [False, True])
def test_the_picture_is_added_only_when_asked_for(video, monkeypatch, use_video):
    calls = []

    def add_picture(path, info, notes, profile):
        calls.append((path, info.has_picture, notes, profile))
        high = [Note(1.0, 2.0, 80) for _ in range(2)]  # above the neck of a bass
        return high, [Message("picture_ends_early", "Short.")], [Maker("stand-in", "1")]

    stand_in = ModuleType("src.video.analysis")
    stand_in.add_picture = add_picture
    monkeypatch.setitem(sys.modules, "src.video.analysis", stand_in)

    profile = InstrumentProfile.create(strings=4)
    result = TranscriptionPipeline(profile, use_video=use_video).process(video)

    if use_video:
        assert calls == [(video, True, [], profile)]
        assert len(result.notes) == 2
        assert codes(result) == ["no_sound", "picture_ends_early", "out_of_range"]
        assert result.made_by[-1] == Maker("stand-in", "1")
    else:
        assert calls == []
        assert codes(result) == ["no_sound", "picture_not_used", "no_notes"]


def test_a_chord_without_a_free_string(video, monkeypatch):
    stand_in = ModuleType("src.video.analysis")
    stand_in.add_picture = lambda path, info, notes, profile: ([Note(1.0, 2.0, 64)], [], [])
    monkeypatch.setitem(sys.modules, "src.video.analysis", stand_in)
    result = TranscriptionPipeline(use_video=True).process(video)
    assert codes(result) == ["no_sound", "no_free_string"]
