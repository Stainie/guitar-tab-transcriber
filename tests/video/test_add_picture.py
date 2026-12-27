"""The way from frames to notes, with stand-ins for the hands and the neck. Says nothing about accuracy."""
import random
import subprocess
import sys

import pytest

from src.media import MediaInfo, probe
from src.notes import InstrumentProfile, Maker, Note, NoteFile, read, write
from src.transcription.guitar_mapper import place_notes
from src.video.analysis import _join, add_picture
from src.video.fretboard_detector import FretboardDetector

WIDTH, HEIGHT = 640, 240
LEFT, TOP, NECK_WIDTH, NECK_HEIGHT = 20, 60, 600, 120


class Neck(FretboardDetector):
    """The same neck in every frame."""

    def detect_fretboard(self, frame):
        return {"bbox": (LEFT, TOP, NECK_WIDTH, NECK_HEIGHT), "score": 100}

    def detect_strings(self, frame, fretboard_info):
        return [(LEFT, line_y(i), LEFT + NECK_WIDTH, line_y(i)) for i in range(self.profile.strings)]


def line_y(string):
    return TOP + 10 + 14 * string


class Hand:
    """An index finger on (string, fret from the nut) in the frames where there is one."""

    def __init__(self, by_frame):
        self.by_frame, self.frame = by_frame, -1

    def detect_hands(self, frame):
        self.frame += 1
        if self.frame not in self.by_frame:
            return []
        string, fret = self.by_frame[self.frame]
        x = LEFT + int(NECK_WIDTH * (1 - 2 ** (-fret / 12)) * 0.85) + 3
        points = [(0, 0)] * 21
        points[0] = (LEFT + 10, TOP)  # the wrist, on the left
        points[5], points[8] = (x, line_y(string) + 60), (x, line_y(string))
        return [{"label": "Right", "score": 0.95,
                 "landmarks": [{"x": (px + 0.5) / WIDTH, "y": (py + 0.5) / HEIGHT, "z": 0} for px, py in points]}]

    def draw_hands_on_frame(self, frame, hands):
        return frame


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """4 s, 10 frames a second, no sound."""
    path = tmp_path_factory.mktemp("video") / "a.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=s={WIDTH}x{HEIGHT}:r=10:d=4",
                    "-c:v", "mpeg4", str(path)], check=True)
    return path


def valid(notes, profile, folder, duration=4.0):
    """The notes as they come back from a file, which is written only when they pass the check."""
    write(NoteFile("a.mp4", duration, profile, notes, made_by=[Maker("test", "1")]), folder / "a.json")
    return read(folder / "a.json").notes


@pytest.mark.parametrize("capo", [0, 3])
@pytest.mark.parametrize("strings", [4, 6, 8])
def test_heard_seen_and_both(video, tmp_path, strings, capo):
    profile = InstrumentProfile.create(strings=strings, capo=capo)
    heard = place_notes([Note(1.0, 2.0, profile.pitch_at(0, 2), confidence=0.9, origin="audio"),
                         Note(2.0, 2.5, profile.pitch_at(0, 1), confidence=0.8, origin="audio")], profile)
    top = strings - 1
    hand = Hand({10: (0, capo + 2), 30: (top, capo + 3)})

    notes, messages, makers = add_picture(video, probe(video), heard, profile, hand, Neck(profile))

    notes = valid(notes, profile, tmp_path)
    assert [(n.string, n.fret, n.origin, n.confidence) for n in notes] == [
        (0, 2, "both", 0.9), (0, 1, "audio", 0.8), (top, 3, "video", None)]
    assert [(n.onset, n.offset) for n in notes] == [(1.0, 2.0), (2.0, 2.5), (3.0, 4.0)]
    assert notes[2].pitch == profile.tuning[top] + capo + 3
    assert messages == []
    assert [maker.name for maker in makers] == ["opencv"]


def test_without_sound_the_picture_alone(video, tmp_path):
    profile = InstrumentProfile.create()
    hand = Hand({10: (2, 4), 20: (3, 2)})
    notes, _, _ = add_picture(video, probe(video), [], profile, hand, Neck(profile))
    assert [(n.onset, n.offset, n.string, n.fret, n.origin) for n in valid(notes, profile, tmp_path)] == [
        (1.0, 2.0, 2, 4, "video"), (2.0, 4.0, 3, 2, "video")]


def test_a_finger_behind_the_capo_is_not_a_note(video):
    profile = InstrumentProfile.create(capo=3)
    assert add_picture(video, probe(video), [], profile, Hand({10: (2, 2)}), Neck(profile))[0] == []
    assert add_picture(video, probe(video), [], profile, Hand({10: (2, 3)}), Neck(profile))[0][0].fret == 0


def test_debug_pictures(video, tmp_path):
    profile = InstrumentProfile.create()
    add_picture(video, probe(video), [], profile, Hand({10: (2, 4)}), Neck(profile), debug_dir=tmp_path / "debug")
    assert [path.name for path in (tmp_path / "debug").iterdir()] == ["detection_00_t1.00s.jpg"]


def test_a_picture_that_ends_early(video):
    profile = InstrumentProfile.create()

    def messages(duration, path=video):
        info = MediaInfo(duration, picture_start=0.0)
        return [(m.code, m.text) for m in add_picture(path, info, [], profile, Hand({}), Neck(profile))[1]]

    assert messages(4.4) == []
    assert messages(9.0) == [("picture_ends_early", "The picture ends at 4.0 s, before the end of the file at 9.0 s.")]
    assert messages(1.0) == [("picture_ends_early",
                              "The picture was used up to 1.6 s: from there on its times don't fit the file.")]
    assert messages(4.0, path=__file__) == [("picture_ends_early", "The picture could not be read.")]


PROFILE = InstrumentProfile.create()


def heard(onset, offset, string, fret, profile=PROFILE):
    return Note(onset, offset, profile.pitch_at(string, fret), string, fret, 0.9, "audio")


def seen(time, string, fret):
    return {"time": time, "string": string, "fret": fret, "confidence": 0.95, "played": True}


def test_a_note_without_a_place_stays(tmp_path):
    low = Note(1.0, 2.0, 30, confidence=0.9, origin="audio")
    notes = _join([low], [seen(1.0, 2, 2)], PROFILE, 4.0)
    assert low in notes and len(notes) == 2
    valid(notes, PROFILE, tmp_path)


def test_a_later_heard_note_ends_the_one_before_it_on_the_string(tmp_path):
    notes = _join([heard(1.0, 3.0, 2, 2), heard(2.0, 4.0, 2, 4)], [seen(0.5, 2, 5)], PROFILE, 4.0)
    assert [(n.onset, n.offset, n.origin) for n in valid(notes, PROFILE, tmp_path)] == [
        (0.5, 1.0, "video"), (1.0, 2.0, "audio"), (2.0, 4.0, "audio")]


def test_a_heard_note_is_never_lost_to_another_at_the_same_moment(tmp_path):
    # both pitches exist on string 3, and the picture shows a finger there twice
    notes = [heard(1.0, 2.0, 3, 0), heard(1.0, 2.0, 4, 0)]
    joined = valid(_join(notes, [seen(1.0, 3, 1), seen(1.0, 3, 2)], PROFILE, 4.0), PROFILE, tmp_path)
    assert [(n.pitch, n.string) for n in joined] == [(55, 3), (59, None)]


def test_a_heard_note_stays_next_to_the_one_the_picture_won_with(tmp_path):
    low = Note(1.0, 2.0, 40, 0, 0, confidence=0.7, origin="audio")
    notes = valid(_join([low], [seen(1.0, 5, 3)], PROFILE, 4.0), PROFILE, tmp_path)
    assert [(n.onset, n.offset, n.pitch, n.string, n.fret, n.confidence, n.origin) for n in notes] == [
        (1.0, 2.0, 40, 0, 0, 0.7, "audio"), (1.0, 4.0, 67, 5, 3, None, "video")]


def test_a_note_heard_with_little_confidence_stays():
    low = Note(1.0, 2.0, 40, 0, 0, confidence=0.1, origin="audio")
    assert _join([low], [], PROFILE, 4.0) == [low]


def test_a_finger_that_stays_down_does_not_cut_a_heard_note(tmp_path):
    held = [{**seen(1 + i / 15, 1, 2), "confidence": 0.57, "played": False} for i in range(15)]
    notes = valid(_join([heard(1.0, 2.0, 1, 2)], held, PROFILE, 4.0), PROFILE, tmp_path)
    assert [(n.onset, n.offset, n.origin) for n in notes] == [(1.0, 2.0, "both")]


def test_a_dropped_sighting_does_not_end_a_seen_note(tmp_path):
    notes = _join([heard(1.0, 3.0, 1, 2)], [seen(1.0, 1, 2), seen(1.5, 4, 1), seen(2.0, 1, 4)], PROFILE, 4.0)
    assert [(n.onset, n.offset, n.string) for n in valid(notes, PROFILE, tmp_path)] == [(1.0, 3.0, 1), (1.5, 4.0, 4)]


@pytest.mark.parametrize("time", [0.86, 1.14])
def test_a_note_heard_and_seen_keeps_the_times_that_were_heard(tmp_path, time):
    note, = valid(_join([heard(1.0, 2.0, 1, 2)], [seen(time, 1, 2)], PROFILE, 4.0), PROFILE, tmp_path)
    assert (note.onset, note.offset, note.origin) == (1.0, 2.0, "both")


def test_every_heard_note_comes_out(tmp_path):
    chance = random.Random(1)
    for _ in range(500):
        strings, capo = chance.choice([4, 5, 6, 7, 8]), chance.choice([0, 3, 7])
        profile = InstrumentProfile.create(strings=strings, capo=capo, frets=chance.choice([12, 22, 24]))
        onsets = sorted({chance.randrange(39) / 10 for _ in range(chance.randrange(8))})
        sound = place_notes([Note(onset, end, chance.randint(profile.tuning[0] - 3, profile.tuning[-1] + capo + 20),
                                  confidence=chance.random(), origin="audio")
                             for onset, end in zip(onsets, onsets[1:] + [4.0])], profile)
        sightings = [{**seen(frame / 15, string, chance.randint(0, profile.last_fret)),
                      "confidence": chance.choice([0.5, 0.95]), "played": chance.random() < 0.5}
                     for frame in sorted(chance.sample(range(60), chance.randrange(15)))
                     for string in chance.sample(range(strings), chance.randint(1, 4))]

        notes = valid(_join(sound, sightings, profile, 4.0), profile, tmp_path)

        out = [note for note in notes if note.origin != "video"]
        # these never overlap, so none is cut
        assert [(n.onset, n.offset, n.pitch, n.confidence) for n in out] == [
            (n.onset, n.offset, n.pitch, n.confidence) for n in sound]


@pytest.mark.parametrize("place, finger", [
    ((5, 3), (1, 9)),  # 67 is too high for string 1, so the old fusion takes 55 there
    ((5, 0), (0, 12)),  # 64, and a finger on 52
])
def test_the_picture_does_not_move_a_note_by_an_octave(place, finger):
    profile = InstrumentProfile.create(frets=20)
    note = heard(1.0, 2.0, *place, profile)
    assert _join([note], [seen(1.0, *finger)], profile, 4.0) == [note]


def test_a_place_outside_midi():
    profile = InstrumentProfile((100, 110, 118, 120))
    note = heard(1.0, 2.0, 0, 17, profile)  # 117: string 3 only has it an octave up, 129
    assert _join([note], [seen(1.0, 3, 5)], profile, 4.0) == [note]


def test_mediapipe_is_loaded_only_to_track_hands():
    code = "import sys, src.video.analysis; sys.exit(any(m in sys.modules for m in ('mediapipe', 'tensorflow')))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
