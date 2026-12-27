"""What the picture adds to the notes: the old video and fusion code, run over the whole file.

Experimental: it adds wrong notes. MediaPipe is loaded only when hands are tracked.
"""
from dataclasses import replace
from itertools import chain
from pathlib import Path

import cv2

from src.fusion.multimodal_fusion import MultimodalFusion
from src.fusion.position_optimizer import PositionOptimizer
from src.notes import Maker, Message, Note, Position
from src.video.finger_mapper import FingerMapper
from src.video.frame_extractor import FrameExtractor
from src.video.fretboard_detector import FretboardDetector
from src.video.string_state_detector import StringStateDetector

EARLY = 0.5  # seconds: a picture that stops more than this before the file does is said
DEBUG_PICTURES = 10

ORIGINS = {"audio_only": "audio", "audio_priority": "audio", "audio_weighted": "audio",
           "video_only": "video", "video_priority": "video", "video_weighted": "video"}  # the rest: both


def add_picture(path, info, notes, profile, hand_tracker=None, fretboard_detector=None, debug_dir=None):
    """(notes, messages, makers): `notes`, as `place_notes` returns them, joined with what is seen in the file.

    `debug_dir`: a folder for drawings on the first frames in which something was found.
    """
    makers = [Maker("opencv", cv2.__version__)]
    own_tracker = hand_tracker is None
    if own_tracker:
        import mediapipe
        from src.video.hand_tracker import HandTracker
        hand_tracker = HandTracker()
        makers.append(Maker("mediapipe", mediapipe.__version__))
    frames = FrameExtractor()
    try:
        seen = _look(frames, path, info, profile, hand_tracker, fretboard_detector or FretboardDetector(profile),
                     debug_dir)
    finally:
        if own_tracker:
            hand_tracker.close()
    return _join(notes, seen, profile, info.duration), _about(frames, info.duration), makers


def _about(frames, duration):
    if frames.end is None:
        text = "The picture could not be read."
    elif not frames.clock_fits:
        text = f"The picture was used up to {frames.end:.1f} s: from there on its times don't fit the file."
    elif duration - frames.end > EARLY:
        text = f"The picture ends at {frames.end:.1f} s, before the end of the file at {duration:.1f} s."
    else:
        return []
    return [Message("picture_ends_early", text)]


def _look(frames, path, info, profile, hand_tracker, fretboard_detector, debug_dir):
    """What the old detectors see in each frame: dictionaries with time, string and fret (from the capo)."""
    finger_mapper = FingerMapper(profile)
    string_detector = StringStateDetector(profile)
    seen, drawn = [], 0

    for time, frame in frames.frames(path, info):
        fretboard = fretboard_detector.detect_fretboard(frame)
        strings = fretboard_detector.detect_strings(frame, fretboard) if fretboard else None
        if fretboard and strings and not finger_mapper.is_calibrated():
            finger_mapper.calibrate(fretboard, strings, frame.shape)

        hands = hand_tracker.detect_hands(frame)
        mappings = [mapping for hand in hands if (mapping := finger_mapper.map_hand_to_fretboard(hand, frame.shape))]
        activity = string_detector.detect_string_activity(hands, mappings, strings, frame.shape, time)
        events = string_detector.combine_with_fretting(activity, finger_mapper.get_played_notes(mappings))
        seen += [{**event, "time": time} for event in events if _is_place(event["string"], event["fret"], profile)]

        if debug_dir is not None and events and drawn < DEBUG_PICTURES:
            picture = fretboard_detector.draw_fretboard_region(frame, fretboard)
            picture = fretboard_detector.draw_strings(picture, strings)
            picture = finger_mapper.draw_fret_markers(picture)
            picture = hand_tracker.draw_hands_on_frame(picture, hands)
            picture = finger_mapper.draw_finger_mappings(picture, mappings)
            picture = string_detector.draw_string_activity(picture, activity, strings)
            Path(debug_dir).mkdir(parents=True, exist_ok=True)
            frames.save_frame(picture, Path(debug_dir, f"detection_{drawn:02d}_t{time:.2f}s.jpg"))
            drawn += 1
    return seen


def _is_place(string, fret, profile):
    return (0 <= string < profile.strings and 0 <= fret <= profile.last_fret
            and profile.pitch_at(string, fret) <= 127)


def _join(notes, seen, profile, duration):
    """Fusion and the position optimiser, on dictionaries as they know them, and back to notes."""
    # they know no notes without a place; those stay as they are
    placed = [note for note in notes if note.string is not None]
    unplaced = [note for note in notes if note.string is None]
    heard = [{"time": note.onset, "string": note.string, "fret": note.fret, "pitch": note.pitch,
              "confidence": note.confidence, "duration": note.offset - note.onset, "heard": note} for note in placed]
    joined = MultimodalFusion(profile).fuse_predictions(heard, seen)
    joined = PositionOptimizer(profile).optimize_positions(joined)

    result = [_note(event, duration, profile) for event in joined]
    # the fusion leaves out what it finds doubtful or puts the picture's note in its place; what was heard stays
    used = {id(event["heard"]) for event, note in zip(joined, result) if note.origin != "video"}
    result += [note for note in placed if id(note) not in used]
    result = sorted(_one_at_a_time(result) + unplaced, key=lambda note: (note.onset, note.pitch))
    return _end_the_seen(result, duration)


def _note(event, duration, profile):
    """The note of an event. One that was heard keeps its times; one that was only seen has no end yet."""
    heard, origin = event.get("heard"), ORIGINS.get(event["source"], "both")
    string, fret = event["string"], event["fret"]
    if not _is_place(string, fret, profile):  # an octave up can leave the range of MIDI
        return heard
    pitch = profile.pitch_at(string, fret)
    if origin != "video" and pitch != heard.pitch:
        if origin == "audio" or (pitch - heard.pitch) % 12 == 0:
            return heard  # the old fusion moves notes by octaves to fit a finger; the pitch is what was heard
        origin = "video"  # nothing of what was heard is left
    alternatives = [place for place in profile.positions(pitch) if place != Position(string, fret)]
    if origin == "video":
        return Note(event["time"], duration, pitch, string, fret, origin=origin, alternatives=alternatives)
    return replace(heard, string=string, fret=fret, origin=origin, alternatives=alternatives)


def _one_at_a_time(notes):
    """A later heard note on a string ends the one before it; a sighting while a heard note sounds there is dropped.
    Of two that start together, one that was heard goes first; the other loses its place, or goes if only seen."""
    result, last = [], {}  # string -> index in `result` of the last note on it
    for note in sorted(notes, key=lambda note: (note.onset, ("audio", "both", "video").index(note.origin))):
        before = result[last[note.string]] if note.string in last else None
        if before is not None and note.origin == "video":
            if before.onset == note.onset or before.origin != "video" and before.offset > note.onset:
                continue
        elif before is not None and before.onset == note.onset:
            result.append(replace(note, string=None, fret=None, alternatives=()))
            continue
        if before is not None and before.offset > note.onset:
            result[last[note.string]] = replace(before, offset=note.onset)
        last[note.string] = len(result)
        result.append(note)
    return result


def _end_the_seen(notes, duration):
    """The picture doesn't show how long a note sounds: it lasts until the next one, on any string."""
    onsets = sorted({note.onset for note in notes})
    following = dict(zip(onsets, chain(onsets[1:], [duration])))
    return [replace(note, offset=following[note.onset]) if note.origin == "video" else note for note in notes]
