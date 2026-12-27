"""Notes from a pitch track: what sounds between one attack and the next."""
import math

import numpy as np

from src.notes import Note

CLEAR = 0.5  # a frame counts when its confidence is above this, as in the pitch detector


def notes_from_pitch(frequencies, confidences, times, onsets, end):
    """(notes without a position, number of attacks without a clear pitch).

    A note lasts from its attack to the next one, the last until `end`. It takes the median frequency and the mean
    confidence of the clear frames in between.
    """
    frequencies, confidences, times = map(np.asarray, (frequencies, confidences, times))
    clear = (confidences > CLEAR) & (frequencies > 0)
    onsets = sorted({float(onset) for onset in onsets})

    notes, unclear = [], 0
    for onset, following in zip(onsets, [*onsets[1:], math.inf]):
        offset = min(following, float(end))
        frames = clear & (times >= onset) & (times < offset)
        pitch = _nearest_midi(np.median(frequencies[frames])) if frames.any() else None
        if pitch is None:
            unclear += 1
            continue
        confidence = min(float(np.mean(confidences[frames])), 1.0)
        notes.append(Note(onset, offset, pitch, confidence=confidence, origin="audio"))
    return notes, unclear


def _nearest_midi(frequency):
    pitch = round(69 + 12 * math.log2(frequency / 440))
    return pitch if 0 <= pitch <= 127 else None
