"""Pitch detection using CREPE, in pieces, so that a long file doesn't need all its frames in memory at once."""
import numpy as np

MODEL_RATE = 16000  # what CREPE is trained on
WINDOW = 1024  # samples per frame
THRESHOLD = 0.5  # frames at or below this confidence are dropped


class PitchDetector:
    def __init__(self, model_capacity="tiny", step_size=10, piece_seconds=30):
        """
        Args:
            model_capacity: CREPE model size ('tiny', 'small', 'medium', 'large', 'full')
            step_size: milliseconds between frames
            piece_seconds: how much the model gets at once; the result doesn't depend on it
        """
        self.model_capacity = model_capacity
        self.step_size = step_size
        self.piece_seconds = piece_seconds

    def detect(self, audio, sample_rate):
        """(frequencies, confidences, times) of the frames with a clear pitch."""
        times, frequencies, confidences = self.track(audio, sample_rate)
        clear = confidences > THRESHOLD
        return frequencies[clear], confidences[clear], times[clear]

    def track(self, audio, sample_rate):
        """(times, frequencies, confidences) of every frame, as `crepe.predict` with viterbi gives them."""
        from crepe import core

        activation = self._activation(core, audio, sample_rate)
        confidences = activation.max(axis=1)
        frequencies = 10 * 2 ** (core.to_viterbi_cents(activation) / 1200)  # smoothed once, over the whole
        frequencies[np.isnan(frequencies)] = 0
        times = np.arange(len(confidences)) * self.step_size / 1000.0
        return times, frequencies, confidences

    def _activation(self, core, audio, sample_rate):
        # Resample and pad once, as crepe.core.get_activation does with center=True; then cut on frame borders.
        audio = audio.astype(np.float32)
        if sample_rate != MODEL_RATE:
            from resampy import resample
            audio = resample(audio, sample_rate, MODEL_RATE)
        audio = np.pad(audio, WINDOW // 2)

        hop = int(MODEL_RATE * self.step_size / 1000)
        frames = 1 + (len(audio) - WINDOW) // hop
        per_piece = max(1, int(self.piece_seconds * MODEL_RATE) // hop)
        pieces = []
        for first in range(0, frames, per_piece):
            last = min(first + per_piece, frames) - 1
            pieces.append(core.get_activation(
                audio[first * hop:last * hop + WINDOW], MODEL_RATE, model_capacity=self.model_capacity,
                center=False, step_size=self.step_size, verbose=0))
        return np.concatenate(pieces)
