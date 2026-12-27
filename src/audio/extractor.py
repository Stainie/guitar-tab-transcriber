"""The sound of a file as samples, decoded by ffmpeg."""
import numpy as np

from src.media import as_input, run

RATE = 22050


class AudioExtractor:
    def extract(self, path, info):
        """(samples, rate): mono float32, loudest sample at 1. Sample 0 is second 0 of the file.

        Where the sound starts later than the file, or has a hole, there is silence.
        """
        # The timestamps as they are in the file (-copyts), moved here by the file's own start. Left to itself ffmpeg
        # counts from the sound's start in some containers, such as MPEG-TS, and a late start is lost.
        # min_hard_comp: what is off by 20 ms is a hole and gets filled; ffmpeg's own limit of 0.1 s is too much for a tab,
        # and with 10 ms the trembling times of live recordings would put silence, so false attacks, into the sound.
        filters = f"asetpts=PTS-({info.start})/TB,aresample={RATE}:async=1:min_hard_comp=0.02:first_pts=0"
        raw = run("ffmpeg", ["-copyts", "-i", as_input(path), "-map", "0:a:0", "-ac", "1", "-af", filters,
                             "-f", "f32le", "-"], path)
        samples = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        peak = np.abs(samples).max(initial=0)
        if peak > np.finfo(np.float32).tiny:
            samples /= peak
        return samples, RATE
