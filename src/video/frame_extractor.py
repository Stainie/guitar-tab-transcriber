"""Frames of a video, one at a time, with the time the file gives them."""
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

# OpenCV gives up after 4096 packets of other streams in a row: 95 seconds of sound during which the picture
# stands still. Read when OpenCV opens its first video.
os.environ.setdefault("OPENCV_FFMPEG_READ_ATTEMPTS", "1000000")

import cv2

from src.media import STEP_BACK, as_input

ROUNDING = 0.001  # seconds: some containers keep no more than milliseconds
PAST_THE_END = 0.5  # seconds: a file's length may be a little off
NEAR_THE_END = 0.5  # seconds: there OpenCV puts the last frames of AVI and MPEG files at 0


class FrameExtractor:
    """After the frames have been read, `end` and `clock_fits` say how far that went."""

    def __init__(self, target_fps=15):
        self.target_fps = target_fps
        self.end = None  # seconds; None: no frame could be read
        self.clock_fits = True  # False: reading stopped at a time that can't be right

    def frames(self, path, info):
        """(time, RGB picture), at most `target_fps` a second and only one of them in memory.

        Time counts from the start of the file, as in MediaInfo: OpenCV counts from the first frame.
        """
        self.end, self.clock_fits = None, True
        with _readable_name(path) as name:
            capture = cv2.VideoCapture(name, cv2.CAP_FFMPEG)
            try:
                yield from self._read(capture, info)
            finally:
                capture.release()

    def _read(self, capture, info):
        latest, used = None, -1
        while capture.grab():
            position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if latest is not None and position <= 0 and info.duration - self.end <= NEAR_THE_END:
                continue  # a frame without a time; a second recording would go on with times above 0
            time = info.picture_start + position
            if time > info.duration + PAST_THE_END or latest is not None and time < latest - STEP_BACK:
                self.clock_fits = False
                return
            if latest is None:
                latest = self.end = time
            elif time > latest:
                self.end = time + (time - latest)  # a frame stands about as long as the one before it
                latest = time
            slot = int((time + ROUNDING) * self.target_fps)
            if slot <= used or not 0 <= time < info.duration:
                continue
            good, picture = capture.retrieve()
            if good:
                used = slot
                picture = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
                yield time, picture
                del picture  # or it stays while the next one is decoded

    def save_frame(self, frame, output_path):
        """Save a single frame as image"""
        cv2.imwrite(str(output_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))


@contextmanager
def _readable_name(path):
    """The path as OpenCV takes it. A name that isn't UTF-8 crashes it, so such a file gets a link."""
    try:
        str(path).encode()
    except UnicodeEncodeError:
        with tempfile.TemporaryDirectory() as folder:
            link = Path(folder, "video")
            link.symlink_to(Path(path).absolute())
            yield as_input(link)
    else:
        yield as_input(path)
