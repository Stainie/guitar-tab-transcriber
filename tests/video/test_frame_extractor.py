"""Frames and their times, on videos made here with ffmpeg, against the times ffprobe gives."""
import os
import subprocess
import weakref

import numpy as np
import pytest

from src.media import MediaInfo, probe
from src.video.frame_extractor import FrameExtractor

RATE = 30


def ffmpeg(*arguments):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, arguments)], check=True)


def counting(seconds, rate=RATE):
    """A picture whose brightness says which frame it is, modulo 8."""
    return ["-f", "lavfi", "-i", f"color=s=32x32:r={rate}:d={seconds},format=gray,geq=lum='16+25*mod(N,8)',format=yuv420p"]


def real_times(path):
    listed = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                             "-of", "csv=p=0", path], check=True, capture_output=True, text=True).stdout.split()
    return np.array(sorted(float(line.strip(",")) for line in listed))


@pytest.mark.parametrize("name, select", [
    ("steady.mp4", "1"),
    ("variable.mp4", "lt(mod(t,10),4)+not(mod(n,7))"),  # 4 s at 30 frames a second, then 6 s at about 4
    ("variable.mkv", "lt(mod(t,10),4)+not(mod(n,7))"),
])
def test_times_match_the_file(tmp_path, name, select):
    path = tmp_path / name
    ffmpeg(*counting(60), "-vf", f"select='{select}'", "-vsync", "vfr", "-c:v", "mpeg4", "-q:v", 2, path)
    in_file = real_times(path)

    times, held = [], None
    for time, picture in FrameExtractor(target_fps=15).frames(path, probe(path)):
        assert held is None or held() is None  # the frame before this one is gone
        assert np.abs(in_file - time).min() < 0.02
        shown = round((float(picture.mean()) - 16) / 25)
        assert shown == round(time * RATE) % 8  # the picture belongs to the time
        times.append(time)
        held = weakref.ref(picture)
        del picture

    assert np.all(np.diff(times) > 0.03)
    assert np.diff(times).max() < 0.31  # slow frames are 0.23 s apart, and one fast one may be skipped before them
    assert times[0] == 0 and times[-1] > 59.7
    if name == "steady.mp4":
        assert len(times) == 60 * 15


@pytest.mark.parametrize("name", ["late.mkv", "late.ts"])  # a .ts file doesn't start at 0
def test_a_picture_that_starts_later_than_the_file(tmp_path, name):
    path = tmp_path / name
    ffmpeg("-f", "lavfi", "-i", "sine=d=3", "-itsoffset", 0.5, *counting(2), "-c:v", "mpeg4", "-c:a", "aac", path)
    info = probe(path)
    first, _ = next(FrameExtractor().frames(path, info))
    assert first == pytest.approx(real_times(path)[0] - info.start, abs=0.02)
    assert first == pytest.approx(0.5, abs=0.05)


def test_a_still_picture_under_long_sound(tmp_path):
    path = tmp_path / "still.mp4"
    ffmpeg("-f", "lavfi", "-i", "sine=d=140", *counting(140, rate=1), "-map", 0, "-map", 1, "-c:a", "aac",
           "-vf", "select='eq(n,0)+gt(n,130)'", "-vsync", "vfr", "-c:v", "mpeg4", path)
    times = [time for time, _ in FrameExtractor().frames(path, probe(path))]
    assert times == pytest.approx([0, *range(131, 140)])


def test_two_recordings_joined_byte_by_byte(tmp_path):
    ffmpeg(*counting(2), "-c:v", "mpeg4", tmp_path / "one.ts")
    path = tmp_path / "two.ts"
    path.write_bytes((tmp_path / "one.ts").read_bytes() * 2)
    extractor = FrameExtractor()
    times = [time for time, _ in extractor.frames(path, probe(path))]
    assert times == sorted(times) and times[-1] < 2
    assert not extractor.clock_fits and extractor.end == pytest.approx(2, abs=0.05)


@pytest.mark.parametrize("name, codec", [("a.avi", "mpeg4"), ("a.mpg", "mpeg2video"), ("a.vob", "mpeg2video")])
def test_last_frames_without_a_time(tmp_path, name, codec):
    """OpenCV puts the last frames of these at 0; the file is complete."""
    path = tmp_path / name
    ffmpeg(*counting(3), "-c:v", codec, "-bf", 2, path)
    extractor = FrameExtractor()
    times = [time for time, _ in extractor.frames(path, probe(path))]
    assert times == sorted(times) and times[-1] > 2.8
    assert extractor.clock_fits and extractor.end == pytest.approx(3, abs=0.15)


@pytest.mark.parametrize("name", [b"take: 2 %03d.mp4", b"caf\xe9.mp4"])
def test_odd_names(tmp_path, name):
    ffmpeg(*counting(1), "-c:v", "mpeg4", tmp_path / "a.mp4")
    path = tmp_path / os.fsdecode(name)
    (tmp_path / "a.mp4").rename(path)
    assert len(list(FrameExtractor().frames(path, probe(path)))) == 15


def test_what_opencv_cannot_read(tmp_path):
    (tmp_path / "a.mp4").write_text("not a video")
    extractor = FrameExtractor()
    assert list(extractor.frames(tmp_path / "a.mp4", MediaInfo(2.0, picture_start=0.0))) == []
    assert extractor.end is None
