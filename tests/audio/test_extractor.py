import subprocess

import numpy as np
import pytest

from src.audio.extractor import AudioExtractor
from src.media import probe

# silence, and a click of 5 ms at second 1 of the sound
CLICK = ["-f", "lavfi", "-i", "aevalsrc='if(between(t,1,1.005),0.25,0)':s=44100:d=2"]


def extract(tmp_path, name, *arguments):
    path = tmp_path / name
    subprocess.run(["ffmpeg", "-v", "error", *arguments, str(path)], check=True)
    return AudioExtractor().extract(path, probe(path))


def first_loud(samples, rate):
    return np.argmax(np.abs(samples) > 0.5) / rate


def test_mono_float32_and_normalised(tmp_path):
    samples, rate = extract(tmp_path, "a.wav", *CLICK, "-ac", "2")
    assert (rate, samples.dtype, samples.ndim) == (22050, np.float32, 1)
    assert np.abs(samples).max() == 1
    assert len(samples) / rate == pytest.approx(2, abs=0.01)
    assert first_loud(samples, rate) == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("name, codec", [("a.mp4", "aac"), ("a.mkv", "pcm_s16le"), ("a.ts", "aac")])
def test_late_sound_comes_out_late(tmp_path, name, codec):
    samples, rate = extract(tmp_path, name, "-f", "lavfi", "-i", "testsrc=d=3:s=64x64:r=10",
                            "-itsoffset", "0.5", *CLICK, "-c:v", "mpeg4", "-c:a", codec)
    assert first_loud(samples, rate) == pytest.approx(1.5, abs=0.02)


def test_silence_stays_silence(tmp_path):
    samples, _ = extract(tmp_path, "a.wav", "-f", "lavfi", "-i", "anullsrc=d=1")
    assert len(samples) and not samples.any()


# clicks at seconds 1, 2 and 3, in packets of 10 ms so that single ones can be left out
CLICKS = ["-f", "lavfi", "-i", "aevalsrc='if(lt(mod(t,1),0.005)*gte(t,1),0.25,0)':s=44100:d=4"]


@pytest.mark.parametrize("holes", [
    "between(t,0.495,0.575)",  # one of 80 ms
    "between(mod(t,0.25),0.045,0.055)",  # one of 10 ms every 0.25 s, never at a click
])
def test_a_hole_does_not_move_what_follows(tmp_path, holes):
    samples, rate = extract(tmp_path, "a.mkv", *CLICKS, "-af", f"asetnsamples=441,aselect='not({holes})'",
                            "-c:a", "pcm_s16le")
    for second in (1, 2, 3):
        around = samples[int((second - 0.2) * rate):int((second + 0.2) * rate)]
        assert first_loud(around, rate) == pytest.approx(0.2, abs=0.02)


@pytest.mark.parametrize("name, codec", [("a.wav", "pcm_s16le"), ("a.mp4", "aac"), ("a.mp3", "libmp3lame")])
def test_sound_without_holes_is_left_alone(tmp_path, name, codec):
    samples, rate = extract(tmp_path, name, "-f", "lavfi", "-i", "sine=f=220:d=20:r=44100", "-c:a", codec)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / name), "-ac", "1", "-ar", str(rate),
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    plain = np.frombuffer(raw, "<f4")
    assert len(samples) == len(plain)
    assert np.abs(samples - plain / np.abs(plain).max()).max() < 1e-4


def test_trembling_times_do_not_break_up_the_sound(tmp_path):
    # a live recording: unbroken sound in packets of 20 ms whose times are up to 15 ms off
    samples, rate = extract(tmp_path, "a.mkv", "-f", "lavfi", "-i", "sine=f=220:d=10:r=48000",
                            "-af", "asetnsamples=960,asetpts='N/SR/TB+0.015*sin(N/960*2.4)/TB'", "-c:a", "pcm_s16le")
    inside = np.abs(samples[rate // 2:-rate // 2])
    loudest_per_2_ms = inside[:len(inside) // 44 * 44].reshape(-1, 44).max(axis=1)
    assert loudest_per_2_ms.min() > 0.1, "silence was put into the sound"
