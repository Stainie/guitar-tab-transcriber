"""probe, on files made here with ffmpeg. Without ffmpeg these fail: the program needs it too."""
import shlex
import subprocess

import pytest

from src.media import MediaError, probe

SOUND = ["-f", "lavfi", "-i", "sine=d=2"]
PICTURE = ["-f", "lavfi", "-i", "testsrc=d=2:s=64x64:r=10"]


def ffmpeg(*arguments):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, arguments)], check=True)


def test_sound_only(tmp_path):
    ffmpeg(*SOUND, tmp_path / "a.wav")
    info = probe(tmp_path / "a.wav")
    assert (info.has_sound, info.has_picture) == (True, False)
    assert info.duration == pytest.approx(2, abs=0.01)


@pytest.mark.parametrize("name", ["a.mp4", "a.mkv", "a.ts"])  # a .ts file doesn't start at 0
def test_each_stream_starts_where_it_does(tmp_path, name):
    ffmpeg(*PICTURE, "-itsoffset", "0.5", *SOUND, "-c:v", "mpeg4", "-c:a", "aac", tmp_path / name)
    info = probe(tmp_path / name)
    assert info.sound_start == pytest.approx(0.5, abs=0.05)
    assert info.picture_start == pytest.approx(0, abs=0.05)
    if name != "a.ts":  # an MPEG-TS file only estimates its length
        assert info.duration == pytest.approx(2.5, abs=0.1)


def test_a_cover_is_not_a_picture(tmp_path):
    ffmpeg("-f", "lavfi", "-i", "color=s=64x64", "-frames:v", "1", tmp_path / "cover.png")
    ffmpeg(*SOUND, "-i", tmp_path / "cover.png", "-map", "0", "-map", "1", "-c:v", "copy",
           "-disposition:v", "attached_pic", tmp_path / "a.mp3")
    info = probe(tmp_path / "a.mp3")
    assert (info.has_sound, info.has_picture) == (True, False)


def test_a_file_that_does_not_say_its_length(tmp_path):
    with open(tmp_path / "a.webm", "wb") as f:  # written to a pipe, the header stays without a duration
        subprocess.run(["ffmpeg", "-v", "error", *SOUND, "-f", "webm", "-"], check=True, stdout=f)
    assert probe(tmp_path / "a.webm").duration == pytest.approx(2, abs=0.05)


def test_a_name_with_a_colon_and_a_dash(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ffmpeg(*SOUND, "file:-take: 2.wav")
    assert probe("-take: 2.wav").has_sound


@pytest.mark.parametrize("name", ["a.mp4", "a.txt"])
def test_text_is_not_media(tmp_path, name):
    (tmp_path / name).write_text("not a video\n" * 20)
    with pytest.raises(MediaError, match="can't be read"):
        probe(tmp_path / name)


def test_missing_file(tmp_path):
    with pytest.raises(MediaError, match="There is no file"):
        probe(tmp_path / "gone.mp4")


def test_ffmpeg_not_installed(tmp_path, monkeypatch):
    ffmpeg(*SOUND, tmp_path / "a.wav")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(MediaError, match="isn't installed"):
        probe(tmp_path / "a.wav")


def joined(folder, name, second):
    """A recording of 2 s and, byte by byte after it, one whose clock starts at `second`."""
    for part, starts in ("1.ts", 0), ("2.ts", second):
        ffmpeg(*SOUND, "-output_ts_offset", starts, folder / part)
    (folder / name).write_bytes((folder / "1.ts").read_bytes() + (folder / "2.ts").read_bytes())
    return folder / name


@pytest.mark.parametrize("second", [0, 1.4, 603])
def test_a_clock_that_jumps(tmp_path, second):
    path = joined(tmp_path, "a 'b'.ts", second)
    with pytest.raises(MediaError, match="clock jumps at 2.0 s") as error:
        probe(path)

    command = shlex.split(str(error.value).split("first: ")[1])  # the way out works
    subprocess.run([command[0], "-v", "error", *command[1:]], check=True, cwd=tmp_path)
    assert probe(tmp_path / command[-1]).duration == pytest.approx(4, abs=0.1)


@pytest.mark.parametrize("second", [1.7, 60])
def test_a_small_step_back_and_a_pause_are_fine(tmp_path, second):
    assert probe(joined(tmp_path, "a.ts", second)).has_sound
