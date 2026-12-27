"""The command on every kind of file, made here with ffmpeg; stand-ins hear the notes."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import main
import src.pipeline

ROOT = Path(__file__).resolve().parents[1]
SOUND = ["-f", "lavfi", "-i", "sine=f=110:d=2"]
PICTURE = ["-f", "lavfi", "-i", "testsrc=d=3:s=64x64:r=10"]
CODECS = ["-c:v", "mpeg4", "-c:a", "aac"]


class Pitch:
    """Hears one steady pitch wherever there is sound."""
    model_capacity = "tiny"
    frequency = 110.0  # A2

    def detect(self, audio, rate):
        times = np.arange(0, len(audio) / rate, 0.01)
        return np.full(len(times), self.frequency), np.full(len(times), 0.9), times


class Onsets:
    def detect(self, audio, rate):
        return [float(np.argmax(np.abs(audio) > 0.1)) / rate]


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch):
    monkeypatch.setattr(src.pipeline, "PitchDetector", Pitch)
    monkeypatch.setattr(src.pipeline, "OnsetDetector", Onsets)


def ffmpeg(*arguments):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, arguments)], check=True)


def make(folder, kind):
    path = folder / f"{kind}.mp4"
    if kind == "audio":
        path = folder / "audio.wav"
        ffmpeg(*SOUND, path)
    elif kind == "video":
        ffmpeg(*PICTURE, "-f", "lavfi", "-i", "sine=f=110:d=3", *CODECS, path)
    elif kind == "silent":
        ffmpeg(*PICTURE, *CODECS, path)
    elif kind == "late":
        ffmpeg(*PICTURE, "-itsoffset", "0.5", "-f", "lavfi", "-i", "sine=f=110:d=2.5", *CODECS, path)
    elif kind == "early":
        ffmpeg(*PICTURE, "-f", "lavfi", "-i", "sine=f=110:d=1", *CODECS, path)
    elif kind == "cover":
        path = folder / "cover.mp3"
        ffmpeg("-f", "lavfi", "-i", "color=s=64x64", "-frames:v", "1", folder / "cover.png")
        ffmpeg(*SOUND, "-i", folder / "cover.png", "-map", "0", "-map", "1", "-c:v", "copy",
               "-disposition:v", "attached_pic", path)
    elif kind == "text":
        path.write_text("not a video\n")
    return path


def run(capsys, *arguments):
    """(exit code, stdout, stderr)"""
    try:
        code = main.main([str(a) for a in arguments])
    except SystemExit as exit_:
        code = exit_.code
    return (code, *capsys.readouterr())


def results(folder, stem):
    return json.loads((folder / f"{stem}.notes.json").read_text()), (folder / f"{stem}.tab.txt").read_text()


@pytest.mark.parametrize("kind, codes, count", [
    ("audio", ["no_picture"], 1),
    ("video", ["picture_not_used"], 1),
    ("silent", ["no_sound", "picture_not_used", "no_notes"], 0),
    ("late", ["picture_not_used"], 1),
    ("early", ["sound_ends_early", "picture_not_used"], 1),
    ("cover", ["no_picture"], 1),
])
def test_every_kind_of_file(tmp_path, capsys, kind, codes, count):
    out = tmp_path / "new" / "out"
    path = make(tmp_path, kind)
    code, printed, errors = run(capsys, path, "-o", out)

    assert (code, errors) == (0, "")
    data, tab = results(out, path.stem)
    assert [m["code"] for m in data["messages"]] == ["default_instrument", *codes]
    assert len(data["notes"]) == count
    assert str(out / f"{path.stem}.tab.txt") in printed and str(out / f"{path.stem}.notes.json") in printed
    assert "6 strings, standard tuning" in printed and f"Notes: {count}\n" in printed
    assert all(f"Note: {m['text']}\n" in printed for m in data["messages"])
    assert f"{count} note" in tab
    if kind == "late":
        assert data["notes"][0]["onset"] == pytest.approx(0.5, abs=0.05)


def test_an_earlier_run_is_replaced(tmp_path, capsys):
    (tmp_path / "audio.tab.txt").write_text("old")
    assert run(capsys, make(tmp_path, "audio"), "-o", tmp_path)[0] == 0
    assert results(tmp_path, "audio")[1].startswith("Guitar tab: audio.wav")


@pytest.mark.parametrize("kind, says", [("text", "can't be read"), ("missing", "There is no file")])
def test_a_file_that_cannot_be_read(tmp_path, kind, says):
    path = make(tmp_path, kind)
    result = subprocess.run([sys.executable, "main.py", str(path), "-o", str(tmp_path / "out")],
                            cwd=ROOT, capture_output=True, text=True)
    assert (result.returncode, result.stdout) == (2, "")
    assert says in result.stderr and result.stderr.count("\n") == 1
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("arguments, says", [
    (["--strings", "9"], "4 to 8 strings"),
    (["--strings", "six"], "invalid int value"),
    (["--tuning", "nope"], "no tuning called"),
    (["--capo", "30"], "partial capo"),
    (["--capo", "2:345"], "partial capo"),
    (["--loud"], "unrecognized arguments"),
])
def test_wrong_argument(tmp_path, capsys, arguments, says):
    code, printed, errors = run(capsys, make(tmp_path, "audio"), "-o", tmp_path / "out", *arguments)
    assert (code, printed) == (2, "")
    assert says in errors and errors.count("\n") == 1
    assert not (tmp_path / "out").exists()


def test_output_that_is_a_file(tmp_path, capsys):
    path = make(tmp_path, "audio")
    code, _, errors = run(capsys, path, "-o", path)
    assert code == 2 and "is a file" in errors and errors.count("\n") == 1


def test_a_name_that_is_not_text(tmp_path):
    path = os.fsencode(make(tmp_path, "audio").rename(tmp_path / "x.wav"))
    odd = path.replace(b"x.wav", b"uni\xff.wav")
    os.rename(path, odd)
    program = ("import sys, main, src.pipeline\nfrom test_command import Pitch, Onsets\n"
               "src.pipeline.PitchDetector, src.pipeline.OnsetDetector = Pitch, Onsets\nmain.main()")
    result = subprocess.run([sys.executable, "-c", program, odd, "-o", str(tmp_path / "out")], cwd=ROOT,
                            env={**os.environ, "PYTHONPATH": f"{ROOT}:{ROOT / 'tests'}"}, capture_output=True)
    assert (result.returncode, result.stderr) == (0, b"")
    assert "uni?.tab.txt" in result.stdout.decode()

    out = os.fsencode(tmp_path / "out")
    assert sorted(os.listdir(out)) == [b"uni\xff.notes.json", b"uni\xff.tab.txt"]
    with open(out + b"/uni\xff.notes.json", encoding="utf-8") as f:
        assert json.load(f)["source"]["name"] == "uni\ufffd.wav"
    with open(out + b"/uni\xff.tab.txt", encoding="utf-8") as f:
        assert f.read().startswith("Guitar tab: uni\ufffd.wav")


@pytest.mark.parametrize("blocked", ["audio.tab.txt", "audio.notes.json"])
@pytest.mark.parametrize("earlier", [False, True])
def test_two_files_or_none(tmp_path, capsys, blocked, earlier):
    out = tmp_path / "out"
    (out / blocked).mkdir(parents=True)  # a folder where the file should go
    other = out / ({"audio.tab.txt", "audio.notes.json"} - {blocked}).pop()
    if earlier:
        other.write_text("old")
    code, printed, errors = run(capsys, make(tmp_path, "audio"), "-o", out)

    assert (code, printed) == (2, "")
    assert "can't be written" in errors and errors.count("\n") == 1
    assert sorted(out.iterdir()) == sorted([out / blocked, *([other] if earlier else [])])
    assert not earlier or other.read_text() == "old"


def test_a_folder_closed_to_us(tmp_path, capsys):
    path, closed = make(tmp_path, "audio"), tmp_path / "closed"
    closed.mkdir(mode=0o000)
    ran = [run(capsys, path, "-o", out) for out in (closed, closed / "out")]
    closed.chmod(0o700)  # or pytest can't remove it
    for code, printed, errors in ran:
        assert (code, printed) == (2, "")
        assert "can't be written" in errors and errors.count("\n") == 1


def test_a_name_too_long_for_the_results(tmp_path, capsys):
    path = make(tmp_path, "audio").rename(tmp_path / f"{'x' * 250}.wav")
    code, _, errors = run(capsys, path, "-o", tmp_path / "new" / "out")
    assert code == 2 and "can't be written" in errors and errors.count("\n") == 1
    assert not (tmp_path / "new").exists()


def test_the_instrument_reaches_the_output(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(Pitch, "frequency", 61.74)  # B1: the open lowest string with the capo
    code, printed, _ = run(capsys, make(tmp_path, "audio"), "-o", tmp_path,
                           "--strings", "7", "--tuning", "drop-a", "--capo", "2")
    data, tab = results(tmp_path, "audio")

    header = "7 strings, drop-a tuning (A1 E2 A2 D3 G3 B3 E4), capo on fret 2"
    assert code == 0 and header in tab and header in printed
    assert data["profile"] == {"tuning": [33, 40, 45, 50, 55, 59, 64], "capo": 2, "frets": 22, "name": "drop-a"}
    assert [(n["pitch"], n["string"], n["fret"]) for n in data["notes"]] == [(35, 0, 0)]
    assert [m["code"] for m in data["messages"]] == ["no_picture"]  # everything was given


@pytest.mark.parametrize("arguments, says", [
    ([], "Assumed, as not given: 6 strings, standard tuning, no capo."),
    (["--strings", "4"], "Assumed, as not given: standard tuning, no capo."),
    (["--tuning", "drop-d", "--capo", "0"], "Assumed, as not given: 6 strings."),
    (["--tuning", "E1 A1 D2 G2"], "Assumed, as not given: no capo."),
])
def test_what_was_assumed_is_said(tmp_path, capsys, arguments, says):
    assert f"Note: {says}\n" in run(capsys, make(tmp_path, "audio"), "-o", tmp_path, *arguments)[1]


HEAVY = "{'tensorflow', 'mediapipe', 'cv2', 'librosa', 'crepe'}"


@pytest.mark.parametrize("program", [
    "import src.pipeline",
    "import runpy\nsys.argv = ['main.py', '--help']\n"
    "try:\n    runpy.run_path('main.py', run_name='__main__')\nexcept SystemExit as e:\n    assert e.code == 0",
])
def test_nothing_heavy_is_loaded(program):
    program = f"import sys\n{program}\nassert not {HEAVY} & set(sys.modules), {HEAVY} & set(sys.modules)"
    result = subprocess.run([sys.executable, "-c", program], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
