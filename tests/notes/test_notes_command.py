import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
VALID = {
    "format": "guitar-tab-notes", "version": 1,
    "made_by": [{"name": "by hand", "version": "1"}],
    "source": {"name": "a.wav", "duration": 2},
    "profile": {"tuning": [28, 33, 38, 43], "capo": 0, "frets": 20},
    "notes": [{"onset": 0, "offset": 1, "pitch": 28, "string": 0, "fret": 0}],
}


def run(*arguments):
    return subprocess.run([sys.executable, "-m", "src.notes", *map(str, arguments)],
                          cwd=ROOT, capture_output=True, text=True)


def test_valid_file(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps(VALID))
    result = run(tmp_path / "a.json")
    assert (result.returncode, result.stdout, result.stderr) == (0, "valid: 1 note\n", "")


def test_invalid_file(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({**VALID, "version": 2, "extra": 0}))
    result = run(tmp_path / "a.json")
    assert result.returncode == 1
    assert "version: " in result.stdout and "extra: " in result.stdout
    assert "Traceback" not in result.stderr


def test_a_field_name_that_cannot_be_printed_is_escaped(tmp_path):
    (tmp_path / "a.json").write_text('{"\\ud800": 1}')
    result = run(tmp_path / "a.json")
    assert (result.returncode, result.stderr) == (1, "")
    assert "\\ud800: is not a field" in result.stdout


@pytest.mark.parametrize("content", ["not json", None, '{"a": 1, "a": 2}', '{"\\ud800": 1, "\\ud800": 2}'])
def test_unreadable_file(tmp_path, content):
    path = tmp_path / "a.json"
    if content is not None:
        path.write_text(content)
    result = run(path)
    assert (result.returncode, result.stdout) == (2, "")
    assert len(result.stderr.splitlines()) == 1 and "a.json" in result.stderr


def test_wrong_arguments():
    assert run().returncode == 2
