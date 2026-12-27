"""The old script goes when the benchmark comes (mission 2). Until then it may not call wrong note files right."""
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "verify_accuracy.py"


def test_it_refuses_note_files(tmp_path):
    path = tmp_path / "a.notes.json"
    path.write_text(json.dumps({"format": "guitar-tab-notes", "version": 1, "notes": [{"onset": 1, "offset": 2, "pitch": 40}]}))
    result = subprocess.run([sys.executable, str(SCRIPT), str(path), str(path)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1
    assert "can't compare note files" in result.stderr
    assert "accura" not in result.stdout.lower()
