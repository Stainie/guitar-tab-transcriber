import json
import re
from pathlib import Path

from src.notes.notefile import check

DOCUMENT = Path(__file__).resolve().parents[2] / "docs" / "note-format.md"


def test_the_example_in_the_document_is_valid():
    blocks = re.findall(r"^```json\n(.*?)^```", DOCUMENT.read_text(), re.M | re.S)
    assert len(blocks) == 1
    example = json.loads(blocks[0])
    assert check(example) == []
    # It shows the rule for pitch: a capo, and not six strings.
    assert example["profile"]["capo"] > 0 and len(example["profile"]["tuning"]) != 6
    assert any("string" in note for note in example["notes"])
