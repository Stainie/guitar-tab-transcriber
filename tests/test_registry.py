"""The registry in data_registry/: every entry is complete, and every model that src/ loads has one."""
import ast
import re
from datetime import date
from pathlib import Path

import pytest
import yaml

from src.audio.pitch_detector import PitchDetector

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data_registry"
FIELDS = {"name", "kind", "used_for", "version", "origin", "licence", "licence_url", "read_on", "allows", "credit",
          "how_to_get", "files", "remarks"}
USES = {"use", "training", "published_weights", "commercial_use"}
# Libraries that bring a model with them or load one. A new one that src/ imports belongs here.
MODEL_LIBRARIES = {"crepe", "mediapipe", "torch", "tensorflow", "keras", "onnxruntime", "transformers",
                   "basic_pitch", "demucs"}


def entries():
    return {path.stem: yaml.safe_load(path.read_text(encoding="utf-8")) for path in REGISTRY.glob("*.yaml")}


def models_loaded():
    """The names of the entries that the code in src/ needs."""
    needed = set()
    for path in (ROOT / "src").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported = [node.module]
            else:
                continue
            needed |= {name.split(".")[0] for name in imported} & MODEL_LIBRARIES
        # MediaPipe holds many models: each solution is one of its own. drawing_utils is none.
        solutions = {name for name in re.findall(r"\bsolutions\.(\w+)", source) if not name.startswith("drawing_")}
        needed |= {f"mediapipe-{name}" for name in solutions}
    if any(name.startswith("mediapipe-") for name in needed):
        needed.discard("mediapipe")
    return needed


def test_the_models_in_the_code_are_found():
    assert {"crepe", "mediapipe-hands"} <= models_loaded()


def test_every_model_that_is_loaded_has_an_entry():
    missing = models_loaded() - {name for name, entry in entries().items() if entry["kind"] == "model"}
    assert not missing, f"no entry in data_registry/ for: {', '.join(sorted(missing))}"


def test_the_crepe_weights_that_are_used_are_listed():
    weights = f"model-{PitchDetector().model_capacity}.h5"
    assert weights in [Path(file["path"]).name for file in entries()["crepe"]["files"]]


@pytest.mark.parametrize("path", sorted(REGISTRY.glob("*.yaml")), ids=lambda path: path.stem)
def test_an_entry_has_every_field(path):
    entry = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(entry) == FIELDS
    assert entry["name"] == path.stem
    assert entry["kind"] in ("model", "dataset")
    assert isinstance(entry["read_on"], date)
    assert set(entry["allows"]) == USES
    # quoted in the file: a bare yes or no would be read as true or false
    assert set(entry["allows"].values()) <= {"yes", "no", "unknown"}
    assert all(entry[field] for field in FIELDS)
    for file in entry["files"]:
        assert set(file) == {"path", "sha256"}
        assert re.fullmatch("[0-9a-f]{64}", file["sha256"])
