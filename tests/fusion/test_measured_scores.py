"""Only what was measured counts in a score, and places come from the instrument that was given."""
import pytest

from src.fusion.confidence_scorer import ConfidenceScorer
from src.fusion.multimodal_fusion import MultimodalFusion
from src.fusion.position_optimizer import PositionOptimizer
from src.notes import InstrumentProfile

SCORER = ConfidenceScorer(InstrumentProfile.create())


def test_a_factor_that_was_not_measured_does_not_count():
    assert SCORER.score_audio_prediction({"confidence": 0.8}, {}) == pytest.approx(0.8)
    # 0.8 with weight 0.5, and 1.0 with weight 0.25
    assert SCORER.score_audio_prediction({"confidence": 0.8}, {"onset_strength": 10}) == pytest.approx(0.65 / 0.75)
    # the hand 0.9 with weight 0.35, and picking seen, 0.8 with weight 0.15
    seen = {"confidence": 0.9, "played": True}
    assert SCORER.score_video_prediction(seen, {}) == pytest.approx((0.315 + 0.12) / 0.5)
    assert SCORER.score_video_prediction({"played": True}, {}) == pytest.approx(0.8)


@pytest.mark.parametrize("strings", [4, 6, 8])
def test_the_pitch_is_looked_up_on_the_string_that_was_seen(strings):
    profile = InstrumentProfile.create(strings, capo=3)
    fusion = MultimodalFusion(profile)
    pitch = profile.pitch_at(strings - 2, 7)
    assert fusion._find_fret_for_pitch_on_string(pitch, strings - 2) == 7
    assert fusion._find_fret_for_pitch_on_string(pitch, strings - 1) == pitch - profile.pitch_at(strings - 1, 0)


@pytest.mark.parametrize("strings", [4, 8])
def test_the_optimiser_stays_on_the_instrument(strings):
    profile = InstrumentProfile.create(strings, capo=3)
    notes = [{"time": t, "string": t % 2, "fret": fret, "pitch": profile.pitch_at(t % 2, fret), "source": "audio_only",
              "confidence": 0.5} for t, fret in enumerate([5, 7, 9, 12, profile.last_fret])]
    for note in PositionOptimizer(profile).optimize_positions(notes):
        assert profile.pitch_at(note["string"], note["fret"]) == note["pitch"]
