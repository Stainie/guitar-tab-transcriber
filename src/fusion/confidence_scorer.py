"""
Confidence scoring for audio and video predictions - Phase 3.1
"""
from typing import Dict


class ConfidenceScorer:
    """Score confidence of audio and video predictions
    
    A score is the weighted average of the factors that were measured; the others don't count.
    """
    
    def __init__(self, profile):
        self.profile = profile
        
        # Confidence thresholds (lower = more permissive)
        self.audio_min_confidence = 0.3
        self.video_min_confidence = 0.25
        
        # Weights for different factors
        self.weights = {
            'audio': {
                'pitch_confidence': 0.5,  # Increased - CREPE confidence is reliable
                'onset_clarity': 0.25,
                'frequency_stability': 0.25
            },
            'video': {
                'hand_detection': 0.35,   # Increased - if we see hands, trust more
                'finger_mapping': 0.25,
                'picking_detection': 0.15,  # Reduced - picking is hard to detect
                'calibration_quality': 0.25
            }
        }
    
    def score_audio_prediction(self, audio_note: Dict, context: Dict) -> float:
        """
        Score confidence of an audio-detected note
        
        Args:
            audio_note: Note from audio analysis
            context: What else was measured: onset_strength, frequency_variance
            
        Returns:
            Confidence score (0-1)
        """
        scores = {}
        context = context or {}
        
        # Pitch detection confidence (from CREPE) - most important factor
        if audio_note.get('confidence') is not None:
            scores['pitch_confidence'] = audio_note['confidence']
        
        # Onset clarity (how distinct the note start is)
        if 'onset_strength' in context:
            scores['onset_clarity'] = min(1.0, context['onset_strength'] / 10.0)
        
        # Frequency stability (less variation = more confident)
        if 'frequency_variance' in context:
            scores['frequency_stability'] = 1.0 / (1.0 + context['frequency_variance'] / 10.0)
        
        return self._average(scores, self.weights['audio'])
    
    def score_video_prediction(self, video_note: Dict, context: Dict) -> float:
        """
        Score confidence of a video-detected note
        
        Args:
            video_note: Note from video analysis
            context: What else was measured: position_clarity, picking_detected, calibration_quality
            
        Returns:
            Confidence score (0-1)
        """
        scores = {}
        context = context or {}
        
        # Hand detection confidence - most important; an open string has none
        if video_note.get('confidence') is not None:
            scores['hand_detection'] = video_note['confidence']
        
        # Finger mapping quality (is position unambiguous?)
        if 'position_clarity' in context:
            scores['finger_mapping'] = context['position_clarity']
        
        # Picking detection (did we see the string being played?)
        # Be more generous - even if picking not detected, don't penalize too much
        picking_detected = context.get('picking_detected', False) or video_note.get('played', False)
        scores['picking_detection'] = 0.8 if picking_detected else 0.4  # Was 1.0 / 0.3
        
        # Calibration quality - essential for accurate mapping
        if 'calibration_quality' in context:
            scores['calibration_quality'] = context['calibration_quality']
        
        return self._average(scores, self.weights['video'])
    
    def _average(self, scores: Dict, weights: Dict) -> float:
        """Weighted average; without any measurement 0.5, neither for nor against"""
        if not scores:
            return 0.5
        total = sum(score * weights[factor] for factor, score in scores.items())
        return min(1.0, total / sum(weights[factor] for factor in scores))
    
    def compare_predictions(self, audio_note: Dict, video_note: Dict) -> Dict:
        """
        Compare audio and video predictions for the same time window
        
        Returns:
            Dictionary with comparison results
        """
        # Check if notes match
        string_match = audio_note.get('string') == video_note.get('string')
        fret_match = audio_note.get('fret') == video_note.get('fret')
        
        # Pitch from video position (for comparison)
        video_pitch = self.profile.pitch_at(video_note['string'], video_note['fret'])
        pitch_difference = abs(audio_note['pitch'] - video_pitch)
        
        # Agreement score
        agreement = 0.0
        if string_match and fret_match:
            agreement = 1.0
        elif string_match:
            agreement = 0.5
        elif pitch_difference == 0:
            agreement = 0.7
        
        return {
            'string_match': string_match,
            'fret_match': fret_match,
            'pitch_difference': pitch_difference,
            'agreement': agreement
        }
