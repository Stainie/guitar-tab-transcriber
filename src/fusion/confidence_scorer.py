"""
Confidence scoring for audio and video predictions - Phase 3.1
"""
import numpy as np
from typing import Dict, List, Optional


class ConfidenceScorer:
    """Score confidence of audio and video predictions"""
    
    def __init__(self):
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
            context: Additional context (adjacent notes, etc.)
            
        Returns:
            Confidence score (0-1)
        """
        scores = []
        context = context or {}
        
        # Pitch detection confidence (from CREPE) - most important factor
        pitch_conf = audio_note.get('confidence', 0.5)
        scores.append(pitch_conf * self.weights['audio']['pitch_confidence'])
        
        # Onset clarity (how distinct the note start is)
        # Default to moderate clarity if not provided
        onset_strength = context.get('onset_strength', 5.0)
        onset_clarity = min(1.0, onset_strength / 10.0)
        scores.append(onset_clarity * self.weights['audio']['onset_clarity'])
        
        # Frequency stability (less variation = more confident)
        # Default to stable if not provided
        variance = context.get('frequency_variance', 2.0)
        stability = 1.0 / (1.0 + variance / 10.0)
        scores.append(stability * self.weights['audio']['frequency_stability'])
        
        total_score = sum(scores)
        
        # Ensure we return meaningful scores
        # Scale up if sum of weights is less than 1
        return min(1.0, total_score)
    
    def score_video_prediction(self, video_note: Dict, context: Dict) -> float:
        """
        Score confidence of a video-detected note
        
        Args:
            video_note: Note from video analysis
            context: Additional context (calibration state, etc.)
            
        Returns:
            Confidence score (0-1)
        """
        scores = []
        context = context or {}
        
        # Hand detection confidence - most important
        hand_conf = video_note.get('confidence', 0.5)
        scores.append(hand_conf * self.weights['video']['hand_detection'])
        
        # Finger mapping quality (is position unambiguous?)
        # Default to moderate clarity if not provided
        mapping_quality = context.get('position_clarity', 0.6)
        scores.append(mapping_quality * self.weights['video']['finger_mapping'])
        
        # Picking detection (did we see the string being played?)
        # Check both context and video note for picking info
        picking_in_context = context.get('picking_detected', False)
        picking_in_note = video_note.get('played', False)
        picking_detected = picking_in_context or picking_in_note
        
        # Be more generous - even if picking not detected, don't penalize too much
        picking_conf = 0.8 if picking_detected else 0.4  # Was 1.0 / 0.3
        scores.append(picking_conf * self.weights['video']['picking_detection'])
        
        # Calibration quality - essential for accurate mapping
        calib_quality = context.get('calibration_quality', 0.7)
        scores.append(calib_quality * self.weights['video']['calibration_quality'])
        
        total_score = sum(scores)
        return min(1.0, total_score)
    
    def compare_predictions(self, audio_note: Dict, video_note: Dict) -> Dict:
        """
        Compare audio and video predictions for the same time window
        
        Returns:
            Dictionary with comparison results
        """
        # Check if notes match
        string_match = audio_note.get('string') == video_note.get('string')
        fret_match = audio_note.get('fret') == video_note.get('fret')
        
        # Calculate frequency from video position (for comparison)
        video_freq = self._calculate_frequency_from_position(
            video_note.get('string', 0),
            video_note.get('fret', 0)
        )
        
        audio_freq = audio_note.get('frequency', 0)
        
        # Frequency difference in cents
        if audio_freq > 0 and video_freq > 0:
            freq_diff_cents = abs(1200 * np.log2(audio_freq / video_freq))
        else:
            freq_diff_cents = 999  # No comparison possible
        
        # Agreement score
        agreement = 0.0
        if string_match and fret_match:
            agreement = 1.0
        elif string_match:
            agreement = 0.5
        elif freq_diff_cents < 100:  # Within 1 semitone
            agreement = 0.7
        
        return {
            'string_match': string_match,
            'fret_match': fret_match,
            'frequency_diff_cents': freq_diff_cents,
            'agreement': agreement,
            'audio_freq': audio_freq,
            'video_freq': video_freq
        }
    
    def _calculate_frequency_from_position(self, string: int, fret: int) -> float:
        """Calculate expected frequency for a string/fret position"""
        from config.guitar_config import STANDARD_TUNING
        
        if string >= len(STANDARD_TUNING):
            return 0
        
        note, octave = STANDARD_TUNING[string]
        
        # Note to frequency conversion
        note_offsets = {
            'C': -9, 'C#': -8, 'D': -7, 'D#': -6,
            'E': -5, 'F': -4, 'F#': -3, 'G': -2,
            'G#': -1, 'A': 0, 'A#': 1, 'B': 2
        }
        
        # A4 = 440 Hz
        a4_freq = 440.0
        semitones_from_a4 = note_offsets[note] + (octave - 4) * 12 + fret
        
        return a4_freq * (2 ** (semitones_from_a4 / 12))