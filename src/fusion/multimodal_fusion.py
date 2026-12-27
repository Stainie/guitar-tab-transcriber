"""
Multimodal fusion - combine audio and video predictions - Phase 3.2 & 3.3
"""
from typing import List, Dict, Optional, Tuple
from src.fusion.confidence_scorer import ConfidenceScorer


class MultimodalFusion:
    """Fuse audio and video predictions intelligently
    
    Notes are dictionaries with time, string and fret (from the capo); audio notes have a pitch (MIDI), and what else
    is known about them under 'heard', which stays with every note that an audio note went into.
    """
    
    def __init__(self, 
                 profile,
                 audio_weight=0.4,
                 video_weight=0.6,
                 mode='balanced'):
        """
        Args:
            profile: The instrument, an InstrumentProfile
            audio_weight: Weight for audio predictions (0-1)
            video_weight: Weight for video predictions (0-1)
            mode: 'strict', 'balanced', or 'permissive'
        """
        self.profile = profile
        self.audio_weight = audio_weight
        self.video_weight = video_weight
        self.mode = mode
        self.confidence_scorer = ConfidenceScorer(profile)
        
        # Timing tolerance for matching audio/video events (seconds)
        self.time_tolerance = 0.20 if mode == 'permissive' else 0.15
        
        # Confidence thresholds based on mode
        self._set_thresholds(mode)
    
    def _find_fret_for_pitch_on_string(self, pitch: int, string: int) -> Optional[int]:
        """
        Given a pitch and a string, find what fret would produce that pitch.
        
        This is used when video tells us which string is being played, and we use
        audio to determine the exact fret.
        
        Args:
            pitch: Detected audio pitch, a MIDI number
            string: String index, 0 for the lowest string
            
        Returns:
            Fret number or None if no valid fret found
        """
        # Try different octave interpretations
        for shift in [0, -12, 12, -24]:  # Original, octave down, octave up, 2 octaves down
            for position in self.profile.positions(pitch + shift):
                if position.string == string:
                    return position.fret
        
        return None
    
    def _set_thresholds(self, mode: str):
        """Set confidence thresholds based on mode"""
        if mode == 'strict':
            self.audio_only_threshold = 0.5
            self.video_only_threshold = 0.4
            self.fused_min_threshold = 0.3
            self.require_played = True
        elif mode == 'permissive':
            self.audio_only_threshold = 0.2
            self.video_only_threshold = 0.15
            self.fused_min_threshold = 0.1
            self.require_played = False
        else:  # balanced
            self.audio_only_threshold = 0.3
            self.video_only_threshold = 0.25
            self.fused_min_threshold = 0.2
            self.require_played = False
    
    def fuse_predictions(self,
                        audio_notes: List[Dict],
                        video_notes: List[Dict],
                        audio_context: Dict = None,
                        video_context: Dict = None) -> List[Dict]:
        """
        Fuse audio and video predictions into final transcription
        
        Args:
            audio_notes: Notes from audio analysis (Phase 1)
            video_notes: Notes from video analysis (Phase 2)
            audio_context: Additional audio context
            video_context: Additional video context
            
        Returns:
            List of fused note predictions
        """
        audio_context = audio_context or {}
        video_context = video_context or {}
        
        # Match audio and video notes by time
        matched_pairs, unmatched_audio, unmatched_video = self._match_notes_by_time(
            audio_notes, video_notes
        )
        
        fused_notes = []
        
        # Process matched pairs
        for audio_note, video_note in matched_pairs:
            fused_note = self._fuse_note_pair(
                audio_note, video_note,
                audio_context, video_context
            )
            if fused_note:
                fused_note['heard'] = audio_note.get('heard')
                fused_notes.append(fused_note)
        
        # Process unmatched audio notes (no video confirmation)
        for audio_note in unmatched_audio:
            audio_conf = self.confidence_scorer.score_audio_prediction(
                audio_note, audio_context
            )
            
            # Only include if confidence meets threshold
            if audio_conf >= self.audio_only_threshold:
                note = audio_note.copy()
                note['source'] = 'audio_only'
                # Don't scale down confidence too much - preserve more information
                note['confidence'] = audio_conf * (0.7 + 0.3 * self.audio_weight)
                fused_notes.append(note)
        
        # Process unmatched video notes (no audio confirmation)
        for video_note in unmatched_video:
            video_conf = self.confidence_scorer.score_video_prediction(
                video_note, video_context
            )
            
            # Include if confidence meets threshold
            # Optionally require 'played' flag depending on mode
            played_ok = (not self.require_played) or video_note.get('played', False)
            # Also include if fretted (finger on string) even without picking detection
            fretted = video_note.get('fret', -1) >= 0 and video_note.get('string') is not None
            
            if video_conf >= self.video_only_threshold and (played_ok or fretted):
                note = video_note.copy()
                note['source'] = 'video_only'
                # Boost confidence if played was explicitly detected
                boost = 1.2 if video_note.get('played', False) else 1.0
                note['confidence'] = video_conf * self.video_weight * boost
                fused_notes.append(note)
        
        # Sort by time
        fused_notes.sort(key=lambda n: n.get('time', 0))
        
        return fused_notes
    
    def _match_notes_by_time(self,
                            audio_notes: List[Dict],
                            video_notes: List[Dict]) -> Tuple[List, List, List]:
        """
        Match audio and video notes that occur at similar times
        
        Returns:
            Tuple of (matched_pairs, unmatched_audio, unmatched_video)
        """
        matched_pairs = []
        used_audio = set()
        used_video = set()
        
        # Try to match each video note with audio notes
        for v_idx, video_note in enumerate(video_notes):
            video_time = video_note.get('time', video_note.get('timestamp', 0))
            
            best_audio_idx = None
            min_time_diff = float('inf')
            
            # Find closest audio note in time
            for a_idx, audio_note in enumerate(audio_notes):
                if a_idx in used_audio:
                    continue
                
                audio_time = audio_note.get('time', 0)
                time_diff = abs(audio_time - video_time)
                
                if time_diff < self.time_tolerance and time_diff < min_time_diff:
                    min_time_diff = time_diff
                    best_audio_idx = a_idx
            
            # If match found, pair them
            if best_audio_idx is not None:
                matched_pairs.append((audio_notes[best_audio_idx], video_note))
                used_audio.add(best_audio_idx)
                used_video.add(v_idx)
        
        # Collect unmatched notes
        unmatched_audio = [n for i, n in enumerate(audio_notes) if i not in used_audio]
        unmatched_video = [n for i, n in enumerate(video_notes) if i not in used_video]
        
        return matched_pairs, unmatched_audio, unmatched_video
    
    def _fuse_note_pair(self,
                       audio_note: Dict,
                       video_note: Dict,
                       audio_context: Dict,
                       video_context: Dict) -> Optional[Dict]:
        """
        Fuse a matched audio-video note pair
        
        Key insight: When video clearly shows which string is being played,
        trust that string assignment and find the correct fret for the audio pitch.
        
        Returns:
            Fused note or None if conflict cannot be resolved
        """
        # Score both predictions
        audio_conf = self.confidence_scorer.score_audio_prediction(audio_note, audio_context)
        video_conf = self.confidence_scorer.score_video_prediction(video_note, video_context)
        
        # Compare predictions
        comparison = self.confidence_scorer.compare_predictions(audio_note, video_note)
        
        # Case 1: Perfect agreement - both modalities say the same thing
        if comparison['string_match'] and comparison['fret_match']:
            return self._merge_agreeing_notes(
                audio_note, video_note, audio_conf, video_conf
            )
        
        # Case 2: Video shows a finger position - use video's string, find matching fret
        video_string = video_note.get('string')
        
        if video_string is not None:
            # Check if the audio pitch could be played on the video string
            best_fret = self._find_fret_for_pitch_on_string(audio_note['pitch'], video_string)
            
            if best_fret is not None:
                # Video shows the string, audio gives us the pitch -> combine them
                fused = video_note.copy()
                fused['time'] = audio_note.get('time', video_note.get('time', 0))
                fused['string'] = video_string
                fused['fret'] = best_fret
                fused['pitch'] = audio_note['pitch']
                fused['source'] = 'video_corrected'
                fused['confidence'] = (audio_conf + video_conf) / 2 * 1.3  # Corroboration boost
                fused['audio_original_string'] = audio_note.get('string')
                fused['audio_original_fret'] = audio_note.get('fret')
                fused['correction_applied'] = 'string_from_video'
                
                if 'duration' in audio_note:
                    fused['duration'] = audio_note['duration']
                
                return fused
        
        # Case 3: Octave error (common in pitch detection)
        if comparison['pitch_difference'] == 12:
            return self._resolve_octave_error(
                audio_note, video_note, audio_conf, video_conf
            )
        
        # Case 4: Same pitch but different position (alternate fingering)
        if comparison['pitch_difference'] == 0:
            # Same note, different position - trust video for position
            return self._resolve_position_conflict(
                audio_note, video_note, audio_conf, video_conf
            )
        
        # Case 5: Significant disagreement - use confidence-weighted voting
        if comparison['agreement'] < 0.5:
            if video_conf > audio_conf * 1.2:  # Video more confident
                note = video_note.copy()
                note['confidence'] = video_conf * self.video_weight
                note['source'] = 'video_priority'
                return note
            elif audio_conf > video_conf * 1.5:
                note = audio_note.copy()
                note['confidence'] = audio_conf * self.audio_weight
                note['source'] = 'audio_priority'
                # Store video position as alternative
                note['video_position'] = {
                    'string': video_note.get('string'),
                    'fret': video_note.get('fret')
                }
                return note
            else:
                return self._weighted_fusion(
                    audio_note, video_note, audio_conf, video_conf
                )
        
        # Default: merge with agreement weighting
        return self._merge_agreeing_notes(
            audio_note, video_note, audio_conf, video_conf, comparison['agreement']
        )
    
    def _merge_agreeing_notes(self,
                             audio_note: Dict,
                             video_note: Dict,
                             audio_conf: float,
                             video_conf: float,
                             agreement: float = 1.0) -> Dict:
        """Merge notes that agree (or mostly agree)"""
        # Weighted confidence with corroboration boost
        total_weight = self.audio_weight * audio_conf + self.video_weight * video_conf
        
        # CORROBORATION BOOST: When both modalities agree, confidence should be 
        # higher than either alone. This rewards multimodal evidence.
        corroboration_boost = 1.0
        if agreement >= 0.8:
            corroboration_boost = 1.5  # Strong agreement - high boost
        elif agreement >= 0.5:
            corroboration_boost = 1.3  # Partial agreement - moderate boost
        else:
            corroboration_boost = 1.1  # Even some agreement is better than none
        
        # Final confidence: weighted sum * agreement * corroboration boost
        final_confidence = min(1.0, total_weight * agreement * corroboration_boost)
        
        fused_note = {
            'time': video_note.get('time', video_note.get('timestamp', audio_note.get('time', 0))),
            'string': video_note.get('string', audio_note.get('string')),
            'fret': video_note.get('fret', audio_note.get('fret')),
            'pitch': audio_note['pitch'],
            'confidence': final_confidence,
            'source': 'fused',
            'audio_confidence': audio_conf,
            'video_confidence': video_conf,
            'agreement': agreement,
            'corroboration_boost': corroboration_boost
        }
        
        # Include additional info
        if 'duration' in audio_note:
            fused_note['duration'] = audio_note['duration']
        
        if 'finger' in video_note:
            fused_note['finger'] = video_note['finger']
        
        if video_note.get('strumming'):
            fused_note['strumming'] = True
        
        return fused_note
    
    def _resolve_octave_error(self,
                             audio_note: Dict,
                             video_note: Dict,
                             audio_conf: float,
                             video_conf: float) -> Dict:
        """Resolve octave error by trusting video position"""
        note = video_note.copy()
        note['time'] = audio_note.get('time', video_note.get('time', video_note.get('timestamp', 0)))
        note['confidence'] = (video_conf * self.video_weight * 1.2)  # Boost for catching error
        note['source'] = 'octave_corrected'
        note['correction'] = 'octave_error_fixed'
        
        if 'duration' in audio_note:
            note['duration'] = audio_note['duration']
        
        return note
    
    def _resolve_position_conflict(self,
                                  audio_note: Dict,
                                  video_note: Dict,
                                  audio_conf: float,
                                  video_conf: float) -> Dict:
        """Resolve position conflict (same note, different fingering)"""
        # Same pitch, trust video for exact position
        note = video_note.copy()
        note['time'] = audio_note.get('time', video_note.get('time', video_note.get('timestamp', 0)))
        note['confidence'] = (audio_conf * self.audio_weight + video_conf * self.video_weight)
        note['pitch'] = audio_note['pitch']
        note['source'] = 'position_corrected'
        note['alternate_fingering'] = True
        
        if 'duration' in audio_note:
            note['duration'] = audio_note['duration']
        
        return note
    
    def _weighted_fusion(self,
                        audio_note: Dict,
                        video_note: Dict,
                        audio_conf: float,
                        video_conf: float) -> Dict:
        """Fuse conflicting predictions using weighted voting"""
        # Normalize weights
        total_conf = audio_conf * self.audio_weight + video_conf * self.video_weight
        audio_norm = (audio_conf * self.audio_weight) / total_conf
        video_norm = (video_conf * self.video_weight) / total_conf
        
        # Decide which prediction to use based on normalized confidence
        if video_norm > 0.6:  # Video has strong majority
            note = video_note.copy()
            note['source'] = 'video_weighted'
        else:  # Audio wins or close call
            note = audio_note.copy()
            note['source'] = 'audio_weighted'
            # But add video position as alternative
            note['video_position'] = {
                'string': video_note.get('string'),
                'fret': video_note.get('fret')
            }
        
        note['confidence'] = total_conf * 0.8  # Penalty for disagreement
        note['audio_confidence'] = audio_conf
        note['video_confidence'] = video_conf
        note['conflict_resolved'] = True
        
        return note
