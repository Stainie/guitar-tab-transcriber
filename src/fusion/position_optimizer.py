"""
Advanced position selection for playability - Phase 3.4
"""
from typing import List, Dict, Optional
import numpy as np


class PositionOptimizer:
    """Optimize note positions for playability"""
    
    def __init__(self, profile):
        self.profile = profile
        self.max_fret_stretch = 4  # Maximum comfortable fret span
        self.max_string_jump = 3   # Maximum comfortable string jump
    
    def get_positions_for_pitch(self, pitch: int) -> List[Dict]:
        """Get all possible positions that produce a given pitch"""
        return [{'string': position.string, 'fret': position.fret} for position in self.profile.positions(pitch)]
    
    def optimize_positions(self, notes: List[Dict]) -> List[Dict]:
        """
        Optimize note positions for natural playability
        
        This performs several optimizations:
        1. Check if video-confirmed positions should override audio
        2. Minimize hand position jumps
        3. Prefer open position (frets 0-7) for beginner content
        4. Fix likely octave errors
        
        Args:
            notes: List of fused notes
            
        Returns:
            Notes with optimized positions
        """
        if not notes:
            return notes
        
        # First pass: detect if we're likely in open position (most common for tutorials)
        average_fret = np.mean([n.get('fret', 0) for n in notes])
        likely_open_position = average_fret < 5
        
        # Second pass: check for octave errors
        # If most notes are on strings 0-1 but frequencies suggest higher strings...
        notes = self._correct_octave_errors(notes)
        
        # Third pass: optimize transitions
        optimized = []
        last_position = None
        
        for note in notes:
            # If note has high confidence and video confirmation, keep it
            source = note.get('source', '')
            confidence = note.get('confidence', 0)
            
            if source in ['fused', 'video_only'] and confidence > 0.7:
                optimized.append(note)
                last_position = {'string': note.get('string'), 'fret': note.get('fret')}
                continue
            
            # Otherwise, optimize position
            optimized_note = self._optimize_single_position(note, last_position, likely_open_position)
            optimized.append(optimized_note)
            last_position = {'string': optimized_note.get('string'), 'fret': optimized_note.get('fret')}
        
        return optimized
    
    def _correct_octave_errors(self, notes: List[Dict]) -> List[Dict]:
        """
        Detect and correct likely octave errors in note positions
        
        Common issue: CREPE detects harmonics, resulting in all notes
        being mapped to low strings with high frets instead of higher
        strings with low frets.
        """
        if not notes:
            return notes
        
        # Analyze current mapping
        low_string_count = 0
        high_fret_count = 0
        
        for note in notes:
            if note.get('string', 0) <= 1:
                low_string_count += 1
            if note.get('fret', 0) >= 5:
                high_fret_count += 1
        
        # Check if we have suspicious pattern: mostly low strings, many high frets
        low_string_ratio = low_string_count / len(notes) if notes else 0
        high_fret_ratio = high_fret_count / len(notes) if notes else 0
        
        # If > 70% on strings 0-1 AND > 50% with frets >= 5, likely octave error
        if low_string_ratio > 0.7 and high_fret_ratio > 0.5:
            corrected_notes = []
            for note in notes:
                corrected = self._try_octave_correction(note)
                corrected_notes.append(corrected)
            
            return corrected_notes
        
        return notes
    
    def _try_octave_correction(self, note: Dict) -> Dict:
        """
        Try to find a better position for a note that may have octave error
        """
        string = note.get('string', 0)
        fret = note.get('fret', 0)
        
        # Only try to correct notes on low strings with high frets
        if string > 1 or fret < 3:
            return note
        
        # Find all positions that sound the same
        alternatives = self.get_positions_for_pitch(self.profile.pitch_at(string, fret))
        
        # Prefer positions on higher strings with lower frets
        best_alternative = None
        best_score = float('inf')
        
        for alt in alternatives:
            alt_string = alt['string']
            alt_fret = alt['fret']
            
            # Skip the current position
            if alt_string == string and alt_fret == fret:
                continue
            
            # Score: prefer high strings and low frets (0-3)
            score = alt_fret * 2 + (self.profile.strings - 1 - alt_string) * 3
            
            if alt_fret <= 3 and alt_string >= self.profile.strings // 2:
                # Ideal: high string, low fret
                score -= 10
            
            if score < best_score:
                best_score = score
                best_alternative = alt
        
        # If we found a better position, use it
        if best_alternative and best_alternative['fret'] < fret:
            corrected = note.copy()
            corrected['string'] = best_alternative['string']
            corrected['fret'] = best_alternative['fret']
            corrected['octave_corrected'] = True
            corrected['original_string'] = string
            corrected['original_fret'] = fret
            return corrected
        
        return note
    
    def _optimize_single_position(self, note: Dict, last_position: Optional[Dict], 
                                   prefer_open: bool = True) -> Dict:
        """Optimize a single note's position"""
        current_string = note.get('string')
        current_fret = note.get('fret')
        
        # If we have video position as alternative, consider it
        if 'video_position' in note:
            video_pos = note['video_position']
            
            # Calculate playability score for both positions
            if last_position:
                current_score = self._playability_score(
                    current_string, current_fret,
                    last_position['string'], last_position['fret']
                )
                
                video_score = self._playability_score(
                    video_pos.get('string', current_string), 
                    video_pos.get('fret', current_fret),
                    last_position['string'], last_position['fret']
                )
                
                # If video position is more playable, use it
                if video_score > current_score * 1.2:
                    note = note.copy()
                    note['string'] = video_pos['string']
                    note['fret'] = video_pos['fret']
                    note['source'] = 'position_from_video'
                    note['position_optimized'] = True
                    return note
        
        # If in open position mode and note is on low string with high fret,
        # try to find alternative position
        if 'pitch' in note and prefer_open and current_string <= 1 and current_fret >= 5:
            alternatives = self.get_positions_for_pitch(note['pitch'])
            
            best_alt = None
            best_alt_score = float('inf')
            
            for alt in alternatives:
                # Prefer higher strings with lower frets
                if alt['string'] > current_string and alt['fret'] < current_fret:
                    score = alt['fret'] + (self.profile.strings - 1 - alt['string']) * 2
                    if score < best_alt_score:
                        best_alt_score = score
                        best_alt = alt
            
            if best_alt:
                note = note.copy()
                note['string'] = best_alt['string']
                note['fret'] = best_alt['fret']
                note['position_optimized'] = True
        
        return note
    
    def _playability_score(self, string1: int, fret1: int, string2: int, fret2: int) -> float:
        """
        Score playability of transitioning from one position to another
        Higher score = more playable
        """
        score = 100.0
        
        # Penalize large fret jumps
        fret_jump = abs(fret1 - fret2)
        if fret_jump > self.max_fret_stretch:
            score -= (fret_jump - self.max_fret_stretch) * 10
        
        # Penalize large string jumps
        string_jump = abs(string1 - string2)
        if string_jump > self.max_string_jump:
            score -= (string_jump - self.max_string_jump) * 5
        
        # Prefer staying in same position area
        if fret_jump <= 2 and string_jump <= 1:
            score += 20
        
        # Prefer open position
        if fret1 <= 3 and fret2 <= 3:
            score += 15
        
        return max(0, score)
