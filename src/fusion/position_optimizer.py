"""
Advanced position selection for playability - Phase 3.4
"""
from typing import List, Dict, Optional, Tuple
import numpy as np
from config.guitar_config import STANDARD_TUNING, NUM_STRINGS


class PositionOptimizer:
    """Optimize note positions for playability"""
    
    def __init__(self):
        self.max_fret_stretch = 4  # Maximum comfortable fret span
        self.max_string_jump = 3   # Maximum comfortable string jump
        
        # Build frequency reference
        self._build_frequency_map()
    
    def _build_frequency_map(self):
        """Build mapping from string/fret to frequency"""
        note_offsets = {
            'C': -9, 'C#': -8, 'D': -7, 'D#': -6,
            'E': -5, 'F': -4, 'F#': -3, 'G': -2,
            'G#': -1, 'A': 0, 'A#': 1, 'B': 2
        }
        a4_freq = 440.0
        
        self.string_open_freqs = []
        for note, octave in STANDARD_TUNING:
            semitones = note_offsets[note] + (octave - 4) * 12
            freq = a4_freq * (2 ** (semitones / 12))
            self.string_open_freqs.append(freq)
    
    def get_frequency_for_position(self, string: int, fret: int) -> float:
        """Get expected frequency for a string/fret position"""
        if string >= len(self.string_open_freqs):
            return 0
        return self.string_open_freqs[string] * (2 ** (fret / 12))
    
    def get_positions_for_frequency(self, frequency: float, tolerance_cents: float = 50) -> List[Dict]:
        """Get all possible positions that produce a given frequency"""
        positions = []
        
        for string in range(NUM_STRINGS):
            open_freq = self.string_open_freqs[string]
            
            # Calculate what fret would produce this frequency
            if open_freq <= 0 or frequency <= 0:
                continue
            
            ratio = frequency / open_freq
            if ratio <= 0:
                continue
                
            fret = 12 * np.log2(ratio)
            
            # Round to nearest fret and check if it's close enough
            rounded_fret = round(fret)
            
            if 0 <= rounded_fret <= 22:
                actual_freq = open_freq * (2 ** (rounded_fret / 12))
                cents_diff = abs(1200 * np.log2(frequency / actual_freq))
                
                if cents_diff <= tolerance_cents:
                    positions.append({
                        'string': string,
                        'fret': rounded_fret,
                        'frequency': actual_freq,
                        'cents_error': cents_diff
                    })
        
        return positions
    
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
        string_counts = {i: 0 for i in range(6)}
        high_fret_count = 0
        
        for note in notes:
            string_counts[note.get('string', 0)] += 1
            if note.get('fret', 0) >= 5:
                high_fret_count += 1
        
        # Check if we have suspicious pattern: mostly low strings, many high frets
        low_string_ratio = (string_counts[0] + string_counts[1]) / len(notes) if notes else 0
        high_fret_ratio = high_fret_count / len(notes) if notes else 0
        
        # If > 70% on strings 0-1 AND > 50% with frets >= 5, likely octave error
        if low_string_ratio > 0.7 and high_fret_ratio > 0.5:
            print(f"[PositionOptimizer] Detected likely octave error pattern "
                  f"(low_string: {low_string_ratio:.1%}, high_fret: {high_fret_ratio:.1%})")
            print(f"[PositionOptimizer] Attempting octave correction...")
            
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
        frequency = note.get('frequency', 0)
        
        # Only try to correct notes on low strings with high frets
        if string > 1 or fret < 3:
            return note
        
        # Get frequency and find alternative positions
        current_freq = self.get_frequency_for_position(string, fret)
        
        # Try the frequency one octave up (which might be the correct interpretation)
        target_freq = current_freq  # The current position's frequency is correct
        
        # Find all positions that produce this frequency
        alternatives = self.get_positions_for_frequency(target_freq)
        
        # Prefer positions on higher strings with lower frets
        best_alternative = None
        best_score = float('inf')
        
        for alt in alternatives:
            alt_string = alt['string']
            alt_fret = alt['fret']
            
            # Skip the current position
            if alt_string == string and alt_fret == fret:
                continue
            
            # Score: prefer high strings (4, 5) and low frets (0-3)
            score = alt_fret * 2 + (5 - alt_string) * 3
            
            if alt_fret <= 3 and alt_string >= 3:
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
        frequency = note.get('frequency', 0)
        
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
                    note['position_optimized'] = True
                    return note
        
        # If in open position mode and note is on low string with high fret,
        # try to find alternative position
        if prefer_open and current_string <= 1 and current_fret >= 5:
            alternatives = self.get_positions_for_frequency(frequency)
            
            best_alt = None
            best_alt_score = float('inf')
            
            for alt in alternatives:
                # Prefer higher strings with lower frets
                if alt['string'] > current_string and alt['fret'] < current_fret:
                    score = alt['fret'] + (5 - alt['string']) * 2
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
    
    def group_into_chords(self, notes: List[Dict], time_window: float = 0.05) -> List[Dict]:
        """
        Group notes that occur simultaneously into chords
        
        Args:
            notes: List of notes
            time_window: Time window for grouping (seconds)
            
        Returns:
            List of note events (single notes or chords)
        """
        if not notes:
            return []
        
        # Sort by time
        sorted_notes = sorted(notes, key=lambda n: n.get('time', 0))
        
        grouped_events = []
        current_group = [sorted_notes[0]]
        current_time = sorted_notes[0].get('time', 0)
        
        for note in sorted_notes[1:]:
            note_time = note.get('time', 0)
            
            # If within time window, add to current group
            if abs(note_time - current_time) < time_window:
                current_group.append(note)
            else:
                # Finalize current group
                if len(current_group) > 1:
                    # It's a chord
                    grouped_events.append({
                        'type': 'chord',
                        'notes': current_group,
                        'time': current_time,
                        'num_notes': len(current_group)
                    })
                else:
                    # Single note
                    grouped_events.append({
                        'type': 'note',
                        'note': current_group[0],
                        'time': current_time
                    })
                
                # Start new group
                current_group = [note]
                current_time = note_time
        
        # Don't forget last group
        if len(current_group) > 1:
            grouped_events.append({
                'type': 'chord',
                'notes': current_group,
                'time': current_time,
                'num_notes': len(current_group)
            })
        elif current_group:
            grouped_events.append({
                'type': 'note',
                'note': current_group[0],
                'time': current_time
            })
        
        return grouped_events