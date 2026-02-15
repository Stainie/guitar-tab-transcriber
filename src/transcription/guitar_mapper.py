"""
Map detected pitches to guitar strings and frets
"""
import numpy as np
from config.guitar_config import STANDARD_TUNING, NUM_FRETS, PITCH_TOLERANCE, FRET_PENALTY_WEIGHT


class GuitarMapper:
    """Map pitches to guitar strings and fret positions"""
    
    def __init__(self, tuning=None, prefer_open_position=True):
        """
        Args:
            tuning: Guitar tuning (defaults to standard tuning)
            prefer_open_position: Whether to prefer lower fret positions (typical for beginners/tutorials)
        """
        self.tuning = tuning or STANDARD_TUNING
        self.prefer_open_position = prefer_open_position
        self._build_fretboard()
        self.last_position = None
        self.position_history = []  # Track multiple recent positions for pattern detection
        
        # Physical constraints
        self.max_comfortable_fret = 12  # Most playing is below fret 12
        self.typical_fret_range = (0, 7)  # Open position range
        self.max_fret_stretch = 4  # Maximum comfortable fret span in one position
    
    def _build_fretboard(self):
        """Build a mapping of all possible notes on the fretboard"""
        self.fretboard = []
        self.freq_to_positions = {}  # Quick lookup: rounded freq -> list of positions
        
        for string_idx, (note, octave) in enumerate(self.tuning):
            string_notes = []
            base_freq = self._note_to_freq(note, octave)
            
            for fret in range(NUM_FRETS + 1):
                freq = base_freq * (2 ** (fret / 12))
                position = {
                    'string': string_idx,
                    'fret': fret,
                    'frequency': freq
                }
                string_notes.append(position)
                
                # Build frequency lookup (rounded to nearest Hz)
                rounded_freq = round(freq)
                if rounded_freq not in self.freq_to_positions:
                    self.freq_to_positions[rounded_freq] = []
                self.freq_to_positions[rounded_freq].append(position)
            
            self.fretboard.append(string_notes)
        
        # Calculate open string frequencies for octave detection
        self.open_string_freqs = [self.fretboard[i][0]['frequency'] for i in range(6)]
    
    def _note_to_freq(self, note: str, octave: int) -> float:
        """Convert note name and octave to frequency"""
        note_offsets = {
            'C': -9, 'C#': -8, 'D': -7, 'D#': -6,
            'E': -5, 'F': -4, 'F#': -3, 'G': -2,
            'G#': -1, 'A': 0, 'A#': 1, 'B': 2
        }
        a4_freq = 440.0
        semitones_from_a4 = note_offsets[note] + (octave - 4) * 12
        return a4_freq * (2 ** (semitones_from_a4 / 12))
    
    def _calculate_position_score(self, note_info, frequency, octave_shift=0):
        """
        Score a position based on multiple factors
        Lower score is better
        
        Args:
            note_info: Position info dict
            frequency: Detected frequency
            octave_shift: 0, -1, or +1 for octave correction
        """
        target_freq = note_info['frequency']
        
        # Apply octave shift penalty if we're correcting octave
        octave_penalty = abs(octave_shift) * 15  # Penalty for octave correction
        
        # Frequency accuracy (in cents)
        if target_freq <= 0:
            return float('inf')
        
        cents_diff = abs(1200 * np.log2(frequency / target_freq))
        
        if cents_diff > PITCH_TOLERANCE:
            return float('inf')
        
        # Start with frequency error
        score = cents_diff + octave_penalty
        
        string_idx = note_info['string']
        fret = note_info['fret']
        
        # === FRET PREFERENCE ===
        # Strongly prefer open position (frets 0-7)
        if self.prefer_open_position:
            if fret <= 3:
                fret_score = 0
            elif fret <= 7:
                fret_score = (fret - 3) * 2
            elif fret <= 12:
                fret_score = 8 + (fret - 7) * 5
            else:
                fret_score = 33 + (fret - 12) * 10  # Heavy penalty above fret 12
        else:
            fret_score = fret * FRET_PENALTY_WEIGHT
        
        score += fret_score
        
        # === STRING PREFERENCE ===
        # For most guitar playing:
        # - Low notes should be on low strings (0, 1, 2)
        # - High notes should be on high strings (3, 4, 5)
        # The key insight: prefer the string where the fret is LOWEST
        
        # Calculate what fret this note would be on each string
        # The string with the lowest fret is usually the best choice
        # (unless that fret is negative/impossible)
        
        # This is already handled by fret preference above, but add string naturalness
        expected_string = self._get_natural_string_for_freq(frequency)
        string_distance = abs(string_idx - expected_string)
        score += string_distance * 3
        
        # === POSITION CONTINUITY ===
        if self.last_position:
            # Encourage staying in the same position
            last_string = self.last_position['string']
            last_fret = self.last_position['fret']
            
            string_jump = abs(string_idx - last_string)
            fret_jump = abs(fret - last_fret)
            
            # Penalize large jumps
            if string_jump > 2:
                score += (string_jump - 2) * 5
            if fret_jump > self.max_fret_stretch:
                score += (fret_jump - self.max_fret_stretch) * 3
        
        return score
    
    def _get_natural_string_for_freq(self, frequency):
        """Get the most natural string for a given frequency"""
        # Based on frequency ranges:
        # String 0 (E2): 82-164 Hz
        # String 1 (A2): 110-220 Hz  
        # String 2 (D3): 147-294 Hz
        # String 3 (G3): 196-392 Hz
        # String 4 (B3): 247-494 Hz
        # String 5 (E4): 330-660 Hz
        
        if frequency < 100:
            return 0  # Low E
        elif frequency < 140:
            return 1  # A
        elif frequency < 190:
            return 2  # D
        elif frequency < 260:
            return 3  # G
        elif frequency < 380:
            return 4  # B
        else:
            return 5  # High E
    
    def _find_best_position(self, frequency: float):
        """Find the best string/fret combination for a frequency"""
        best_match = None
        best_score = float('inf')
        
        # Check if frequency is suspiciously high (potential octave error)
        # CREPE often detects harmonics instead of fundamentals
        # Guitar fundamental range is ~82 Hz to ~1320 Hz
        # But most common playing is 82-700 Hz
        
        # Generate octave candidates with weights
        octave_candidates = []
        
        if frequency > 0:
            # Original frequency
            octave_candidates.append((frequency, 0))  # (freq, octave_shift)
            
            # Octave down - prefer this if frequency is high
            if frequency > 160:  # Above A2
                octave_candidates.append((frequency / 2, -1))
            
            # Two octaves down for very high frequencies (likely harmonics)
            if frequency > 500:
                octave_candidates.append((frequency / 4, -2))
            
            # Octave up - only if frequency is very low (rare)
            if frequency < 100:
                octave_candidates.append((frequency * 2, 1))
        
        for test_freq, octave_shift in octave_candidates:
            # Skip frequencies outside guitar range
            if test_freq < 75 or test_freq > 1400:
                continue
            
            for string_notes in self.fretboard:
                for note_info in string_notes:
                    score = self._calculate_position_score(note_info, test_freq, octave_shift)
                    
                    if score < best_score:
                        best_score = score
                        best_match = note_info.copy()
                        best_match['detected_freq'] = frequency
                        best_match['corrected_freq'] = test_freq
                        best_match['octave_shift'] = octave_shift
                        best_match['position_score'] = score
        
        # Update position tracking
        if best_match:
            self.last_position = best_match
            self.position_history.append(best_match)
            if len(self.position_history) > 10:
                self.position_history.pop(0)
        
        return best_match
    
    def map_to_guitar(self, frequencies, confidences, times, onset_times):
        """
        Map detected frequencies to guitar tab notation
        
        Args:
            frequencies: Array of detected frequencies
            confidences: Confidence values for each frequency
            times: Time stamps for each frequency
            onset_times: Detected note onset times
            
        Returns:
            List of note dictionaries with timing and position info
        """
        notes = []
        self.last_position = None  # Reset position tracking
        self.position_history = []
        
        # First pass: map all notes
        raw_notes = []
        
        for i, onset_time in enumerate(onset_times):
            # Find frequencies near this onset
            if i < len(onset_times) - 1:
                next_onset = onset_times[i + 1]
            else:
                next_onset = times[-1] if len(times) > 0 else onset_time + 1.0
            
            # Get frequencies in this time window
            mask = (times >= onset_time) & (times < next_onset)
            if not np.any(mask):
                continue
            
            window_freqs = frequencies[mask]
            window_confs = confidences[mask]
            window_times = times[mask]
            
            # Use median frequency (more robust than max confidence)
            if len(window_freqs) > 0:
                # Filter to high-confidence frames
                high_conf_mask = window_confs > 0.5
                if np.any(high_conf_mask):
                    filtered_freqs = window_freqs[high_conf_mask]
                    filtered_confs = window_confs[high_conf_mask]
                else:
                    filtered_freqs = window_freqs
                    filtered_confs = window_confs
                
                # Use median frequency for robustness
                freq = np.median(filtered_freqs)
                conf = np.mean(filtered_confs)
                
                # Map to guitar position
                position = self._find_best_position(freq)
                
                if position and position['fret'] <= NUM_FRETS:
                    note = {
                        'time': onset_time,
                        'duration': next_onset - onset_time,
                        'string': position['string'],
                        'fret': position['fret'],
                        'frequency': freq,
                        'corrected_freq': position.get('corrected_freq', freq),
                        'octave_shift': position.get('octave_shift', 0),
                        'confidence': conf,
                        'position_score': position.get('position_score', 0)
                    }
                    raw_notes.append(note)
        
        # Second pass: optimize positions for playability
        notes = self._optimize_positions(raw_notes)
        
        return notes
    
    def _optimize_positions(self, notes):
        """
        Optimize note positions for playability
        
        - Minimize large position jumps
        - Prefer consistent hand positions
        - Detect and preserve patterns
        """
        if len(notes) <= 1:
            return notes
        
        optimized = []
        
        # Track the current playing region
        current_region_fret = None  # The "anchor" fret for current position
        
        for i, note in enumerate(notes):
            # Check if this note requires a big jump from the current region
            if current_region_fret is not None:
                fret_jump = abs(note['fret'] - current_region_fret)
                
                # If big jump, see if there's an alternative position
                if fret_jump > self.max_fret_stretch:
                    # Try to find an alternative position on a different string
                    alt_position = self._find_alternative_position(
                        note['frequency'], 
                        current_region_fret
                    )
                    
                    if alt_position:
                        # Use alternative position if it's closer to current region
                        alt_jump = abs(alt_position['fret'] - current_region_fret)
                        if alt_jump < fret_jump:
                            note = note.copy()
                            note['string'] = alt_position['string']
                            note['fret'] = alt_position['fret']
                            note['corrected_freq'] = alt_position.get('corrected_freq', note['frequency'])
                            note['position_optimized'] = True
            
            optimized.append(note)
            
            # Update current region based on this note
            if note['fret'] <= 7:  # Open position
                current_region_fret = 0
            else:
                current_region_fret = note['fret']
        
        return optimized
    
    def _find_alternative_position(self, frequency, target_fret):
        """Find an alternative position near the target fret"""
        best_match = None
        best_score = float('inf')
        
        # Try octave variants
        for freq_mult, octave_shift in [(1, 0), (0.5, -1), (2, 1)]:
            test_freq = frequency * freq_mult
            
            if test_freq < 75 or test_freq > 1400:
                continue
            
            for string_notes in self.fretboard:
                for note_info in string_notes:
                    # Check if frequency matches
                    if note_info['frequency'] <= 0:
                        continue
                    
                    cents_diff = abs(1200 * np.log2(test_freq / note_info['frequency']))
                    if cents_diff > PITCH_TOLERANCE:
                        continue
                    
                    # Score based on proximity to target fret
                    fret_distance = abs(note_info['fret'] - target_fret)
                    score = fret_distance + abs(octave_shift) * 5
                    
                    if score < best_score:
                        best_score = score
                        best_match = note_info.copy()
                        best_match['corrected_freq'] = test_freq
                        best_match['octave_shift'] = octave_shift
        
        return best_match