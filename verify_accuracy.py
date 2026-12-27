#!/usr/bin/env python3
"""
Accuracy verification script for guitar tab transcription

This script compares transcription output against ground truth to measure accuracy.
Ground truth can be provided as:
- A tab file (.txt)
- A JSON file with notes
- Manual note input

Usage:
    python verify_accuracy.py <transcription_result.json> <ground_truth.json>
    python verify_accuracy.py <transcription_result.json> --interactive
"""
import sys
import json
from pathlib import Path
from typing import List, Dict, Tuple
import argparse


class AccuracyVerifier:
    """Compare transcription output against ground truth"""
    
    def __init__(self, time_tolerance: float = 0.25, fret_tolerance: int = 0):
        """
        Args:
            time_tolerance: Maximum time difference (seconds) for note matching
            fret_tolerance: Maximum fret difference for a "close" match
        """
        self.time_tolerance = time_tolerance
        self.fret_tolerance = fret_tolerance
    
    def verify(self, 
               transcribed_notes: List[Dict], 
               ground_truth_notes: List[Dict]) -> Dict:
        """
        Compare transcribed notes against ground truth
        
        Returns:
            Dictionary with accuracy metrics
        """
        if not transcribed_notes or not ground_truth_notes:
            return {
                'error': 'Empty note lists',
                'transcribed_count': len(transcribed_notes) if transcribed_notes else 0,
                'ground_truth_count': len(ground_truth_notes) if ground_truth_notes else 0
            }
        
        # Find matches
        matches, close_matches, missed, extra = self._match_notes(
            transcribed_notes, ground_truth_notes
        )
        
        # Calculate metrics
        total_gt = len(ground_truth_notes)
        total_trans = len(transcribed_notes)
        
        # Precision: How many transcribed notes are correct?
        precision = (len(matches) + 0.5 * len(close_matches)) / total_trans if total_trans > 0 else 0
        
        # Recall: How many ground truth notes were found?
        recall = (len(matches) + 0.5 * len(close_matches)) / total_gt if total_gt > 0 else 0
        
        # F1 score
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # String accuracy (correct string identification)
        string_correct = sum(1 for m in matches if m['string_match'])
        string_accuracy = string_correct / len(matches) if matches else 0
        
        # Fret accuracy (correct fret identification)
        fret_correct = sum(1 for m in matches if m['fret_match'])
        fret_accuracy = fret_correct / len(matches) if matches else 0
        
        return {
            'total_transcribed': total_trans,
            'total_ground_truth': total_gt,
            'exact_matches': len(matches),
            'close_matches': len(close_matches),
            'missed_notes': len(missed),
            'extra_notes': len(extra),
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'string_accuracy': string_accuracy,
            'fret_accuracy': fret_accuracy,
            'details': {
                'matches': matches[:10],  # First 10 for inspection
                'close_matches': close_matches[:10],
                'missed': missed[:10],
                'extra': extra[:10]
            }
        }
    
    def _match_notes(self, transcribed: List[Dict], ground_truth: List[Dict]) -> Tuple:
        """
        Match transcribed notes to ground truth notes
        
        Returns:
            Tuple of (exact_matches, close_matches, missed, extra)
        """
        matches = []
        close_matches = []
        used_trans = set()
        used_gt = set()
        
        # Sort both by time
        trans_sorted = sorted(enumerate(transcribed), key=lambda x: x[1].get('time', 0))
        gt_sorted = sorted(enumerate(ground_truth), key=lambda x: x[1].get('time', 0))
        
        # First pass: Find exact matches
        for gt_idx, gt_note in gt_sorted:
            gt_time = gt_note.get('time', 0)
            gt_string = gt_note.get('string')
            gt_fret = gt_note.get('fret')
            
            best_match = None
            best_time_diff = float('inf')
            
            for t_idx, t_note in trans_sorted:
                if t_idx in used_trans:
                    continue
                
                t_time = t_note.get('time', 0)
                time_diff = abs(t_time - gt_time)
                
                if time_diff > self.time_tolerance:
                    # Skip if too far in time
                    if t_time > gt_time + self.time_tolerance:
                        break  # Since sorted, no point checking further
                    continue
                
                t_string = t_note.get('string')
                t_fret = t_note.get('fret')
                
                string_match = t_string == gt_string
                fret_match = t_fret == gt_fret
                
                if string_match and fret_match and time_diff < best_time_diff:
                    best_match = {
                        'trans_idx': t_idx,
                        'gt_idx': gt_idx,
                        'trans_note': t_note,
                        'gt_note': gt_note,
                        'time_diff': time_diff,
                        'string_match': True,
                        'fret_match': True
                    }
                    best_time_diff = time_diff
            
            if best_match:
                matches.append(best_match)
                used_trans.add(best_match['trans_idx'])
                used_gt.add(gt_idx)
        
        # Second pass: Find close matches (same time, different position)
        for gt_idx, gt_note in gt_sorted:
            if gt_idx in used_gt:
                continue
            
            gt_time = gt_note.get('time', 0)
            gt_string = gt_note.get('string')
            gt_fret = gt_note.get('fret')
            
            for t_idx, t_note in trans_sorted:
                if t_idx in used_trans:
                    continue
                
                t_time = t_note.get('time', 0)
                time_diff = abs(t_time - gt_time)
                
                if time_diff <= self.time_tolerance:
                    t_string = t_note.get('string')
                    t_fret = t_note.get('fret')
                    
                    # Close match: same time, similar position
                    string_diff = abs(t_string - gt_string) if t_string is not None and gt_string is not None else 99
                    fret_diff = abs(t_fret - gt_fret) if t_fret is not None and gt_fret is not None else 99
                    
                    # Accept if within tolerance
                    if string_diff <= 1 and fret_diff <= self.fret_tolerance + 2:
                        close_matches.append({
                            'trans_idx': t_idx,
                            'gt_idx': gt_idx,
                            'trans_note': t_note,
                            'gt_note': gt_note,
                            'time_diff': time_diff,
                            'string_diff': string_diff,
                            'fret_diff': fret_diff
                        })
                        used_trans.add(t_idx)
                        used_gt.add(gt_idx)
                        break
        
        # Collect missed and extra notes
        missed = [gt_sorted[i][1] for i, _ in enumerate(gt_sorted) if gt_sorted[i][0] not in used_gt]
        extra = [trans_sorted[i][1] for i, _ in enumerate(trans_sorted) if trans_sorted[i][0] not in used_trans]
        
        return matches, close_matches, missed, extra


def load_notes_from_json(filepath: str) -> List[Dict]:
    """Load notes from a JSON file"""
    with open(filepath) as f:
        data = json.load(f)
    
    # This script looks for 'time', which a note file doesn't have: it would call every note right
    if isinstance(data, dict) and data.get('format') == 'guitar-tab-notes':
        sys.exit(f"{filepath}: this script can't compare note files (docs/note-format.md). "
                 "The benchmark that will is mission 2, accuracy-benchmark.")
    
    # Handle different JSON formats
    if 'sample_notes' in data:
        return data['sample_notes']
    elif 'fused_notes' in data:
        return data['fused_notes']
    elif 'notes' in data:
        return data['notes']
    elif isinstance(data, list):
        return data
    else:
        raise ValueError(f"Cannot find notes in JSON file: {filepath}")


def parse_tab_to_notes(tab_content: str) -> List[Dict]:
    """Parse a tab file to extract notes with timing"""
    notes = []
    lines = tab_content.strip().split('\n')
    
    # Find tab lines (e.g., "e|---0---|")
    tab_lines = []
    string_names = ['e', 'B', 'G', 'D', 'A', 'E']
    
    for line in lines:
        for i, name in enumerate(string_names):
            if line.strip().startswith(f'{name}|'):
                tab_lines.append((5 - i, line))  # Reverse order (E=0, e=5)
                break
    
    if not tab_lines:
        return notes
    
    # Parse each position
    # Assume each character position is ~0.1 seconds (rough estimate)
    time_per_char = 0.1
    
    for string_idx, line in tab_lines:
        # Find the tab content after the string name and pipe
        pipe_idx = line.find('|')
        if pipe_idx < 0:
            continue
        
        content = line[pipe_idx + 1:]
        
        i = 0
        while i < len(content):
            char = content[i]
            
            if char.isdigit():
                # Could be multi-digit fret number
                fret_str = char
                while i + 1 < len(content) and content[i + 1].isdigit():
                    i += 1
                    fret_str += content[i]
                
                fret = int(fret_str)
                time = i * time_per_char
                
                notes.append({
                    'time': time,
                    'string': string_idx,
                    'fret': fret
                })
            
            i += 1
    
    return notes


def create_ground_truth_interactive() -> List[Dict]:
    """Interactively create ground truth notes"""
    print("\n" + "=" * 60)
    print("INTERACTIVE GROUND TRUTH BUILDER")
    print("=" * 60)
    print("\nEnter notes in format: time string fret")
    print("Example: 0.5 0 3  (= 0.5 seconds, string 0 (Low E), fret 3)")
    print("Or use tab format: X-Y  (string X, fret Y)")
    print("Type 'done' when finished, 'list' to see entered notes")
    print("=" * 60)
    
    notes = []
    
    while True:
        user_input = input("\nNote> ").strip()
        
        if user_input.lower() == 'done':
            break
        elif user_input.lower() == 'list':
            print(f"\nEntered {len(notes)} notes:")
            for i, n in enumerate(notes):
                print(f"  {i+1}. t={n['time']:.2f}s, string={n['string']}, fret={n['fret']}")
            continue
        elif user_input.lower() == 'clear':
            notes = []
            print("Cleared all notes.")
            continue
        
        try:
            parts = user_input.split()
            if len(parts) == 3:
                time, string, fret = float(parts[0]), int(parts[1]), int(parts[2])
            elif '-' in user_input:
                # X-Y format without time
                string, fret = map(int, user_input.split('-'))
                time = len(notes) * 0.5  # Auto-increment time
            else:
                print("Invalid format. Use: time string fret OR string-fret")
                continue
            
            notes.append({
                'time': time,
                'string': string,
                'fret': fret
            })
            print(f"Added: t={time:.2f}s, string={string}, fret={fret}")
            
        except ValueError as e:
            print(f"Error parsing input: {e}")
    
    return notes


def print_report(results: Dict):
    """Print a formatted accuracy report"""
    print("\n" + "=" * 70)
    print("ACCURACY REPORT")
    print("=" * 70)
    
    if 'error' in results:
        print(f"\nError: {results['error']}")
        return
    
    print(f"\n{'Metric':<25} {'Value':>10}")
    print("-" * 40)
    print(f"{'Transcribed notes':<25} {results['total_transcribed']:>10}")
    print(f"{'Ground truth notes':<25} {results['total_ground_truth']:>10}")
    print(f"{'Exact matches':<25} {results['exact_matches']:>10}")
    print(f"{'Close matches':<25} {results['close_matches']:>10}")
    print(f"{'Missed notes':<25} {results['missed_notes']:>10}")
    print(f"{'Extra notes':<25} {results['extra_notes']:>10}")
    
    print(f"\n{'Precision':<25} {results['precision']*100:>9.1f}%")
    print(f"{'Recall':<25} {results['recall']*100:>9.1f}%")
    print(f"{'F1 Score':<25} {results['f1_score']*100:>9.1f}%")
    print(f"{'String accuracy':<25} {results['string_accuracy']*100:>9.1f}%")
    print(f"{'Fret accuracy':<25} {results['fret_accuracy']*100:>9.1f}%")
    
    # Show some details
    if results['details'].get('missed'):
        print("\nMissed notes (first 5):")
        for note in results['details']['missed'][:5]:
            print(f"  t={note.get('time', 0):.2f}s, S{note.get('string')}F{note.get('fret')}")
    
    if results['details'].get('extra'):
        print("\nExtra notes (first 5):")
        for note in results['details']['extra'][:5]:
            print(f"  t={note.get('time', 0):.2f}s, S{note.get('string')}F{note.get('fret')}")
    
    print("\n" + "=" * 70)
    
    # Overall assessment
    f1 = results['f1_score']
    if f1 >= 0.8:
        print("Assessment: EXCELLENT - Transcription is highly accurate")
    elif f1 >= 0.6:
        print("Assessment: GOOD - Most notes captured correctly")
    elif f1 >= 0.4:
        print("Assessment: FAIR - Some notes correct, needs improvement")
    else:
        print("Assessment: POOR - Significant transcription errors")
    
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description='Verify transcription accuracy')
    parser.add_argument('transcription', help='Path to transcription result JSON')
    parser.add_argument('ground_truth', nargs='?', help='Path to ground truth (JSON or tab)')
    parser.add_argument('--interactive', '-i', action='store_true',
                        help='Interactively enter ground truth')
    parser.add_argument('--time-tolerance', '-t', type=float, default=0.25,
                        help='Time tolerance for matching (seconds)')
    parser.add_argument('--fret-tolerance', '-f', type=int, default=0,
                        help='Fret tolerance for close matches')
    
    args = parser.parse_args()
    
    # Load transcription
    print(f"Loading transcription from: {args.transcription}")
    transcribed = load_notes_from_json(args.transcription)
    print(f"  Loaded {len(transcribed)} transcribed notes")
    
    # Get ground truth
    if args.interactive:
        ground_truth = create_ground_truth_interactive()
    elif args.ground_truth:
        gt_path = Path(args.ground_truth)
        if gt_path.suffix == '.json':
            ground_truth = load_notes_from_json(args.ground_truth)
        elif gt_path.suffix == '.txt':
            with open(gt_path) as f:
                tab_content = f.read()
            ground_truth = parse_tab_to_notes(tab_content)
        else:
            print(f"Error: Unsupported ground truth format: {gt_path.suffix}")
            sys.exit(1)
        print(f"  Loaded {len(ground_truth)} ground truth notes")
    else:
        print("Error: Provide ground truth file or use --interactive")
        sys.exit(1)
    
    # Verify
    verifier = AccuracyVerifier(
        time_tolerance=args.time_tolerance,
        fret_tolerance=args.fret_tolerance
    )
    
    results = verifier.verify(transcribed, ground_truth)
    
    # Print report
    print_report(results)
    
    # Save results
    output_path = Path(args.transcription).stem + '_accuracy.json'
    with open(output_path, 'w') as f:
        # Make results JSON serializable
        json_results = {k: v for k, v in results.items() if k != 'details'}
        json.dump(json_results, f, indent=2)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
