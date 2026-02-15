#!/usr/bin/env python3
"""
Test script for Phase 3: Complete multimodal fusion pipeline
"""
import sys
from pathlib import Path
import json

from src.pipeline import TranscriptionPipeline


def test_multimodal_fusion(video_path: str, 
                           mode: str = 'multimodal',
                           fusion_mode: str = 'balanced',
                           save_debug: bool = True):
    """
    Test complete Phase 3 pipeline with all modes
    
    Args:
        video_path: Path to input video
        mode: 'audio', 'video', or 'multimodal'
        fusion_mode: 'strict', 'balanced', or 'permissive'
        save_debug: Whether to save debug visualizations
    """
    
    video_path = Path(video_path)
    
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        return
    
    print("=" * 80)
    print("PHASE 3: MULTIMODAL FUSION TEST")
    print("=" * 80)
    print(f"Input: {video_path}")
    print(f"Mode: {mode}")
    print(f"Fusion mode: {fusion_mode}")
    print(f"Debug output: {save_debug}")
    print("=" * 80)
    
    # Initialize pipeline
    pipeline = TranscriptionPipeline(
        mode=mode,
        audio_weight=0.4,
        video_weight=0.6,
        fusion_mode=fusion_mode
    )
    
    # Process
    result = pipeline.process(str(video_path), output_debug=save_debug)
    
    # Save outputs
    output_dir = Path("data/output")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    base_name = video_path.stem
    
    # Save tab
    tab_path = output_dir / f"{base_name}_{mode}_tab.txt"
    with open(tab_path, 'w') as f:
        f.write(result['tab'])
    
    print(f"\n{'='*80}")
    print("OUTPUT FILES")
    print(f"{'='*80}")
    print(f"Tab saved to: {tab_path}")
    
    # Save detailed results as JSON
    json_path = output_dir / f"{base_name}_{mode}_results.json"
    
    # Prepare JSON-serializable data
    json_data = {
        'input_file': str(video_path),
        'mode': mode,
        'fusion_mode': fusion_mode,
        'metadata': result['metadata'],
        'note_count': {
            'audio': len(result['audio_notes']) if result['audio_notes'] else 0,
            'video': len(result['video_notes']) if result['video_notes'] else 0,
            'fused': len(result['fused_notes']) if result['fused_notes'] else 0
        }
    }
    
    # Add sample notes for inspection
    if result['fused_notes']:
        json_data['sample_notes'] = [
            {
                'time': n.get('time', 0),
                'string': n.get('string'),
                'fret': n.get('fret'),
                'confidence': n.get('confidence'),
                'source': n.get('source'),
                'corroboration_boost': n.get('corroboration_boost'),
                'agreement': n.get('agreement')
            }
            for n in result['fused_notes'][:30]  # First 30 notes for better inspection
        ]
    
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    
    print(f"Results saved to: {json_path}")
    
    # Print summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    
    if mode == 'multimodal' and result['fused_notes']:
        fusion_stats = result['metadata'].get('fusion_stats', {})
        
        print(f"\nFusion mode: {fusion_mode}")
        print(f"\nNotes detected:")
        print(f"  Audio only: {json_data['note_count']['audio']}")
        print(f"  Video only: {json_data['note_count']['video']}")
        print(f"  After fusion: {json_data['note_count']['fused']}")
        
        # Calculate retention rate
        audio_count = json_data['note_count']['audio']
        fused_count = json_data['note_count']['fused']
        if audio_count > 0:
            retention = fused_count / audio_count * 100
            print(f"  Retention: {retention:.1f}% of audio notes retained")
        
        print(f"\nFusion quality:")
        avg_conf = fusion_stats.get('average_confidence', 0)
        print(f"  Average confidence: {avg_conf:.2f}")
        print(f"  Corrections made: {fusion_stats.get('corrections_made', 0)}")
        print(f"  Conflicts resolved: {fusion_stats.get('conflicts_resolved', 0)}")
        
        # Confidence assessment
        if avg_conf < 0.3:
            print(f"  ⚠ Low average confidence - consider using 'permissive' mode")
        elif avg_conf > 0.5:
            print(f"  ✓ Good confidence levels")
        
        print(f"\nNote sources:")
        for source, count in fusion_stats.get('source_distribution', {}).items():
            pct = count / fusion_stats.get('total_notes', 1) * 100
            print(f"  {source}: {count} ({pct:.1f}%)")
        
        # String distribution
        print(f"\nString distribution:")
        string_names = ['E (low)', 'A', 'D', 'G', 'B', 'e (high)']
        string_dist = fusion_stats.get('string_distribution', {})
        for s in range(6):
            count = string_dist.get(s, 0)
            pct = count / max(1, fused_count) * 100
            bar = '█' * int(pct / 5) + '░' * (20 - int(pct / 5))
            print(f"  {string_names[s]:>10}: {bar} {count} ({pct:.0f}%)")
        
        # Fret distribution
        print(f"\nFret distribution:")
        fret_dist = fusion_stats.get('fret_distribution', {})
        for fret_range, count in fret_dist.items():
            pct = count / max(1, fused_count) * 100
            print(f"  {fret_range}: {count} ({pct:.0f}%)")
        
        # Warnings about potential issues
        low_string_count = string_dist.get(0, 0) + string_dist.get(1, 0)
        low_string_pct = low_string_count / max(1, fused_count) * 100
        
        if low_string_pct > 60:
            print(f"\n⚠ WARNING: {low_string_pct:.0f}% of notes on lowest 2 strings!")
            print("  This might indicate octave detection issues.")
            print("  Check if the playing was actually on higher strings.")
        
        # Recommendations
        print(f"\nRecommendations:")
        if fused_count < 5:
            print("  - Very few notes detected. Try 'permissive' mode:")
            print(f"    python test_fusion_phase3.py {video_path} multimodal permissive")
        elif fused_count > audio_count:
            print("  - Good note capture across modalities")
        elif fusion_mode != 'permissive' and fused_count < audio_count * 0.5:
            print("  - Many notes filtered out. Try 'permissive' mode for more notes")
    
    print(f"\n{'='*80}")
    print("TEST COMPLETE!")
    print(f"{'='*80}")
    print("\nReview the outputs:")
    print(f"  1. Tab file: {tab_path}")
    print(f"  2. Results JSON: {json_path}")
    if save_debug:
        print(f"  3. Debug frames: data/debug/phase3_fusion/")
    
    print("\nNext steps:")
    print("  - Compare audio-only, video-only, and multimodal results")
    print("  - Check fusion statistics for accuracy insights")
    print("  - Review debug frames to verify detection quality")


def compare_modes(video_path: str):
    """Run all three modes and compare results"""
    
    video_path = Path(video_path)
    
    print("=" * 80)
    print("COMPARING ALL MODES")
    print("=" * 80)
    
    results = {}
    
    for mode in ['audio', 'video', 'multimodal']:
        print(f"\n{'='*80}")
        print(f"Testing mode: {mode.upper()}")
        print(f"{'='*80}\n")
        
        pipeline = TranscriptionPipeline(mode=mode)
        result = pipeline.process(str(video_path), output_debug=False)
        
        # Count notes
        if mode == 'audio':
            note_count = len(result['audio_notes'])
        elif mode == 'video':
            note_count = len(result['video_notes'])
        else:
            note_count = len(result['fused_notes'])
        
        results[mode] = {
            'note_count': note_count,
            'tab': result['tab']
        }
        
        print(f"\n{mode.upper()} mode: {note_count} notes detected\n")
    
    # Print comparison
    print(f"\n{'='*80}")
    print("COMPARISON RESULTS")
    print(f"{'='*80}\n")
    
    print("Note counts:")
    for mode, data in results.items():
        print(f"  {mode:12s}: {data['note_count']:4d} notes")
    
    print("\nTabs saved to data/output/ with suffixes:")
    print("  - _audio_tab.txt")
    print("  - _video_tab.txt")
    print("  - _multimodal_tab.txt")
    
    print("\nRecommendation:")
    if results['multimodal']['note_count'] >= results['audio']['note_count'] * 0.8:
        print("  ✓ Multimodal fusion is working well!")
    else:
        print("  ⚠ Multimodal detected significantly fewer notes - check video quality")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_fusion_phase3.py <video_file> [mode] [fusion_mode] [--compare]")
        print("\nModes:")
        print("  audio      - Audio analysis only (Phase 1)")
        print("  video      - Video analysis only (Phase 2)")
        print("  multimodal - Combined analysis (Phase 3) [DEFAULT]")
        print("\nFusion modes:")
        print("  strict     - High confidence thresholds (fewer notes, higher accuracy)")
        print("  balanced   - Moderate thresholds [DEFAULT]")
        print("  permissive - Low confidence thresholds (more notes, may include noise)")
        print("\nOptions:")
        print("  --compare  - Run all three modes and compare results")
        print("\nExamples:")
        print("  python test_fusion_phase3.py data/input/guitar.mp4")
        print("  python test_fusion_phase3.py data/input/guitar.mp4 multimodal permissive")
        print("  python test_fusion_phase3.py data/input/guitar.mp4 --compare")
        sys.exit(1)
    
    video_file = sys.argv[1]
    
    if '--compare' in sys.argv:
        compare_modes(video_file)
    else:
        mode = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] not in ['strict', 'balanced', 'permissive'] else 'multimodal'
        fusion_mode = 'balanced'
        
        # Check for fusion mode in arguments
        for arg in sys.argv[2:]:
            if arg in ['strict', 'balanced', 'permissive']:
                fusion_mode = arg
                break
        
        if mode not in ['audio', 'video', 'multimodal']:
            print(f"Error: Invalid mode '{mode}'. Use: audio, video, or multimodal")
            sys.exit(1)
        
        test_multimodal_fusion(video_file, mode=mode, fusion_mode=fusion_mode, save_debug=True)