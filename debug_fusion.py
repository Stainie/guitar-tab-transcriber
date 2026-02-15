#!/usr/bin/env python3
"""
Debug script to see what's happening at each stage
"""
import sys
from pathlib import Path
from src.pipeline import TranscriptionPipeline


def debug_pipeline(video_path: str, fusion_mode: str = 'permissive'):
    """Debug each stage of the pipeline"""
    
    video_path = Path(video_path)
    
    print("=" * 80)
    print("DEBUGGING FUSION PIPELINE")
    print("=" * 80)
    print(f"Fusion mode: {fusion_mode}")
    
    # Run pipeline
    pipeline = TranscriptionPipeline(mode='multimodal', fusion_mode=fusion_mode)
    result = pipeline.process(str(video_path), output_debug=True)
    
    # Analyze each stage
    print("\n" + "=" * 80)
    print("STAGE-BY-STAGE ANALYSIS")
    print("=" * 80)
    
    # Audio notes
    print("\n[1] AUDIO NOTES:")
    if result['audio_notes']:
        print(f"  Total: {len(result['audio_notes'])}")
        
        # Analyze frequency distribution
        import numpy as np
        freqs = [n.get('frequency', 0) for n in result['audio_notes']]
        print(f"\n  Frequency range: {min(freqs):.1f} - {max(freqs):.1f} Hz")
        print(f"  Median frequency: {np.median(freqs):.1f} Hz")
        
        # String distribution
        string_counts = {i: 0 for i in range(6)}
        fret_sum = 0
        for note in result['audio_notes']:
            s = note.get('string', 0)
            string_counts[s] = string_counts.get(s, 0) + 1
            fret_sum += note.get('fret', 0)
        
        string_names = ['E (low)', 'A', 'D', 'G', 'B', 'e (high)']
        print(f"\n  String distribution (audio mapping):")
        for i in range(6):
            pct = string_counts.get(i, 0) / len(result['audio_notes']) * 100
            print(f"    {string_names[i]}: {string_counts.get(i, 0)} ({pct:.0f}%)")
        
        avg_fret = fret_sum / len(result['audio_notes'])
        print(f"\n  Average fret: {avg_fret:.1f}")
        
        print(f"\n  Sample (first 10):")
        for i, note in enumerate(result['audio_notes'][:10]):
            oct_shift = note.get('octave_shift', 0)
            oct_str = f"(oct:{oct_shift:+d})" if oct_shift != 0 else ""
            print(f"    {i+1}. Time: {note.get('time', 0):.2f}s, "
                  f"String: {note.get('string')}, Fret: {note.get('fret')}, "
                  f"Freq: {note.get('frequency', 0):.1f}Hz {oct_str}, "
                  f"Conf: {note.get('confidence', 0):.2f}")
    else:
        print("  None detected")
    
    # Video notes
    print("\n[2] VIDEO NOTES:")
    if result['video_notes']:
        print(f"  Total: {len(result['video_notes'])}")
        
        # Analyze video distribution
        v_string_counts = {i: 0 for i in range(6)}
        for note in result['video_notes']:
            s = note.get('string', 0)
            v_string_counts[s] = v_string_counts.get(s, 0) + 1
        
        print(f"\n  String distribution (video detection):")
        for i in range(6):
            pct = v_string_counts.get(i, 0) / max(1, len(result['video_notes'])) * 100
            print(f"    {string_names[i]}: {v_string_counts.get(i, 0)} ({pct:.0f}%)")
        
        print(f"\n  Sample (first 10):")
        for i, note in enumerate(result['video_notes'][:10]):
            print(f"    {i+1}. Time: {note.get('time', note.get('timestamp', 0)):.2f}s, "
                  f"String: {note.get('string')}, Fret: {note.get('fret')}, "
                  f"Played: {note.get('played')}, Fretted: {note.get('fretted')}")
    else:
        print("  None detected")
    
    # Fused notes
    print("\n[3] FUSED NOTES:")
    if result['fused_notes']:
        print(f"  Total: {len(result['fused_notes'])}")
        
        # Analyze by source
        sources = {}
        for note in result['fused_notes']:
            source = note.get('source', 'unknown')
            sources[source] = sources.get(source, 0) + 1
        
        print(f"  Sources breakdown:")
        for source, count in sorted(sources.items()):
            print(f"    {source}: {count}")
        
        # Count corrections
        corrections = sum(1 for n in result['fused_notes'] if any([
            n.get('octave_corrected'),
            n.get('position_optimized'),
            n.get('correction_applied'),
            'corrected' in n.get('source', '')
        ]))
        print(f"\n  Corrections applied: {corrections}")
        
        # Final string distribution
        f_string_counts = {i: 0 for i in range(6)}
        for note in result['fused_notes']:
            s = note.get('string', 0)
            f_string_counts[s] = f_string_counts.get(s, 0) + 1
        
        print(f"\n  Final string distribution:")
        for i in range(6):
            pct = f_string_counts.get(i, 0) / len(result['fused_notes']) * 100
            print(f"    {string_names[i]}: {f_string_counts.get(i, 0)} ({pct:.0f}%)")
        
        print(f"\n  Sample (first 15):")
        for i, note in enumerate(result['fused_notes'][:15]):
            corr = "✓" if note.get('octave_corrected') or note.get('position_optimized') else ""
            print(f"    {i+1}. Time: {note.get('time', 0):.2f}s, "
                  f"S{note.get('string')}F{note.get('fret')}, "
                  f"Source: {note.get('source')}, "
                  f"Conf: {note.get('confidence', 0):.2f} {corr}")
    else:
        print("  None after fusion!")
    
    # Analyze confidence distribution
    print("\n[4] CONFIDENCE ANALYSIS:")
    if result['fused_notes']:
        import numpy as np
        confidences = [n.get('confidence', 0) for n in result['fused_notes']]
        print(f"  Min: {min(confidences):.3f}")
        print(f"  Max: {max(confidences):.3f}")
        print(f"  Avg: {np.mean(confidences):.3f}")
        
        # Count by confidence ranges
        ranges = {
            'Very High (>0.8)': sum(1 for c in confidences if c > 0.8),
            'High (0.6-0.8)': sum(1 for c in confidences if 0.6 <= c <= 0.8),
            'Medium (0.4-0.6)': sum(1 for c in confidences if 0.4 <= c <= 0.6),
            'Low (<0.4)': sum(1 for c in confidences if c < 0.4),
        }
        print(f"  Distribution:")
        for range_name, count in ranges.items():
            print(f"    {range_name}: {count}")
    
    print("\n" + "=" * 80)
    print("DIAGNOSIS")
    print("=" * 80)
    
    audio_count = len(result['audio_notes']) if result['audio_notes'] else 0
    video_count = len(result['video_notes']) if result['video_notes'] else 0
    fused_count = len(result['fused_notes']) if result['fused_notes'] else 0
    
    # Check for common issues
    issues_found = []
    
    if result['audio_notes']:
        # Check if notes are clustered on low strings
        low_string = sum(1 for n in result['audio_notes'] if n.get('string', 0) <= 1)
        if low_string > audio_count * 0.7:
            issues_found.append("⚠️ OCTAVE ERROR LIKELY: >70% of audio notes on low E/A strings")
    
    if fused_count < audio_count * 0.5:
        issues_found.append("⚠️ HIGH FILTER RATE: Fusion dropped >50% of audio notes")
    
    if video_count < audio_count * 0.2:
        issues_found.append("⚠️ VIDEO DETECTION WEAK: Video detected <20% of expected notes")
        issues_found.append("   → Check video quality, lighting, hand visibility")
    
    if result['fused_notes']:
        corrections = sum(1 for n in result['fused_notes'] if any([
            n.get('octave_corrected'),
            n.get('correction_applied'),
            'corrected' in n.get('source', '')
        ]))
        if corrections > 0:
            issues_found.append(f"✓ CORRECTIONS APPLIED: {corrections} notes corrected")
    
    if issues_found:
        for issue in issues_found:
            print(f"\n{issue}")
    else:
        print("\n✓ No obvious issues detected")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python debug_fusion.py <video_file> [fusion_mode]")
        print("\nFusion modes: strict, balanced, permissive (default)")
        sys.exit(1)
    
    fusion_mode = sys.argv[2] if len(sys.argv) > 2 else 'permissive'
    debug_pipeline(sys.argv[1], fusion_mode)