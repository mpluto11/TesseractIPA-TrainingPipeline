#!/usr/bin/env python3
"""
Image Height Analysis Utility
Measures pixel height distribution of all images in a directory.
"""

import os
import sys
from pathlib import Path
from PIL import Image
import statistics


def analyze_image_heights(directory, extensions=('.png')):
    """Analyze height distribution of images in directory.
    
    Args:
        directory: Path to directory containing images
        extensions: Tuple of valid image extensions
        
    Returns:
        dict: Statistics about image heights
    """
    directory = Path("/Users/jmi/Tesseract-Local-mpluto/TessIPA/training_workdir")
    
    if not directory.exists():
        print(f"❌ Directory not found: {directory}")
        return None
    
    if not directory.is_dir():
        print(f"❌ Not a directory: {directory}")
        return None
    
    print(f"📂 Scanning directory: {directory}")
    print(f"🔍 Looking for extensions: {', '.join(extensions)}")
    print()
    
    # Collect image heights
    heights = []
    widths = []
    failed = []
    image_data = []  # Store (filename, width, height) tuples
    
    image_files = [f for f in directory.iterdir() 
                   if f.is_file() and f.suffix.lower() in extensions]
    
    if not image_files:
        print(f"⚠️  No image files found with extensions: {extensions}")
        return None
    
    print(f"📊 Analyzing {len(image_files)} images...\n")
    
    for img_path in sorted(image_files):
        try:
            with Image.open(img_path) as img:
                width, height = img.size
                heights.append(height)
                widths.append(width)
                image_data.append((img_path.name, width, height))
        except Exception as e:
            failed.append((img_path.name, str(e)))
    
    if not heights:
        print("❌ No images could be read successfully")
        return None
    
    # Calculate statistics
    min_height = min(heights)
    max_height = max(heights)
    mean_height = statistics.mean(heights)
    median_height = statistics.median(heights)
    stdev_height = statistics.stdev(heights) if len(heights) > 1 else 0
    
    variance_ratio = max_height / min_height if min_height > 0 else float('inf')
    
    min_width = min(widths)
    max_width = max(widths)
    mean_width = statistics.mean(widths)
    median_width = statistics.median(widths)
    stdev_width = statistics.stdev(widths) if len(widths) > 1 else 0
    width_variance_ratio = max_width / min_width if min_width > 0 else float('inf')
    
    # Print results
    print("=" * 70)
    print("IMAGE HEIGHT ANALYSIS RESULTS")
    print("=" * 70)
    print()
    print(f"📁 Directory: {directory}")
    print(f"📊 Total images analyzed: {len(heights)}")
    if failed:
        print(f"⚠️  Failed to read: {len(failed)}")
    print()
    
    print("HEIGHT STATISTICS:")
    print(f"  Minimum:        {min_height:6d} px")
    print(f"  Maximum:        {max_height:6d} px")
    print(f"  Mean:           {mean_height:6.1f} px")
    print(f"  Median:         {median_height:6.1f} px")
    print(f"  Std deviation:  {stdev_height:6.1f} px")
    print(f"  Range:          {max_height - min_height:6d} px")
    print(f"  Variance ratio: {variance_ratio:6.2f}x")
    print()
    
    print("WIDTH STATISTICS:")
    print(f"  Minimum:        {min_width:6d} px")
    print(f"  Maximum:        {max_width:6d} px")
    print(f"  Mean:           {mean_width:6.1f} px")
    print(f"  Median:         {median_width:6.1f} px")
    print(f"  Std deviation:  {stdev_width:6.1f} px")
    print(f"  Range:          {max_width - min_width:6d} px")
    print(f"  Variance ratio: {width_variance_ratio:6.2f}x")
    print()
    
    # Variance assessment
    print("VARIANCE ASSESSMENT:")
    if variance_ratio < 1.5:
        status = "✅ EXCELLENT"
        detail = "Very consistent heights, ideal for training"
    elif variance_ratio < 2.0:
        status = "✅ OPTIMAL"
        detail = "Good height consistency, well within acceptable range"
    elif variance_ratio < 2.5:
        status = "✓ ACCEPTABLE"
        detail = "Acceptable variance for LSTM training"
    elif variance_ratio < 3.0:
        status = "⚠️  BORDERLINE"
        detail = "Height variance approaching problematic levels"
    else:
        status = "❌ PROBLEMATIC"
        detail = "High variance may affect training quality"
    
    print(f"  {status}")
    print(f"  {detail}")
    print()
    
    # Height distribution
    print("HEIGHT DISTRIBUTION:")
    buckets = {}
    bucket_size = max(10, (max_height - min_height) // 10)
    
    for h in heights:
        bucket = (h // bucket_size) * bucket_size
        buckets[bucket] = buckets.get(bucket, 0) + 1
    
    for bucket in sorted(buckets.keys()):
        count = buckets[bucket]
        percentage = (count / len(heights)) * 100
        bar = '█' * int(percentage / 2)
        print(f"  {bucket:4d}-{bucket+bucket_size:4d} px: {bar} {count:4d} ({percentage:5.1f}%)")
    print()
    
    # Top 10 widest images (all)
    print("TOP 10 WIDEST IMAGES (ALL):")
    sorted_by_width = sorted(image_data, key=lambda x: x[1], reverse=True)
    for i, (filename, width, height) in enumerate(sorted_by_width[:10], 1):
        print(f"  {i:2d}. {filename:60s} {width:5d}w × {height:5d}h px")
    print()
    
    # Top 10 widest images (excluding synthetic_*)
    print("TOP 10 WIDEST IMAGES (EXCLUDING synthetic_*):")
    non_synthetic = [item for item in image_data if not item[0].startswith('synthetic_')]
    sorted_non_synthetic = sorted(non_synthetic, key=lambda x: x[1], reverse=True)
    for i, (filename, width, height) in enumerate(sorted_non_synthetic[:10], 1):
        print(f"  {i:2d}. {filename:60s} {width:5d}w × {height:5d}h px")
    print()
    
    # Outlier detection
    outlier_threshold = mean_height + (2 * stdev_height)
    outliers = [(i, h) for i, h in enumerate(heights) if h > outlier_threshold or h < (mean_height - 2 * stdev_height)]
    
    if outliers and len(outliers) <= 10:
        print("POTENTIAL OUTLIERS (>2σ from mean):")
        for idx, height in outliers[:10]:
            img_name = sorted(image_files)[idx].name
            print(f"  {img_name}: {height} px")
        if len(outliers) > 10:
            print(f"  ... and {len(outliers) - 10} more")
        print()
    
    # Failed images
    if failed:
        print("FAILED TO READ:")
        for name, error in failed[:5]:
            print(f"  {name}: {error}")
        if len(failed) > 5:
            print(f"  ... and {len(failed) - 5} more")
        print()
    
    print("=" * 70)
    
    return {
        'count': len(heights),
        'min_height': min_height,
        'max_height': max_height,
        'mean_height': mean_height,
        'median_height': median_height,
        'stdev_height': stdev_height,
        'variance_ratio': variance_ratio,
        'failed_count': len(failed)
    }


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Analyze pixel height distribution of images in a directory"
    )
    parser.add_argument(
        'directory',
        nargs='?',
        default='.',
        help='Directory containing images (default: current directory)'
    )
    parser.add_argument(
        '--extensions',
        default='.png,.jpg,.jpeg,.tiff,.bmp',
        help='Comma-separated image extensions (default: .png,.jpg,.jpeg,.tiff,.bmp)'
    )
    
    args = parser.parse_args()
    
    extensions = tuple(ext.strip() if ext.startswith('.') else f'.{ext.strip()}' 
                      for ext in args.extensions.split(','))
    
    result = analyze_image_heights(args.directory, extensions)
    
    if result is None:
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
    