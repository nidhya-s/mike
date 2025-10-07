#!/usr/bin/env python3
"""
Video conversion script for data collection recordings.
Converts all MP4 files in a directory to ensure compatibility and synchronization.

Usage:
    python convert_videos.py --input_dir /path/to/recordings
    python convert_videos.py --input_dir /path/to/recordings --output_dir /path/to/converted
"""

import os
import sys
import subprocess
import glob
import tyro
from pathlib import Path
import time


def get_camera_name_from_path(file_path: str) -> str:
    """Extract camera name from file path for logging purposes."""
    if "exo_camera" in file_path or "exo_" in file_path:
        return "exo"
    elif "left_wrist" in file_path or "wrist_left" in file_path:
        return "left"
    elif "right_wrist" in file_path or "wrist_right" in file_path:
        return "right"
    else:
        return "unknown"


def convert_single_video(input_file: str, camera_name: str) -> bool:
    """
    Convert a single video file using ffmpeg.
    
    Args:
        input_file: Path to the input MP4 file
        camera_name: Name of the camera for logging
        
    Returns:
        bool: True if conversion successful, False otherwise
    """
    base_name = os.path.splitext(input_file)[0]
    converted_output = f"{base_name}_converted.mp4"
    
    print(f"Converting {camera_name} camera: {os.path.basename(input_file)}...")
    
    try:
        # Run ffmpeg conversion
        subprocess.run([
            'ffmpeg', '-y',  # -y flag to overwrite output files without asking
            '-i', input_file, 
            converted_output
        ], check=True, capture_output=True, text=True)
        
        print(f"✓ Converted {camera_name} recording: {os.path.basename(converted_output)}")
        
        # Delete the original unconverted file
        os.remove(input_file)
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"✗ FFmpeg conversion failed for {camera_name} camera: {e}")
        print(f"  Original {camera_name} recording is still available")
        return False
        
    except FileNotFoundError:
        print(f"✗ ffmpeg not found. Original {camera_name} recording is still available")
        return False
    
    except Exception as e:
        print(f"✗ Unexpected error converting {camera_name} video: {e}")
        return False


def convert_all_videos(input_dir: str, output_dir: str = None) -> bool:
    """
    Find and convert all MP4 files in the input directory using ffmpeg.
    
    Args:
        input_dir: Directory containing MP4 files to convert
        output_dir: Optional output directory (if None, converts in place)
        
    Returns:
        bool: True if all conversions successful, False if any failed
    """
    print(f"Searching for MP4 files in: {input_dir}")
    
    # Check if directory exists
    if not os.path.exists(input_dir):
        print(f"Error: Input directory does not exist: {input_dir}")
        return False
    
    # If output directory is specified, copy files there first
    if output_dir:
        print(f"Copying files to output directory: {output_dir}")
        os.makedirs(output_dir, exist_ok=True)
        # Copy directory structure
        import shutil
        shutil.copytree(input_dir, output_dir, dirs_exist_ok=True)
        search_dir = output_dir
    else:
        search_dir = input_dir
    
    # Find all MP4 files recursively
    mp4_files = glob.glob(os.path.join(search_dir, "**", "*.mp4"), recursive=True)
    
    # Also try a more direct search pattern
    alternative_patterns = [
        os.path.join(search_dir, "*", "*", "*.mp4"),
        os.path.join(search_dir, "*", "*.mp4"),
        os.path.join(search_dir, "*.mp4")
    ]
    
    for pattern in alternative_patterns:
        additional_files = glob.glob(pattern)
        for file in additional_files:
            if file not in mp4_files:
                mp4_files.append(file)
    
    if not mp4_files:
        print("No MP4 files found for conversion.")
        return True  # Not an error if no files to convert
    
    print(f"Found {len(mp4_files)} MP4 files to convert:")
    for mp4_file in mp4_files:
        relative_path = os.path.relpath(mp4_file, search_dir)
        print(f"  - {relative_path}")
    
    # Convert each MP4 file
    converted_count = 0
    failed_count = 0
    
    for mp4_file in mp4_files:
        camera_name = get_camera_name_from_path(mp4_file)
        success = convert_single_video(mp4_file, camera_name)
        if success:
            converted_count += 1
        else:
            failed_count += 1
    
    print(f"\nVideo conversion complete: {converted_count} successful, {failed_count} failed")
    if converted_count > 0:
        print("\n** All camera recordings should now have synchronized lengths! **")
    return failed_count == 0


def main(input_dir: str, output_dir: str = None):
    """
    Convert all MP4 videos in the specified directory.
    
    Args:
        input_dir: Directory containing MP4 files to convert
        output_dir: Optional output directory for converted files (if None, converts in place)
    """
    print("=" * 70)
    print("VIDEO CONVERSION SCRIPT")
    print("=" * 70)
    print(f"Input directory: {input_dir}")
    if output_dir:
        print(f"Output directory: {output_dir}")
    else:
        print("Converting in place (original files will be replaced)")
    print("=" * 70)
    print()
    
    # Check if ffmpeg is available
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        print("✓ ffmpeg is available")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("✗ ffmpeg not found. Please install ffmpeg to convert videos.")
        return 1
    
    # Start conversion
    print("Starting video conversion...")
    conversion_start_time = time.time()
    
    success = convert_all_videos(input_dir, output_dir)
    
    conversion_duration = time.time() - conversion_start_time
    print(f"\nVideo conversion completed in {conversion_duration:.1f} seconds")
    
    if success:
        print("✓ All videos converted successfully!")
        return 0
    else:
        print("⚠️  Some video conversions failed, but process completed.")
        return 1


if __name__ == "__main__":
    sys.exit(tyro.cli(main))
