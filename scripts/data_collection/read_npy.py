#!/usr/bin/env python3
"""
Script to read and analyze .npy files from joint streaming data collection.
Supports both individual files and batch analysis of directories.
"""

import numpy as np
import os
import sys
import tyro
from pathlib import Path
from typing import Optional, List
import glob


class NPYAnalyzer:
    """Analyzes .npy files from joint streaming sessions."""
    
    def __init__(self):
        self.supported_extensions = ['.npy']
        
    def analyze_file(self, file_path: str, show_samples: int = 5) -> dict:
        """
        Analyze a single .npy file.
        
        Args:
            file_path: Path to the .npy file
            show_samples: Number of sample data points to display
            
        Returns:
            Dictionary with analysis results
        """
        try:
            data = np.load(file_path)
            
            analysis = {
                'file_path': file_path,
                'file_name': os.path.basename(file_path),
                'shape': data.shape,
                'dtype': data.dtype,
                'size': data.size,
                'ndim': data.ndim,
                'success': True
            }
            
            # Add statistics for numeric data
            if np.issubdtype(data.dtype, np.number):
                analysis.update({
                    'min': np.min(data),
                    'max': np.max(data),
                    'mean': np.mean(data),
                    'std': np.std(data),
                })
            
            # Store sample data
            if show_samples > 0:
                if data.ndim == 1:
                    # 1D data (like timestamps)
                    n_samples = min(show_samples, len(data))
                    analysis['first_samples'] = data[:n_samples]
                    analysis['last_samples'] = data[-n_samples:] if len(data) > n_samples else None
                elif data.ndim == 2:
                    # 2D data (like joint positions over time)
                    n_samples = min(show_samples, data.shape[0])
                    analysis['first_samples'] = data[:n_samples]
                    analysis['last_samples'] = data[-n_samples:] if data.shape[0] > n_samples else None
                else:
                    # Higher dimensional data - just show first few elements
                    analysis['first_samples'] = data.flat[:min(show_samples, data.size)]
                    
            return analysis
            
        except Exception as e:
            return {
                'file_path': file_path,
                'file_name': os.path.basename(file_path),
                'success': False,
                'error': str(e)
            }
    
    def find_npy_files(self, path: str) -> List[str]:
        """Find all .npy files in a path (file or directory)."""
        path_obj = Path(path)
        
        if path_obj.is_file() and path_obj.suffix == '.npy':
            return [str(path_obj)]
        elif path_obj.is_dir():
            npy_files = []
            for ext in self.supported_extensions:
                npy_files.extend(glob.glob(os.path.join(path, f"**/*{ext}"), recursive=True))
            return sorted(npy_files)
        else:
            return []
    
    def print_analysis(self, analysis: dict, verbose: bool = False):
        """Print analysis results in a formatted way."""
        print("=" * 80)
        print(f"FILE: {analysis['file_name']}")
        print("=" * 80)
        
        if not analysis['success']:
            print(f"❌ ERROR: {analysis['error']}")
            return
        
        print(f"📁 Path: {analysis['file_path']}")
        print(f"📊 Shape: {analysis['shape']}")
        print(f"🔢 Data type: {analysis['dtype']}")
        print(f"📏 Size: {analysis['size']:,} elements")
        print(f"🌐 Dimensions: {analysis['ndim']}")
        
        # Print statistics for numeric data
        if 'min' in analysis:
            print(f"📈 Min: {analysis['min']}")
            print(f"📈 Max: {analysis['max']}")
            print(f"📈 Mean: {analysis['mean']:.6f}")
            print(f"📈 Std: {analysis['std']:.6f}")
        
        # Print sample data
        if 'first_samples' in analysis:
            print(f"\n🔍 First samples:")
            self._print_samples(analysis['first_samples'])
            
            if analysis.get('last_samples') is not None:
                print(f"\n🔍 Last samples:")
                self._print_samples(analysis['last_samples'])
        
        # Additional info for joint data
        self._print_joint_specific_info(analysis, verbose)
    
    def _print_samples(self, samples):
        """Print sample data in a readable format."""
        if samples.ndim == 1:
            # 1D array - print horizontally
            print(f"  {samples}")
        elif samples.ndim == 2:
            # 2D array - print each row
            for i, row in enumerate(samples):
                print(f"  [{i:2d}] {row}")
        else:
            # Higher dimensions - print flattened
            print(f"  {samples}")
    
    def _print_joint_specific_info(self, analysis: dict, verbose: bool):
        """Print joint-specific information based on filename patterns."""
        filename = analysis['file_name'].lower()
        shape = analysis['shape']
        
        if 'joint_position' in filename:
            print(f"\n🤖 JOINT POSITION DATA")
            if len(shape) == 2:
                n_timesteps, n_joints = shape
                print(f"  📅 Time steps: {n_timesteps:,}")
                print(f"  🦾 Number of joints: {n_joints}")
                
                if 'first_samples' in analysis:
                    # Calculate joint ranges
                    data = np.concatenate([analysis['first_samples'], 
                                         analysis.get('last_samples', np.array([]))])
                    if len(data) > 0:
                        print(f"  📊 Joint ranges (from samples):")
                        for joint_idx in range(min(n_joints, data.shape[1])):
                            joint_data = data[:, joint_idx]
                            joint_min, joint_max = np.min(joint_data), np.max(joint_data)
                            print(f"    Joint {joint_idx}: [{joint_min:.4f}, {joint_max:.4f}] rad")
        
        elif 'timestamp' in filename:
            print(f"\n⏱️ TIMESTAMP DATA")
            if len(shape) == 1:
                n_timestamps = shape[0]
                print(f"  📅 Number of timestamps: {n_timestamps:,}")
                
                if 'first_samples' in analysis and 'last_samples' in analysis:
                    # Calculate duration and frequency
                    first_ts = analysis['first_samples'][0]
                    last_ts = analysis['last_samples'][-1] if analysis['last_samples'] is not None else first_ts
                    
                    duration_ns = last_ts - first_ts
                    duration_s = duration_ns / 1e9
                    
                    if duration_s > 0 and n_timestamps > 1:
                        avg_freq = (n_timestamps - 1) / duration_s
                        print(f"  ⏰ Duration: {duration_s:.2f} seconds")
                        print(f"  📊 Average frequency: {avg_freq:.2f} Hz")
                        
                    print(f"  🕐 First timestamp: {first_ts} ns")
                    print(f"  🕐 Last timestamp: {last_ts} ns")
        
        elif 'gello' in filename or 'yam' in filename:
            print(f"\n🤖 ROBOT DATA ({'GELLO' if 'gello' in filename else 'YAM'})")
    
    def compare_paired_files(self, position_file: str, timestamp_file: str):
        """Compare paired position and timestamp files for consistency."""
        print("\n" + "=" * 80)
        print("🔄 PAIRED FILE COMPARISON")
        print("=" * 80)
        
        pos_analysis = self.analyze_file(position_file, show_samples=0)
        ts_analysis = self.analyze_file(timestamp_file, show_samples=0)
        
        if not pos_analysis['success'] or not ts_analysis['success']:
            print("❌ Cannot compare - one or both files failed to load")
            return
        
        pos_shape = pos_analysis['shape']
        ts_shape = ts_analysis['shape']
        
        print(f"📊 Position file shape: {pos_shape}")
        print(f"📊 Timestamp file shape: {ts_shape}")
        
        # Check if number of time steps match
        if len(pos_shape) >= 1 and len(ts_shape) >= 1:
            pos_timesteps = pos_shape[0]
            ts_timesteps = ts_shape[0]
            
            if pos_timesteps == ts_timesteps:
                print(f"✅ Time steps match: {pos_timesteps:,}")
            else:
                print(f"❌ Time steps mismatch: positions={pos_timesteps:,}, timestamps={ts_timesteps:,}")
        
        # Show data alignment
        if pos_analysis.get('first_samples') is not None and ts_analysis.get('first_samples') is not None:
            print(f"\n🔍 Data alignment check (first 3 samples):")
            pos_data = np.load(position_file)
            ts_data = np.load(timestamp_file)
            
            n_show = min(3, len(pos_data), len(ts_data))
            for i in range(n_show):
                ts_val = ts_data[i]
                pos_val = pos_data[i] if pos_data.ndim == 2 else [pos_data[i]]
                print(f"  [{i}] ts={ts_val} | pos={pos_val}")


def main(path: str, verbose: bool = False, show_samples: int = 5, 
         compare_pairs: bool = True) -> None:
    """
    Read and analyze .npy files from joint streaming data collection.
    
    Args:
        path: Path to .npy file or directory containing .npy files
        verbose: Show detailed information
        show_samples: Number of sample data points to display (0 to disable)
        compare_pairs: Automatically compare position/timestamp file pairs
    """
    
    print("=" * 80)
    print("NPY FILE ANALYZER - Joint Streaming Data")
    print("=" * 80)
    
    analyzer = NPYAnalyzer()
    
    # Find all .npy files
    npy_files = analyzer.find_npy_files(path)
    
    if not npy_files:
        print(f"❌ No .npy files found in: {path}")
        return
    
    print(f"📁 Found {len(npy_files)} .npy files in: {path}")
    print()
    
    # Analyze each file
    analyses = []
    for file_path in npy_files:
        analysis = analyzer.analyze_file(file_path, show_samples=show_samples)
        analyses.append(analysis)
        analyzer.print_analysis(analysis, verbose=verbose)
        print()
    
    # Find and compare paired files
    if compare_pairs and len(npy_files) > 1:
        position_files = [f for f in npy_files if 'position' in os.path.basename(f).lower()]
        timestamp_files = [f for f in npy_files if 'timestamp' in os.path.basename(f).lower()]
        
        for pos_file in position_files:
            # Find corresponding timestamp file
            pos_base = os.path.basename(pos_file).replace('position', 'timestamp')
            pos_dir = os.path.dirname(pos_file)
            ts_file = os.path.join(pos_dir, pos_base)
            
            if ts_file in timestamp_files:
                analyzer.compare_paired_files(pos_file, ts_file)
    
    # Summary
    print("\n" + "=" * 80)
    print("📋 SUMMARY")
    print("=" * 80)
    
    successful = sum(1 for a in analyses if a['success'])
    failed = len(analyses) - successful
    
    print(f"✅ Successfully analyzed: {successful} files")
    if failed > 0:
        print(f"❌ Failed to analyze: {failed} files")
    
    # Show total data points
    total_elements = sum(a.get('size', 0) for a in analyses if a['success'])
    print(f"📊 Total data elements: {total_elements:,}")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    tyro.cli(main)
