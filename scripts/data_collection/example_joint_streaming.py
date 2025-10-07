#!/usr/bin/env python3
"""
Example script showing how to use the joint streaming scripts with different initialization methods.
Based on the patterns from launch_yaml.py.
"""

import subprocess
import sys
from pathlib import Path

def show_usage():
    """Show usage examples for joint streaming scripts."""
    print("=" * 80)
    print("JOINT STREAMING SCRIPT USAGE EXAMPLES")
    print("Based on launch_yaml.py initialization patterns")
    print("=" * 80)
    
    print("\n1. GELLO JOINT STREAMING")
    print("-" * 40)
    
    print("\nMethod 1: Using YAML Config (Recommended - like launch_yaml.py)")
    print("This follows the same initialization pattern as launch_yaml.py")
    print()
    
    config_dir = Path("/home/eyeballisticmissile/mike/dependencies/gello_software/configs")
    gello_configs = list(config_dir.glob("yam_*.yaml"))
    
    for config in gello_configs[:3]:  # Show first 3 examples
        print(f"python gello_joint_stream.py --config_path {config}")
    print("...")
    
    print("\nMethod 2: Direct Port Connection (Legacy)")
    print("python gello_joint_stream.py --port /dev/ttyUSB0")
    print("python gello_joint_stream.py --port usb-FTDI_USB__-__Serial_Converter_FTA2U4GA-if00-port0")
    
    print("\n" + "=" * 50)
    print("\n2. YAM JOINT STREAMING")
    print("-" * 40)
    
    print("\nMethod 1: Using YAML Config (Recommended - like launch_yaml.py)")
    print("This follows the same initialization pattern as launch_yaml.py")
    print()
    
    for config in gello_configs[:3]:  # Show first 3 examples
        print(f"python yam_joint_stream.py --config_path {config}")
    print("...")
    
    print("\nMethod 2: Direct CAN Connection (Legacy)")
    print("python yam_joint_stream.py --channel can0")
    print("python yam_joint_stream.py --channel can_left")
    
    print("\n" + "=" * 50)
    print("\n3. ADVANCED OPTIONS")
    print("-" * 40)
    
    print("\nFrequency Control:")
    print("python gello_joint_stream.py --config_path configs/yam_active.yaml --frequency 50.0")
    print("python yam_joint_stream.py --config_path configs/yam_active.yaml --frequency 200.0")
    
    print("\nOutput Directory:")
    print("python gello_joint_stream.py --config_path configs/yam_active.yaml --output_dir /custom/path")
    
    print("\nMonitoring Only (No Recording):")
    print("python gello_joint_stream.py --config_path configs/yam_active.yaml --enable_recording False")
    
    print("\n" + "=" * 50)
    print("\n4. AVAILABLE CONFIG FILES")
    print("-" * 40)
    
    print("\nGello/YAM Config Files:")
    for config in sorted(gello_configs):
        rel_path = config.relative_to(Path("/home/eyeballisticmissile/mike"))
        print(f"  {rel_path}")
    
    print("\nFACTR System Configs (Advanced):")
    factr_configs = list(config_dir.glob("*factr*.yaml"))
    for config in sorted(factr_configs):
        rel_path = config.relative_to(Path("/home/eyeballisticmissile/mike"))
        print(f"  {rel_path}")
    
    print("\n" + "=" * 50)
    print("\n5. RUNNING EXAMPLES")
    print("-" * 40)
    
    print("\n# Example 1: Basic Gello joint streaming with config")
    print("cd /home/eyeballisticmissile/mike/scripts/data_collection")
    print("python gello_joint_stream.py --config_path ../../dependencies/gello_software/configs/yam_active.yaml")
    
    print("\n# Example 2: Basic YAM joint streaming with config") 
    print("cd /home/eyeballisticmissile/mike/scripts/data_collection")
    print("python yam_joint_stream.py --config_path ../../dependencies/gello_software/configs/yam_active.yaml")
    
    print("\n# Example 3: High-frequency streaming")
    print("python yam_joint_stream.py --config_path ../../dependencies/gello_software/configs/yam_auto_generated.yaml --frequency 500.0")
    
    print("\n# Example 4: Direct connection (if config doesn't work)")
    print("python gello_joint_stream.py --port /dev/ttyUSB0 --frequency 100.0")
    print("python yam_joint_stream.py --channel can0 --frequency 100.0")
    
    print("\n" + "=" * 80)
    print("\nNOTES:")
    print("- Config-based initialization is preferred (same as launch_yaml.py)")
    print("- Make sure hardware is connected and powered on")
    print("- Use Ctrl+C to stop streaming gracefully")
    print("- Data is saved to timestamped directories in output_dir")
    print("- Joint positions saved as .npy files with timestamps")
    print("=" * 80)

def run_example_gello():
    """Run a basic Gello joint streaming example."""
    config_path = "/home/eyeballisticmissile/mike/dependencies/gello_software/configs/yam_active.yaml"
    
    print(f"\nRunning example Gello joint streaming with config: {config_path}")
    print("This uses the same initialization as launch_yaml.py")
    print("Press Ctrl+C to stop...")
    
    try:
        subprocess.run([
            sys.executable, "gello_joint_stream.py",
            "--config_path", config_path,
            "--frequency", "50.0",
            "--enable_recording", "True"
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running Gello joint streaming: {e}")
    except KeyboardInterrupt:
        print("\nStopped by user.")

def run_example_yam():
    """Run a basic YAM joint streaming example."""
    config_path = "/home/eyeballisticmissile/mike/dependencies/gello_software/configs/yam_active.yaml"
    
    print(f"\nRunning example YAM joint streaming with config: {config_path}")
    print("This uses the same initialization as launch_yaml.py")  
    print("Press Ctrl+C to stop...")
    
    try:
        subprocess.run([
            sys.executable, "yam_joint_stream.py",
            "--config_path", config_path,
            "--frequency", "50.0", 
            "--enable_recording", "True"
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running YAM joint streaming: {e}")
    except KeyboardInterrupt:
        print("\nStopped by user.")

def main():
    """Main function to show examples or run demos."""
    import tyro
    from typing import Literal
    
    def run_demo(demo_type: Literal["usage", "gello", "yam"] = "usage"):
        """
        Run joint streaming demonstration.
        
        Args:
            demo_type: Type of demo to run
                - "usage": Show usage examples and available configs
                - "gello": Run Gello joint streaming example
                - "yam": Run YAM joint streaming example
        """
        if demo_type == "usage":
            show_usage()
        elif demo_type == "gello":
            run_example_gello()
        elif demo_type == "yam":
            run_example_yam()
    
    tyro.cli(run_demo)

if __name__ == "__main__":
    main()
