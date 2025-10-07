#!/usr/bin/env python3
"""
YAM robot joint position streaming script.
Continuously reads and streams joint positions from the YAM robot to a file.

Based on the initialization pattern from launch_yaml.py - supports both config-based
and direct initialization methods.
"""

import time
import signal
import sys
import os
import numpy as np
import tyro
from datetime import datetime
from pathlib import Path

# Add gello_software and i2rt to path
sys.path.append('/home/eyeballisticmissile/mike/dependencies/gello_software')
sys.path.append('/home/eyeballisticmissile/mike/dependencies/gello_software/third_party/i2rt')
from omegaconf import OmegaConf
from gello.utils.launch_utils import instantiate_from_dict
from i2rt.robots.get_robot import get_yam_robot


class YAMJointStreamer:
    """
    Streams joint positions from YAM robot to file with timestamps.
    Uses direct CAN connection without requiring config files.
    """
    def __init__(self, config_path: str = None, channel: str = "can0", 
                 output_dir: str = 'data/recordings', frequency: float = 100.0, 
                 enable_recording: bool = True):
        self.is_running = True
        self.count = 0
        self.frequency = frequency
        self.enable_recording = enable_recording
        self.robot = None
        self.robot_client = None  # For ZMQ client connection
        
        if enable_recording:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            self.session_dir = os.path.join(output_dir, f"yam_joints_{timestamp}")
            os.makedirs(self.session_dir, exist_ok=True)
            
            self.joint_positions_file = os.path.join(self.session_dir, 'yam_joint_positions.npy')
            self.timestamps_file = os.path.join(self.session_dir, 'yam_joint_timestamps.npy')
            
            self.joint_data = []
            self.timestamps = []
        
        # Initialize robot, raising an exception on failure
        if not self._try_connect_to_existing_server():
            print("Could not connect to existing ZMQ server, attempting direct initialization...")
            if config_path:
                if os.path.exists(config_path):
                    self._initialize_from_config(config_path)
                else:
                    print(f"⚠️  Config file does not exist: {config_path}, falling back to direct init.")
                    self._initialize_direct(channel)
            else:
                self._initialize_direct(channel)
    
    def _try_connect_to_existing_server(self) -> bool:
        """Try to connect to an existing YAM robot server (from teleop system)."""
        print("Checking for existing YAM robot server...")
        
        # Common ports used by YAM robot servers
        potential_ports = [5556, 6001, 6002, 6003]  # Default teleop port, hardware ports
        
        for port in potential_ports:
            try:
                print(f"  Trying to connect to YAM robot server on port {port}...")
                
                # Import ZMQ client
                from gello.zmq_core.robot_node import ZMQClientRobot
                
                # Try to connect to server
                robot_client = ZMQClientRobot(port=port, host="127.0.0.1")
                
                # Test if we can read joint positions
                test_joints = robot_client.get_joint_pos()
                print(f"  ✓ Successfully connected to YAM robot server on port {port}")
                print(f"  Current joint positions: {test_joints}")
                print(f"  Number of joints: {len(test_joints)}")
                
                # Store the client for use in streaming
                self.robot_client = robot_client
                self.robot = robot_client  # Use client as robot interface
                
                return True
                
            except Exception as e:
                print(f"  ✗ No server on port {port}: {e}")
                continue
        
        print("  No existing YAM robot server found")
        return False
    
    def _initialize_from_config(self, config_path: str):
        """Initialize YAM robot from config file (same method as collect_data.py)."""
        print(f"Initializing YAM robot from config: {config_path}")
        
        try:
            # Load config (same as collect_data.py)
            print(f"Loading config file: {config_path}")
            cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
            print(f"✓ Config loaded successfully")
            print(f"Config keys: {list(cfg.keys())}")
            
            # Extract robot configuration (same as collect_data.py)
            if "robot" not in cfg:
                raise KeyError("No 'robot' section found in config")
            
            robot_cfg = cfg["robot"]
            print(f"Robot config: {robot_cfg}")
            print(f"Robot target: {robot_cfg.get('_target_', 'Not specified')}")
            print(f"CAN channel: {robot_cfg.get('channel', 'Not specified')}")
            
            # Check if this is being called from collect_data.py (teleop active)
            # If so, the YAM robot is already initialized by the teleop system
            # and we can't initialize it again due to resource conflicts
            print(f"⚠️  YAM robot may already be initialized by teleop system")
            print(f"   This is normal when called from collect_data.py")
            print(f"   YAM joint streaming will exit gracefully")
            print(f"   Joint data will be collected by the teleop system instead")
            raise RuntimeError("YAM robot already initialized by teleop system - cannot initialize twice")
            
        except Exception as e:
            print(f"✗ Failed to initialize YAM robot from config: {e}")
            print(f"  Error details: {type(e).__name__}: {e}")
            print("  This is expected when teleop is active - YAM robot is already in use")
            print("  YAM joint streaming will exit gracefully")
            print("  Joint data collection will be handled by the teleop system")
            raise RuntimeError(f"YAM robot not available: {e}")
        
    def _initialize_direct(self, channel: str):
        """Initialize the YAM robot directly using i2rt."""
        print(f"Initializing YAM robot on CAN channel: {channel}")
        
        # Check if CAN interface exists
        import subprocess
        try:
            result = subprocess.run(['ip', 'link', 'show'], capture_output=True, text=True)
            available_interfaces = [line.split(':')[1].strip() for line in result.stdout.split('\n') if 'can' in line.lower()]
            print(f"  Available CAN interfaces: {available_interfaces}")
            
            if not available_interfaces:
                print("  ⚠️  No CAN interfaces found. YAM robot may not be available.")
                print("  This is normal if YAM robot is not connected or powered on.")
                raise RuntimeError("No CAN interfaces available - YAM robot not connected")
                
        except Exception as e:
            print(f"  Could not check CAN interfaces: {e}")
        
        try:
            # Get YAM robot using i2rt system
            print(f"  Attempting to connect to YAM robot via i2rt...")
            self.robot = get_yam_robot(channel=channel)
            print(f"✓ Successfully connected to YAM robot")
            print(f"  CAN channel: {channel}")
            
            # Test reading joint positions
            test_joints = self.robot.get_joint_pos()
            print(f"  Current joint positions: {test_joints}")
            print(f"  Number of joints: {len(test_joints)}")
            
            # Also test get_observations
            try:
                obs = self.robot.get_observations()
                print(f"  Available observations: {list(obs.keys())}")
                if "joint_pos" in obs:
                    print(f"  Joint positions from observations: {obs['joint_pos']}")
            except Exception as e:
                print(f"  Note: get_observations() failed: {e}")
            
        except Exception as e:
            print(f"✗ Failed to connect to YAM robot: {e}")
            print(f"  Error details: {type(e).__name__}: {e}")
            print("  This is normal if:")
            print("    - YAM robot is not powered on")
            print("    - YAM robot is not connected")
            print("    - CAN interface is not configured")
            print("  Other data collection (cameras, Gello) will continue without YAM.")
            raise RuntimeError(f"YAM robot not available: {e}")
    
    def run(self):
        """Main streaming loop."""
        self.start_time = time.time()
        loop_duration = 1.0 / self.frequency
        
        # FPS tracking
        fps_counter = 0
        fps_start_time = time.time()
        fps_display_interval = int(self.frequency)  # Display every second
        
        if self.enable_recording:
            print(f"Recording session directory: {self.session_dir}")
            print(f"Recording joint positions to: {self.joint_positions_file}")
            print(f"Recording at {self.frequency} Hz")
            print("Press Ctrl+C to stop recording...")
        
        while self.is_running:
            try:
                # Check is_running flag more frequently for faster response
                if not self.is_running:
                    break
                    
                loop_start = time.time()
                
                # Additional check after potentially blocking operations
                if not self.is_running:
                    break
                
                # Read joint positions (try multiple methods)
                joint_positions = None
                try:
                    # Primary method: direct joint positions
                    if hasattr(self.robot, 'get_joint_pos'):
                        joint_positions = self.robot.get_joint_pos()
                    elif hasattr(self.robot, 'get_joint_state'):
                        joint_positions = self.robot.get_joint_state()
                    else:
                        raise AttributeError("Robot has no joint position method")
                except Exception as e1:
                    try:
                        # Fallback method: from observations
                        obs = self.robot.get_observations()
                        joint_positions = obs.get("joint_pos", np.array([]))
                        if len(joint_positions) == 0:
                            raise ValueError("No joint positions in observations")
                    except Exception as e2:
                        if self.is_running:  # Only print error if still running
                            print(f"Failed to read joints via both methods: {e1}, {e2}")
                        time.sleep(0.01)
                        if not self.is_running:
                            break
                        continue
                
                # Check again after potentially blocking operation
                if not self.is_running:
                    break
                
                capture_time = time.perf_counter_ns()
                
                if self.enable_recording:
                    self.joint_data.append(joint_positions.copy())
                    self.timestamps.append(capture_time)
                
                self.count += 1
                fps_counter += 1
                
                # Display FPS periodically
                if self.enable_recording and fps_counter % fps_display_interval == 0:
                    current_time = time.time()
                    elapsed_time = current_time - fps_start_time
                    if elapsed_time > 0:
                        avg_fps = fps_display_interval / elapsed_time
                        print(f"YAM   - Frames: {self.count}, FPS: {avg_fps:.1f}, Joints: {len(joint_positions)}")
                    fps_start_time = current_time
                
                # Control timing with interruptible sleep
                loop_end = time.time()
                sleep_time = loop_duration - (loop_end - loop_start)
                if sleep_time > 0:
                    # Break sleep into smaller chunks for better responsiveness
                    sleep_chunks = max(1, int(sleep_time / 0.001))  # 1ms chunks
                    chunk_sleep = sleep_time / sleep_chunks
                    for _ in range(sleep_chunks):
                        if not self.is_running:
                            break
                        time.sleep(chunk_sleep)
                
            except KeyboardInterrupt:
                print("\nKeyboard interrupt received, stopping...")
                self.is_running = False
                break
            except Exception as e:
                if self.is_running:  # Only print error if we're still supposed to be running
                    print(f"Error in main loop: {e}")
                time.sleep(0.01)
                if not self.is_running:
                    break
                continue
    
    def stop(self):
        """Clean up and save data."""
        self.is_running = False
        
        # Clean up ZMQ client connection if used
        if self.robot_client is not None:
            try:
                # ZMQClientRobot doesn't need explicit cleanup, but we can close the socket
                if hasattr(self.robot_client, 'close'):
                    self.robot_client.close()
                print("Closed ZMQ client connection")
            except Exception as e:
                print(f"Note: Error closing ZMQ client: {e}")
        
        # Calculate statistics
        elapsed_time = time.time() - self.start_time
        print(f"\n=== YAM JOINT STREAMING SUMMARY ===")
        print(f"  Processed {self.count} joint readings in {elapsed_time:.2f} seconds")
        if elapsed_time > 0:
            actual_freq = self.count / elapsed_time
            print(f"  Average frequency: {actual_freq:.2f} Hz (target: {self.frequency} Hz)")
        
        # Save recorded data
        if self.enable_recording and self.joint_data:
            print(f"\nSaving joint data... Recorded {len(self.joint_data)} samples.")
            
            # Convert to numpy arrays and save
            joint_array = np.array(self.joint_data)
            timestamp_array = np.array(self.timestamps)
            
            np.save(self.joint_positions_file, joint_array)
            np.save(self.timestamps_file, timestamp_array)
            
            print(f"\nYAM joint data saved to: {self.session_dir}")
            print(f"  Joint positions: {os.path.basename(self.joint_positions_file)} - Shape: {joint_array.shape}")
            print(f"  Timestamps: {os.path.basename(self.timestamps_file)} - Shape: {timestamp_array.shape}")
            
            # Show sample of joint data
            if len(joint_array) > 0:
                print(f"  Sample joint positions (first): {joint_array[0]}")
                if len(joint_array) > 1:
                    print(f"  Sample joint positions (last):  {joint_array[-1]}")
            
        elif self.enable_recording:
            print("No joint data was recorded.")
        
        print("YAM joint streaming stopped.")


def main(config_path: str = None, channel: str = "can0", frequency: float = 100.0, 
         output_dir: str = 'data/recordings', enable_recording: bool = True) -> None:
    """
    Start YAM robot joint position streaming.
    
    Args:
        config_path: Path to YAML config file (same as collect_data.py uses)
        channel: CAN channel for YAM robot communication (default: "can0")
        frequency: Sampling frequency in Hz (default: 100.0)
        output_dir: Directory to save joint position data
        enable_recording: Whether to record joint positions and timestamps
    """
    
    print("=" * 70)
    print("YAM JOINT POSITION STREAMER")
    print("=" * 70)
    
    if config_path:
        print(f"Initialization: Using config file: {config_path}")
        print("  (Same method as collect_data.py teleop)")
        if os.path.exists(config_path):
            print(f"  ✓ Config file exists and is accessible")
        else:
            print(f"  ⚠️  Config file does not exist: {config_path}")
    else:
        print(f"Initialization: Direct connection to CAN channel: {channel}")
        print("  (Fallback method)")
    
    print(f"Frequency: {frequency} Hz")
    print(f"Recording: {'Enabled' if enable_recording else 'Disabled'}")
    print("=" * 70)
    print()
    
    streamer = None
    try:
        streamer = YAMJointStreamer(
            config_path=config_path,
            channel=channel, 
            output_dir=output_dir, 
            frequency=frequency,
            enable_recording=enable_recording
        )
    except Exception as e:
        print(f"⚠️  YAM robot initialization failed: {e}")
        print("   This is a critical error. The YAM joint streaming process will exit.")
        print("   The main data collection script should detect this and shut down all other processes.")
        sys.exit(1) # Exit with error code
    
    def signal_handler(signum, frame):
        print(f"\nSignal {signum} received. Stopping YAM joint streaming...")
        streamer.is_running = False  # Set flag immediately for faster response
        streamer.stop()
        print("YAM joint streaming stopped.")
        # Force exit immediately - don't wait for cleanup
        os._exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)  # Also handle SIGTERM
    
    try:
        streamer.run()
    except Exception as e:
        print(f"Error during streaming: {e}")
    finally:
        if streamer:
            streamer.stop()


if __name__ == "__main__":
    tyro.cli(main)