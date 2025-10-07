#!/usr/bin/env python3
"""
Gello joint position streaming script.
Continuously reads and streams joint positions from the Gello robot to a file.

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
from typing import Optional

# Add gello_software to path
sys.path.append('/home/eyeballisticmissile/mike/dependencies/gello_software')
from gello.agents.gello_agent import PORT_CONFIG_MAP, DynamixelRobotConfig
from gello.robots.dynamixel import DynamixelRobot
from gello.utils.launch_utils import instantiate_from_dict
from omegaconf import OmegaConf


class GelloJointStreamer:
    """
    Streams joint positions from Gello robot to file with timestamps.
    Supports both YAML config-based and direct initialization.
    """
    def __init__(self, config_path: Optional[str] = None, port: str = "/dev/ttyUSB0", 
                 output_dir: str = 'data/recordings', frequency: float = 100.0, 
                 enable_recording: bool = True):
        self.is_running = True
        self.count = 0
        self.frequency = frequency
        self.enable_recording = enable_recording
        self.robot = None
        self.agent = None  # For cases where we use agent.act() instead
        self.config_path = config_path
        
        if enable_recording:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            self.session_dir = os.path.join(output_dir, f"gello_joints_{timestamp}")
            os.makedirs(self.session_dir, exist_ok=True)
            
            self.joint_positions_file = os.path.join(self.session_dir, 'gello_joint_positions.npy')
            self.timestamps_file = os.path.join(self.session_dir, 'gello_joint_timestamps.npy')
            
            self.joint_data = []
            self.timestamps = []
        
        # Initialize Gello robot
        if config_path:
            self._initialize_from_config(config_path)
        else:
            self._initialize_direct(port)
        
    def _initialize_from_config(self, config_path: str):
        """Initialize the Gello robot from a YAML config file (like launch_yaml.py)."""
        print(f"Initializing Gello robot from config: {config_path}")
        
        try:
            # Load configuration (following launch_yaml.py pattern)
            cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
            print(f"Loaded config: {config_path}")
            
            # Extract agent configuration (this contains the Gello setup)
            if "agent" not in cfg:
                raise ValueError("Config file must contain 'agent' section for Gello initialization")
            
            agent_cfg = cfg["agent"]
            print(f"Agent target: {agent_cfg.get('_target_', 'Not specified')}")
            
            # Create the agent (which initializes the Gello robot)
            agent = instantiate_from_dict(agent_cfg)
            
            # The GelloAgent contains the robot - extract it (stored as _robot)
            if hasattr(agent, '_robot'):
                self.robot = agent._robot
                print(f"✓ Successfully initialized Gello robot from config")
                print(f"  Config file: {config_path}")
                print(f"  Robot type: {type(self.robot).__name__}")
                print(f"  Number of DOFs: {self.robot.num_dofs()}")
                
                # Test reading joint positions
                test_joints = self.robot.get_joint_state()
                print(f"  Current joint positions: {test_joints}")
                
            else:
                # Alternative: use agent's act method which internally calls _robot.get_joint_state()
                print("Agent doesn't expose _robot directly, using agent.act() method")
                self.robot = None  # We'll use the agent directly
                self.agent = agent
                
                # Test reading joint positions via agent
                dummy_obs = {}  # GelloAgent.act() doesn't use obs
                test_joints = agent.act(dummy_obs)
                print(f"✓ Successfully initialized Gello robot from config (via agent)")
                print(f"  Config file: {config_path}")
                print(f"  Agent type: {type(agent).__name__}")
                print(f"  Current joint positions: {test_joints}")
                print(f"  Number of joints: {len(test_joints)}")
                
        except Exception as e:
            print(f"✗ Failed to initialize from config: {e}")
            print("  Available config examples:")
            print("    - dependencies/gello_software/configs/yam_active.yaml")
            print("    - dependencies/gello_software/configs/yam_passive.yaml")
            print("    - dependencies/gello_software/configs/yam_auto_generated.yaml")
            raise RuntimeError(f"Unable to initialize Gello robot from config: {e}")
    
    def _initialize_direct(self, port: str):
        """Initialize the Gello robot directly (legacy method)."""
        print(f"Initializing Gello robot directly on port: {port}")
        
        # Try to find port-specific configuration
        config = None
        if port in PORT_CONFIG_MAP:
            config = PORT_CONFIG_MAP[port]
            print(f"Using predefined configuration for port: {port}")
        else:
            # Use full device path if provided
            full_port_path = f"/dev/serial/by-id/{port}" if not port.startswith("/dev") else port
            if full_port_path in PORT_CONFIG_MAP:
                config = PORT_CONFIG_MAP[full_port_path]
                port = full_port_path
                print(f"Using predefined configuration for full path: {port}")
            else:
                print(f"No predefined configuration found for port {port}")
                # Use YAM configuration as default (6 joints + gripper)
                config = DynamixelRobotConfig(
                    joint_ids=(1, 2, 3, 4, 5, 6),
                    joint_offsets=[
                        0 * np.pi,
                        2 * np.pi / 2,
                        4 * np.pi / 2,
                        6 * np.pi / 6,
                        5 * np.pi / 3,
                        2 * np.pi / 2,
                    ],
                    joint_signs=(1, -1, -1, -1, 1, 1),
                    gripper_config=(7, -30, 24),
                )
                print("Using default YAM-style Gello configuration")
        
        try:
            self.robot = config.make_robot(port=port)
            print(f"✓ Successfully connected to Gello robot")
            print(f"  Port: {port}")
            print(f"  Number of DOFs: {self.robot.num_dofs()}")
            
            # Test reading joint positions
            test_joints = self.robot.get_joint_state()
            print(f"  Current joint positions: {test_joints}")
            
        except Exception as e:
            print(f"✗ Failed to connect to Gello robot: {e}")
            print("  Attempting to use fake robot for testing...")
            try:
                # Try with fake robot for testing
                self.robot = DynamixelRobot(
                    joint_ids=config.joint_ids,
                    joint_offsets=list(config.joint_offsets),
                    real=False,  # Use fake robot
                    joint_signs=list(config.joint_signs),
                    port=port,
                    gripper_config=config.gripper_config,
                )
                print("✓ Using fake Gello robot for testing")
            except Exception as e2:
                print(f"✗ Failed to create fake robot: {e2}")
                raise RuntimeError("Unable to initialize Gello robot")
    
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
                
                # Read joint positions (handle both robot and agent cases)
                if self.robot is not None:
                    joint_positions = self.robot.get_joint_state()
                elif self.agent is not None:
                    # Use agent's act method (GelloAgent.act() calls _robot.get_joint_state() internally)
                    joint_positions = self.agent.act({})
                else:
                    raise RuntimeError("Neither robot nor agent is available")
                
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
                        print(f"GELLO - Frames: {self.count}, FPS: {avg_fps:.1f}, Joints: {len(joint_positions)}")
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
        
        # Calculate statistics
        elapsed_time = time.time() - self.start_time
        print(f"\n=== GELLO JOINT STREAMING SUMMARY ===")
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
            
            print(f"\nGello joint data saved to: {self.session_dir}")
            print(f"  Joint positions: {os.path.basename(self.joint_positions_file)} - Shape: {joint_array.shape}")
            print(f"  Timestamps: {os.path.basename(self.timestamps_file)} - Shape: {timestamp_array.shape}")
            
            # Show sample of joint data  
            if len(joint_array) > 0:
                print(f"  Sample joint positions (first): {joint_array[0]}")
                if len(joint_array) > 1:
                    print(f"  Sample joint positions (last):  {joint_array[-1]}")
            
        elif self.enable_recording:
            print("No joint data was recorded.")
        
        print("Gello joint streaming stopped.")


def main(config_path: Optional[str] = None, port: str = "/dev/ttyUSB0", 
         frequency: float = 100.0, output_dir: str = 'data/recordings', 
         enable_recording: bool = True) -> None:
    """
    Start Gello joint position streaming.
    
    Args:
        config_path: Optional path to YAML config file (like launch_yaml.py uses)
        port: Serial port for Gello robot (used only if config_path not provided)
        frequency: Sampling frequency in Hz (default: 100.0)
        output_dir: Directory to save joint position data
        enable_recording: Whether to record joint positions and timestamps
    """
    
    print("=" * 70)
    print("GELLO JOINT POSITION STREAMER")
    print("=" * 70)
    
    if config_path:
        print(f"Initialization: Using config file: {config_path}")
        print("  This follows the same pattern as launch_yaml.py")
    else:
        print(f"Initialization: Direct connection to port: {port}")
        print("  For config-based init, use --config_path argument")
    
    print(f"Frequency: {frequency} Hz")
    print(f"Recording: {'Enabled' if enable_recording else 'Disabled'}")
    print("=" * 70)
    print()
    
    # Show available configs if none specified
    if not config_path:
        print("Available config files for --config_path:")
        config_dir = Path("/home/eyeballisticmissile/mike/dependencies/gello_software/configs")
        for config_file in config_dir.glob("yam_*.yaml"):
            print(f"  {config_file}")
        print()
    
    streamer = GelloJointStreamer(
        config_path=config_path,
        port=port, 
        output_dir=output_dir, 
        frequency=frequency,
        enable_recording=enable_recording
    )
    
    def signal_handler(signum, frame):
        print(f"\nSignal {signum} received. Stopping Gello joint streaming...")
        streamer.is_running = False  # Set flag immediately for faster response
        streamer.stop()
        print("Gello joint streaming stopped.")
        # Force exit immediately - don't wait for cleanup
        os._exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)  # Also handle SIGTERM
    
    try:
        streamer.run()
    except Exception as e:
        print(f"Error during streaming: {e}")
        streamer.stop()


if __name__ == "__main__":
    tyro.cli(main)