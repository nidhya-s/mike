#!/usr/bin/env python3
"""
Combined camera data collection script that runs all three camera streams concurrently.
- Exo camera (RealSense D405)  
- Left wrist camera (OAK-D)
- Right wrist camera (OAK-D)

Uses subprocess to run each collection script in separate processes.
Video conversion is handled separately using convert_videos.py script.
"""

import warnings
import tyro
import time
import os
import signal
from datetime import datetime
import sys
import subprocess
from pathlib import Path
import glob
import threading
import numpy as np
import atexit
import zmq.error

# Add gello_software to path for teleop functionality
sys.path.append('/home/eyeballisticmissile/mike/dependencies/gello_software')
from omegaconf import OmegaConf
from gello.utils.launch_utils import instantiate_from_dict, move_to_start_position
from gello.utils.control_utils import run_control_loop, SaveInterface


class JointDataSaveInterface(SaveInterface):
    """Custom SaveInterface that handles joint data collection for both Gello and YAM robots."""
    
    def __init__(self, output_dir: str, gello_joints_dir: str, yam_joints_dir: str, robot):
        super().__init__(output_dir)
        self.gello_joints_dir = gello_joints_dir
        self.yam_joints_dir = yam_joints_dir
        self.robot = robot  # The teleop robot (Bimanual, ZMQClient, etc.)
        self.gello_joint_data = []
        self.yam_joint_data = []
        self.gello_timestamps = []
        self.yam_timestamps = []
        
        print(f"JointDataSaveInterface initialized:")
        print(f"  Gello joints dir: {gello_joints_dir}")
        print(f"  YAM joints dir: {yam_joints_dir}")
    
    def save_data(self, obs, action, reward, done, info):
        """Override save_data to collect joint information directly from the robot."""
        # Call parent save_data first
        super().save_data(obs, action, reward, done, info)
        
        # Get joint data directly from the robot object
        # Note: In the teleop setup, the 'left' robot is the leader (Gello)
        # and the 'right' robot is the follower (YAM), even in a single-arm setup.
        
        try:
            # For BimanualRobot or ZMQClientRobot, we might access sub-robots
            if hasattr(self.robot, 'left_robot') and hasattr(self.robot, 'right_robot'):
                gello_robot = self.robot.left_robot
                yam_robot = self.robot.right_robot
            elif hasattr(self.robot, 'get_joint_state'): # Direct hardware or single robot
                 # This assumes a structure where the client directly exposes joint states
                 # which might need adjustment based on the exact robot client implementation.
                 # For now, we assume the main robot object can provide both states.
                 all_joints = self.robot.get_joint_state()
                 # This part is tricky without knowing the exact structure of `all_joints`.
                 # We'll assume for now the primary interface can get both.
                 # A more robust solution might require inspecting the robot type.
                 gello_joints = all_joints # Placeholder
                 yam_joints = all_joints # Placeholder, this needs to be fixed
            else:
                 # Fallback for robot clients that might have a different structure
                 # This part is speculative and depends on the ZMQClientRobot implementation
                 gello_joints = self.robot.get_obs().get('gello_joints', [])
                 yam_joints = self.robot.get_obs().get('yam_joints', [])

            # Get Gello (leader) joint data
            if 'gello_robot' in locals() and hasattr(gello_robot, 'get_joint_state'):
                gello_joints = gello_robot.get_joint_state()
                self.gello_joint_data.append(gello_joints.copy())
                self.gello_timestamps.append(time.time())

            # Get YAM (follower) joint data
            if 'yam_robot' in locals() and hasattr(yam_robot, 'get_joint_state'):
                yam_joints = yam_robot.get_joint_state()
                self.yam_joint_data.append(yam_joints.copy())
                self.yam_timestamps.append(time.time())

        except Exception as e:
            print(f"Warning: Could not collect joint data in SaveInterface: {e}")
    
    def finalize(self):
        """Save collected joint data to files."""
        print("Finalizing joint data collection...")
        
        # Save Gello joint data
        if self.gello_joint_data:
            gello_joints_file = os.path.join(self.gello_joints_dir, "gello_joints.npy")
            gello_timestamps_file = os.path.join(self.gello_joints_dir, "gello_joints_timestamps.npy")
            
            np.save(gello_joints_file, np.array(self.gello_joint_data))
            np.save(gello_timestamps_file, np.array(self.gello_timestamps))
            
            print(f"✓ Saved {len(self.gello_joint_data)} Gello joint samples to {gello_joints_file}")
            print(f"✓ Saved {len(self.gello_timestamps)} Gello timestamps to {gello_timestamps_file}")
        else:
            print("⚠️  No Gello joint data collected")
        
        # Save YAM joint data
        if self.yam_joint_data:
            yam_joints_file = os.path.join(self.yam_joints_dir, "yam_joints.npy")
            yam_timestamps_file = os.path.join(self.yam_joints_dir, "yam_joints_timestamps.npy")
            
            np.save(yam_joints_file, np.array(self.yam_joint_data))
            np.save(yam_timestamps_file, np.array(self.yam_timestamps))
            
            print(f"✓ Saved {len(self.yam_joint_data)} YAM joint samples to {yam_joints_file}")
            print(f"✓ Saved {len(self.yam_timestamps)} YAM timestamps to {yam_timestamps_file}")
        else:
            print("⚠️  No YAM joint data collected")
        
        # Call parent finalize
        super().finalize()

# Global variables for teleop cleanup (copied from launch_yaml.py)
teleop_active_threads = []
teleop_active_servers = []
teleop_cleanup_in_progress = False


class DataCollectionManager:
    """Manages concurrent data collection from multiple cameras and teleoperation."""
    
    def __init__(self):
        self.processes = []
        self.shutdown_requested = False
        
        # Teleop-related variables (following launch_yaml.py pattern)
        self.teleop_thread = None
        self.teleop_env = None
        self.teleop_agent = None
        self.teleop_robot = None
        self.teleop_cfg = None  # Config for smoothing_alpha access
    
    def signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully by setting a flag."""
        if self.shutdown_requested:
            # If shutdown is already in progress, force exit
            print("\nShutdown already in progress. Forcing exit...")
            os._exit(1)
        print(f"\nReceived signal {signum}. Requesting graceful shutdown...")
        self.shutdown_requested = True

    def _cleanup_teleop(self):
        """Clean up resources before exit (exact copy from launch_yaml.py)."""
        global teleop_cleanup_in_progress, teleop_active_servers, teleop_active_threads
        if teleop_cleanup_in_progress:
            return
        teleop_cleanup_in_progress = True

        print("Cleaning up resources...")
        for server in teleop_active_servers:
            try:
                if hasattr(server, "close"):
                    server.close()
            except Exception as e:
                print(f"Error closing server: {e}")

        for thread in teleop_active_threads:
            if thread.is_alive():
                thread.join(timeout=2)

        print("Cleanup completed.")

    def _setup_teleop(self, left_config_path: str, right_config_path: str = None, 
                     smoothing_alpha: float = 0.8) -> bool:
        """
        Set up teleoperation system (exact copy from launch_yaml.py).
        
        Args:
            left_config_path: Path to left arm config file
            right_config_path: Path to right arm config file (for bimanual, optional)
            smoothing_alpha: Smoothing factor for control
            
        Returns:
            bool: True if setup successful, False otherwise
        """
        global teleop_active_threads, teleop_active_servers
        
        try:
            print("Setting up teleoperation system...")
            
            bimanual = right_config_path is not None
            
            # Load configs (exact copy from launch_yaml.py)
            left_cfg = OmegaConf.to_container(
                OmegaConf.load(left_config_path), resolve=True
            )
            if bimanual:
                right_cfg = OmegaConf.to_container(
                    OmegaConf.load(right_config_path), resolve=True
                )
            
            # Create agent (exact copy from launch_yaml.py)
            if bimanual:
                from gello.agents.agent import BimanualAgent
                agent = BimanualAgent(
                    agent_left=instantiate_from_dict(left_cfg["agent"]),
                    agent_right=instantiate_from_dict(right_cfg["agent"]),
                )
            else:
                agent = instantiate_from_dict(left_cfg["agent"])
            
            # Create robot(s) (exact copy from launch_yaml.py)
            left_robot_cfg = left_cfg["robot"]
            if isinstance(left_robot_cfg.get("config"), str):
                left_robot_cfg["config"] = OmegaConf.to_container(
                    OmegaConf.load(left_robot_cfg["config"]), resolve=True
                )
            
            left_robot = instantiate_from_dict(left_robot_cfg)
            
            if bimanual:
                from gello.robots.robot import BimanualRobot
                right_robot_cfg = right_cfg["robot"]
                if isinstance(right_robot_cfg.get("config"), str):
                    right_robot_cfg["config"] = OmegaConf.to_container(
                        OmegaConf.load(right_robot_cfg["config"]), resolve=True
                    )
                right_robot = instantiate_from_dict(right_robot_cfg)
                robot = BimanualRobot(left_robot, right_robot)
                # For bimanual, use the left config for general settings (hz, etc.)
                cfg = left_cfg
            else:
                robot = left_robot
                cfg = left_cfg
            
            # Handle different robot types (exact copy from launch_yaml.py)
            if hasattr(robot, "serve"):  # MujocoRobotServer or ZMQServerRobot
                print("Starting robot server...")
                from gello.env import RobotEnv
                from gello.zmq_core.robot_node import ZMQClientRobot
                
                # Get server configuration
                server_port = cfg["robot"].get("port", 5556)
                server_host = cfg["robot"].get("host", "127.0.0.1")
                
                # Start server in background (non-daemon for proper cleanup)
                server_thread = threading.Thread(target=robot.serve, daemon=False)
                server_thread.start()
                
                # Track for cleanup (use global variables like launch_yaml.py)
                teleop_active_threads.append(server_thread)
                teleop_active_servers.append(robot)
                
                # Wait for server to be ready
                print(f"Waiting for server to start on {server_host}:{server_port}...")
                self._wait_for_teleop_server_ready(server_port, server_host)
                print("Server ready!")
                
                # Create client to communicate with server using port and host from config
                robot_client = ZMQClientRobot(port=server_port, host=server_host)
                
            else:  # Direct robot (hardware)
                from gello.env import RobotEnv
                from gello.zmq_core.robot_node import ZMQClientRobot, ZMQServerRobot
                
                # Get server configuration (use a different default port for hardware)
                hardware_port = cfg.get("hardware_server_port", 6001)
                hardware_host = "127.0.0.1"
                
                # Create ZMQ server for the hardware robot
                server = ZMQServerRobot(robot, port=hardware_port, host=hardware_host)
                server_thread = threading.Thread(target=server.serve, daemon=False)
                server_thread.start()
                
                # Track for cleanup (use global variables like launch_yaml.py)
                teleop_active_threads.append(server_thread)
                teleop_active_servers.append(server)
                
                # Wait for server to be ready
                print(f"Waiting for hardware server to start on {hardware_host}:{hardware_port}...")
                self._wait_for_teleop_server_ready(hardware_port, hardware_host)
                print("Hardware server ready!")
                
                # Create client to communicate with hardware
                robot_client = ZMQClientRobot(port=hardware_port, host=hardware_host)
            
            # Create RobotEnv (exact copy from launch_yaml.py)
            env = RobotEnv(robot_client, control_rate_hz=cfg.get("hz", 30))
            
            # Move robot to start_joints position if specified in config (exact copy from launch_yaml.py)
            if bimanual:
                move_to_start_position(env, bimanual, left_cfg, right_cfg)
            else:
                move_to_start_position(env, bimanual, left_cfg)
            
            # Store for later use
            self.teleop_env = env
            self.teleop_agent = agent
            self.teleop_robot = robot
            self.teleop_cfg = cfg  # Store config for smoothing_alpha access
            
            print(f"Launching robot: {robot.__class__.__name__}, agent: {agent.__class__.__name__}")
            print(f"Control loop: {cfg.get('hz', 30)} Hz")
            print(f"✓ Teleop setup successful")
            print(f"  Robot type: {type(robot)}")
            print(f"  Agent type: {type(agent)}") 
            print(f"  Env type: {type(env)}")
            print(f"  Config Hz: {cfg.get('hz', 30)}")
            
            # Verify the stored variables
            print(f"✓ Stored variables verification:")
            print(f"  self.teleop_env: {self.teleop_env}")
            print(f"  self.teleop_agent: {self.teleop_agent}")
            print(f"  self.teleop_robot: {self.teleop_robot}")
            print(f"  self.teleop_cfg available: {self.teleop_cfg is not None}")
            
            return True
            
        except Exception as e:
            print(f"✗ Failed to setup teleoperation: {e}")
            self._cleanup_teleop()
            return False
    
    def _wait_for_teleop_server_ready(self, port, host="127.0.0.1", timeout_seconds=5):
        """Wait for ZMQ server to be ready (exact copy from launch_yaml.py)."""
        from gello.zmq_core.robot_node import ZMQClientRobot
        
        attempts = int(timeout_seconds * 10)  # 0.1s intervals
        for attempt in range(attempts):
            try:
                client = ZMQClientRobot(port=port, host=host)
                time.sleep(0.1)
                return True
            except (zmq.error.ZMQError, Exception):
                time.sleep(0.1)
            finally:
                if "client" in locals():
                    client.close()
                time.sleep(0.1)
                if attempt == attempts - 1:
                    raise RuntimeError(
                        f"Server failed to start on {host}:{port} within {timeout_seconds} seconds"
                    )
        return False
    
    def _run_teleop_control_loop(self, smoothing_alpha: float = 0.8, output_dir: str = None):
        """Run the teleoperation control loop with integrated joint data collection."""
        print(f"_run_teleop_control_loop called with thread: {threading.current_thread().name}")
        print(f"self.teleop_env: {self.teleop_env}")
        print(f"self.teleop_agent: {self.teleop_agent}")
        print(f"self.teleop_robot: {self.teleop_robot}")
        print(f"self.teleop_cfg: {self.teleop_cfg}")
        
        if self.teleop_env is None or self.teleop_agent is None:
            print("✗ Cannot start teleop: env or agent not initialized")
            print(f"  teleop_env is None: {self.teleop_env is None}")
            print(f"  teleop_agent is None: {self.teleop_agent is None}")
            return
        
        print("Starting teleoperation control loop with integrated joint data collection...")
        print(f"teleop_env type: {type(self.teleop_env)}")
        print(f"teleop_agent type: {type(self.teleop_agent)}")
        print(f"teleop_cfg available: {self.teleop_cfg is not None}")
        
        try:
            # Set up joint data collection directories
            import time
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            gello_joints_dir = os.path.join(output_dir, f"gello_joints_{timestamp}")
            yam_joints_dir = os.path.join(output_dir, f"yam_joints_{timestamp}")
            os.makedirs(gello_joints_dir, exist_ok=True)
            os.makedirs(yam_joints_dir, exist_ok=True)
            
            # Initialize joint data storage
            gello_joint_data = []
            yam_joint_data = []
            gello_timestamps = []
            yam_timestamps = []
            
            print(f"Joint data collection directories created:")
            print(f"  Gello joints: {gello_joints_dir}")
            print(f"  YAM joints: {yam_joints_dir}")
            
            # Create custom SaveInterface for joint data collection
            save_interface = JointDataSaveInterface(
                output_dir=output_dir,
                gello_joints_dir=gello_joints_dir,
                yam_joints_dir=yam_joints_dir,
                robot=self.teleop_robot # Pass the robot object to the SaveInterface
            )
            print("✓ JointDataSaveInterface created for joint data collection")
            
            # Get smoothing_alpha from config if available (exact copy from launch_yaml.py)
            config_smoothing_alpha = self.teleop_cfg.get("smoothing_alpha", None) if self.teleop_cfg else None
            final_smoothing_alpha = config_smoothing_alpha if config_smoothing_alpha is not None else smoothing_alpha
            print(f"Using smoothing_alpha: {final_smoothing_alpha} (from {'config' if config_smoothing_alpha is not None else 'parameter'})")
            
            print("About to call run_control_loop...")
            print(f"Calling with parameters:")
            print(f"  env: {self.teleop_env}")
            print(f"  agent: {self.teleop_agent}")
            print(f"  save_interface: {save_interface}")
            print(f"  smoothing_alpha: {final_smoothing_alpha}")
            
            # Test if we can get an observation before starting the loop
            try:
                test_obs = self.teleop_env.get_obs()
                print(f"✓ Successfully got initial observation: {type(test_obs)}")
            except Exception as e:
                print(f"✗ Failed to get initial observation: {e}")
                return
            
            # Test if we can get an action from the agent
            try:
                test_action = self.teleop_agent.act(test_obs)
                print(f"✓ Successfully got action from agent: {type(test_action)}")
            except Exception as e:
                print(f"✗ Failed to get action from agent: {e}")
                return
            
            # Run main control loop with SaveInterface for joint data collection
            run_control_loop(self.teleop_env, self.teleop_agent, save_interface, smoothing_alpha=final_smoothing_alpha)
            print("run_control_loop completed normally")
            
        except Exception as e:
            if not self.shutdown_requested:  # Don't show error if we requested shutdown
                print(f"Teleoperation control loop error: {e}")
                import traceback
                print(f"Full traceback:")
                traceback.print_exc()
        finally:
            print("Teleoperation control loop stopped.")
        

    def collect_data(self, 
                    fps: int = 30,
                    exo_width: int = 640,
                    exo_height: int = 480,
                    output_dir: str = 'recordings',
                    config_path: str = None,
                    enable_teleop: bool = True,
                    teleop_smoothing_alpha: float = 0.8):
        """
        Run all camera collection concurrently using subprocess and teleoperation with joint data collection.
        Follows launch_yaml.py pattern: ONE robot instance handles both control and data collection.
        
        Args:
            fps: Frame rate for all cameras
            exo_width: Width for exo camera (RealSense D405)
            exo_height: Height for exo camera (RealSense D405) 
            wrist_resolution: Resolution for wrist cameras ("720p" or "1080p")
            output_dir: Base output directory for data collection
            config_path: Path to unified config file (contains both Gello and YAM setup for teleoperation)
            enable_teleop: Enable teleoperation control loop with joint data collection (Gello controls YAM)
            teleop_smoothing_alpha: Smoothing factor for teleoperation control
        """
        # Signal handlers are already registered in main() following launch_yaml.py pattern
        
        # Setup teleoperation if enabled (must be done before data collection)
        # Following launch_yaml.py pattern: single robot instance for control + data collection
        if enable_teleop:
            if not config_path:
                print("❌ Teleoperation enabled but no config_path provided")
                print("   Provide --config_path with a YAML file containing both Gello and YAM configuration")
                return 1
                
            print("=" * 70)
            print("TELEOPERATION SETUP (Gello -> YAM) + JOINT DATA COLLECTION")
            print("Following launch_yaml.py pattern - single robot instance")
            print("=" * 70)
            
            teleop_success = self._setup_teleop(
                left_config_path=config_path,
                right_config_path=None,  # Single config only
                smoothing_alpha=teleop_smoothing_alpha
            )
            
            if not teleop_success:
                print("❌ Failed to setup teleoperation, aborting data collection")
                # Trigger the main signal handler to kill all processes and exit
                self.signal_handler(signal.SIGTERM, None)
                return 1
                
            # Start teleop control loop in background thread with data collection
            teleop_output_dir = output_dir  # Pass main output dir for joint data collection
            print(f"Creating teleop thread...")
            print(f"  About to create thread with manager instance: {id(self)}")
            print(f"  Manager's teleop_env: {self.teleop_env}")
            print(f"  Manager's teleop_agent: {self.teleop_agent}")
            
            self.teleop_thread = threading.Thread(
                target=self._run_teleop_control_loop,
                args=(teleop_smoothing_alpha, teleop_output_dir),
                daemon=False
            )
            print(f"Starting teleop thread...")
            self.teleop_thread.start()
            
            print("✓ Teleoperation control loop started")
            print("  Gello robot is now controlling YAM robot")
            time.sleep(2)  # Give teleop time to stabilize
        
        # Create output directories for cameras only
        # Joint data is handled automatically by teleop control loop (launch_yaml.py pattern)
        exo_output_dir = os.path.join(output_dir, 'exo_camera')
        left_output_dir = os.path.join(output_dir, 'left_wrist')
        right_output_dir = os.path.join(output_dir, 'right_wrist')
        
        Path(exo_output_dir).mkdir(parents=True, exist_ok=True)
        Path(left_output_dir).mkdir(parents=True, exist_ok=True)
        Path(right_output_dir).mkdir(parents=True, exist_ok=True)
        
        # Create output directories for joint data
        gello_output_dir = os.path.join(output_dir, 'gello_joints')
        yam_output_dir = os.path.join(output_dir, 'yam_joints')
        Path(gello_output_dir).mkdir(parents=True, exist_ok=True)
        Path(yam_output_dir).mkdir(parents=True, exist_ok=True)
        
        print("=" * 70)
        print("CONCURRENT DATA COLLECTION: CAMERAS + JOINT STREAMING + TELEOP")
        print("Joint data collected by separate processes (gello_joint_stream.py and yam_joint_stream.py)")
        print("=" * 70)
        
        # Show teleop status
        if enable_teleop:
            print(f"🎮 Teleoperation + Joint Data Collection: ACTIVE")
            print(f"   Config: {config_path}")
            print(f"   Smoothing: {teleop_smoothing_alpha}")
            print(f"   Joint data: Handled by SaveInterface in control loop")
            print()
        
        print(f"📹 Camera streams (subprocess):")
        print(f"  Exo camera (RealSense D405): {exo_width}x{exo_height}@{fps}fps")
        print(f"  Left wrist camera (OAK-D): {fps}fps")
        print(f"  Right wrist camera (OAK-D): {fps}fps")
        print()
        
        print(f"🦾 Joint data collection (separate processes):")
        if enable_teleop:
            print(f"  Gello joints: Handled by gello_joint_stream.py subprocess")
            print(f"  YAM joints: Handled by yam_joint_stream.py subprocess")
            print(f"  Joint data saved automatically with timestamps")
        else:
            print(f"  Joint collection: DISABLED (teleop disabled)")
        print()
            
        print(f"📁 Output directories:")
        print(f"  Exo camera: {exo_output_dir}")
        print(f"  Left wrist: {left_output_dir}")
        print(f"  Right wrist: {right_output_dir}")
        if enable_teleop:
            print(f"  Gello joints: {output_dir}/gello_joints_TIMESTAMP/")
            print(f"  YAM joints: {output_dir}/yam_joints_TIMESTAMP/")
        print("=" * 70)
        
        if enable_teleop:
            print("🎮 TELEOP ACTIVE: Gello is controlling YAM robot")
            print("   Move the Gello robot to control YAM and collect data!")
        print("\nPress Ctrl+C to stop collection gracefully...")
        print()
        
        try:
            # Get the directory where the scripts are located
            script_dir = os.path.dirname(os.path.abspath(__file__))
            exo_script = os.path.join(script_dir, 'exo_camera_stream.py')
            left_script = os.path.join(script_dir, 'wrist_left_camera_stream.py')
            right_script = os.path.join(script_dir, 'wrist_right_camera_stream.py')
            gello_script = os.path.join(script_dir, 'gello_joint_stream.py')
            yam_script = os.path.join(script_dir, 'yam_joint_stream.py')
            
            # Start all processes simultaneously to minimize timing differences
            # This includes cameras AND joint streaming
            process_count = 5  # 3 cameras + 2 joint streams
            print(f"Starting {process_count} data collection processes simultaneously...")
            start_time = time.time()
            
            # Start all processes as quickly as possible
            exo_process = subprocess.Popen([
                sys.executable, exo_script,
                '--fps', str(fps),
                '--width', str(exo_width),
                '--height', str(exo_height),
                '--output_dir', exo_output_dir,
                '--enable_recording'
            ], cwd=os.getcwd())
            
            left_process = subprocess.Popen([
                sys.executable, left_script,
                '--fps', str(fps),
                '--output_dir', left_output_dir,
                '--enable_recording'
            ], cwd=os.getcwd())
            
            right_process = subprocess.Popen([
                sys.executable, right_script,
                '--fps', str(fps),
                '--output_dir', right_output_dir,
                '--enable_recording'
            ], cwd=os.getcwd())
            
            # Joint data collection is now handled by separate subprocesses
            gello_process = None
            yam_process = None
            if enable_teleop:
                print("Joint data collection: Handled by separate subprocesses")
                process_count = 5  # 3 cameras + 2 joint streams
                
                gello_process = subprocess.Popen([
                    sys.executable, gello_script,
                    '--output_dir', gello_output_dir,
                    '--config_path', config_path,
                    '--enable_recording'
                ], cwd=os.getcwd())
                
                yam_process = subprocess.Popen([
                    sys.executable, yam_script,
                    '--output_dir', yam_output_dir,
                    '--config_path', config_path,
                    '--enable_recording'
                ], cwd=os.getcwd())
                
            else:
                print("Joint streaming disabled (teleop disabled)")
                process_count = 3  # 3 cameras only
            
            processes_start_time = time.time()
            startup_duration = (processes_start_time - start_time) * 1000  # Convert to milliseconds
            print(f"All processes started in {startup_duration:.1f}ms")
            
            # Store all processes for signal handler
            self.processes = [exo_process, left_process, right_process]
            if gello_process is not None:
                self.processes.append(gello_process)
            if yam_process is not None:
                self.processes.append(yam_process)
            
            print("Process monitoring started:")
            print(f"  Exo camera (RealSense D405) PID: {exo_process.pid}")
            print(f"  Left wrist camera (OAK-D) PID: {left_process.pid}")
            print(f"  Right wrist camera (OAK-D) PID: {right_process.pid}")
            
            if enable_teleop:
                print(f"  Gello joint streamer PID: {gello_process.pid}")
                print(f"  YAM joint streamer PID: {yam_process.pid}")
                print(f"  Teleop control loop: Running in main process")
            else:
                print(f"  Joint data collection: Disabled (teleop disabled)")
            
            print(f"\nAll {process_count} processes should now be recording simultaneously!")
            if enable_teleop:
                print("Teleop is active for robot control and joint data collection.")
            print("Press Ctrl+C to stop recording gracefully...")
            
            # Monitor all processes 
            try:
                while not self.shutdown_requested:
                    # Check for failures and set shutdown flag
                    if self._check_for_process_failures(exo_process, left_process, right_process, gello_process, yam_process, enable_teleop):
                        self.shutdown_requested = True
                        continue # Go to top of loop, which will now exit

                    # Check if all processes completed successfully
                    if self._check_for_process_completion(exo_process, left_process, right_process, gello_process, yam_process, enable_teleop):
                        print("All data collection processes have completed successfully.")
                        self.shutdown_requested = True
                        continue

                    time.sleep(0.5)
            finally:
                # This block runs regardless of how the loop exits (success, error, or interrupt)
                print("\nExited monitoring loop. Initiating shutdown sequence...")
                self._shutdown(exo_process, left_process, right_process, gello_process, yam_process)

        except Exception as e:
            print(f"Error during data collection: {e}")
            # Ensure shutdown is called even if an error happens before the loop
            self._shutdown(
                locals().get("exo_process"), locals().get("left_process"), locals().get("right_process"),
                locals().get("gello_process"), locals().get("yam_process")
            )
            return 1
                
        # Final summary message is part of shutdown now
        return 0

    def _shutdown(self, exo_process, left_process, right_process, gello_process, yam_process):
        """A unified shutdown sequence for all processes and teleop."""
        print("Starting unified shutdown...")
        all_processes = [p for p in [exo_process, left_process, right_process, gello_process, yam_process] if p is not None]

        # 1. Gracefully terminate all subprocesses
        print("Attempting graceful shutdown of subprocesses (sending SIGTERM)...")
        for process in all_processes:
            if process.poll() is None:
                try:
                    process.terminate()
                except OSError as e:
                    print(f"Error terminating process {process.pid}: {e}")
        
        # Wait for them to die
        print("Waiting up to 5 seconds for processes to terminate...")
        for _ in range(50):
            if all(p.poll() is not None for p in all_processes):
                break
            time.sleep(0.1)

        # 2. Force kill any remaining processes
        still_alive = [p for p in all_processes if p.poll() is None]
        if still_alive:
            print(f"Force killing {len(still_alive)} remaining processes (sending SIGKILL)...")
            for process in still_alive:
                try:
                    process.kill()
                except OSError as e:
                    print(f"Error killing process {process.pid}: {e}")
        
        # 3. Clean up teleop resources
        print("Cleaning up teleoperation resources...")
        self._cleanup_teleop()
        
        # 4. Final report
        print("\n--- Shutdown Complete ---")
        print("Final process exit codes:")
        
        def get_code(p):
            return p.poll() if p else 'N/A'

        print(f"  Exo camera:          {get_code(exo_process)}")
        print(f"  Left wrist camera:   {get_code(left_process)}")
        print(f"  Right wrist camera:  {get_code(right_process)}")
        print(f"  Gello joint streamer: {get_code(gello_process)}")
        print(f"  YAM joint streamer:   {get_code(yam_process)}")
        print("-------------------------\n")


    def _check_for_process_failures(self, exo_process, left_process, right_process, gello_process, yam_process, enable_teleop) -> bool:
        """Checks if any running process has exited with an error. Returns True if failure detected."""
        processes = {
            "Exo camera": exo_process,
            "Left wrist camera": left_process,
            "Right wrist camera": right_process,
        }
        if enable_teleop:
            processes["Gello joint streamer"] = gello_process
            processes["YAM joint streamer"] = yam_process

        for name, process in processes.items():
            if process and process.poll() is not None and process.returncode != 0:
                print(f"\n⚠️  CRITICAL FAILURE DETECTED: Process '{name}' exited with error code {process.returncode}.")
                return True
        
        if enable_teleop and self.teleop_thread and not self.teleop_thread.is_alive():
             print(f"\n⚠️  CRITICAL FAILURE DETECTED: Teleoperation thread died unexpectedly.")
             return True

        return False

    def _check_for_process_completion(self, exo_process, left_process, right_process, gello_process, yam_process, enable_teleop) -> bool:
        """Checks if all relevant processes have completed successfully. Returns True if complete."""
        all_procs = [exo_process, left_process, right_process]
        if enable_teleop:
            all_procs.extend([gello_process, yam_process])
        
        return all(p.poll() == 0 for p in all_procs if p is not None)

def main(fps: int = 30,
         exo_width: int = 640,
         exo_height: int = 480,
         wrist_resolution: str = "720p",
         output_dir: str = 'data/recordings',
         config_path: str = None,
         enable_teleop: bool = True,
         teleop_smoothing_alpha: float = 0.8):
    """
    Main entry point for concurrent camera data collection with teleoperation and joint data collection.
    Follows launch_yaml.py pattern: single robot instance handles both control and joint data collection.
    
    Note: Video conversion is handled separately using convert_videos.py script.
    
    Args:
        fps: Frame rate for all cameras (default: 30)
        exo_width: Width for exo camera RealSense D405 (default: 640)
        exo_height: Height for exo camera RealSense D405 (default: 480)
        wrist_resolution: Resolution for wrist OAK-D cameras (default: "720p")
        output_dir: Base output directory for data collection (default: 'data/recordings')
        config_path: Path to unified config file (contains both Gello and YAM setup for teleoperation)
        enable_teleop: Enable teleoperation control loop with joint data collection (Gello controls YAM) (default: True)
        teleop_smoothing_alpha: Smoothing factor for teleoperation control (default: 0.8)
    """
    warnings.filterwarnings("ignore")
    manager = DataCollectionManager()
    
    # Register cleanup handlers exactly like launch_yaml.py
    # If terminated without cleanup, can leave ZMQ sockets bound causing "address in use" errors or resource leaks
    atexit.register(manager._cleanup_teleop)
    signal.signal(signal.SIGINT, manager.signal_handler)
    signal.signal(signal.SIGTERM, manager.signal_handler)
    
    # Create timestamped output directory at project root (outside scripts folder)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))  # Go up two levels from scripts/data_collection/
    timestamped_output_dir = os.path.join(project_root, output_dir + "_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    Path(timestamped_output_dir).mkdir(parents=True, exist_ok=True)
    
    return manager.collect_data(
        fps=fps,
        exo_width=exo_width,
        exo_height=exo_height,
        output_dir=timestamped_output_dir,
        config_path=config_path,
        enable_teleop=enable_teleop,
        teleop_smoothing_alpha=teleop_smoothing_alpha
    )


if __name__ == "__main__":
    sys.exit(tyro.cli(main))
