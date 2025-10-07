import time
import signal
import sys
import pickle
import os
import subprocess
from typing import Optional

import tyro
import sys
sys.path.append('/home/eyeballisticmissile/mike')
from eye.inference.zmq_tools import Publisher
import depthai as dai
import numpy as np
import cv2

# Multi-device OAK-D camera setup
# Uses separate OAK-D devices for left and right cameras


class FramePublisher:
    """
    Connects to two separate OAK-D devices for left and right cameras,
    captures frames with ColorCamera nodes, publishes them as a dictionary over ZMQ,
    and records them to separate MP4 files for left and right cameras.
    """
    def __init__(self, fps: int = 30, resolution_str: str = "720p", 
                 output_dir: str = 'recordings', enable_recording: bool = True):
        self.count = 0
        # Publisher for sending frames to other processes
        self.frame_publisher = Publisher("ipc:///tmp/wrist_frame")
        self.is_running = True
        self.fps = fps
        self.enable_recording = enable_recording
        
        # Recording setup
        if self.enable_recording:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            # Create timestamped directory
            self.session_dir = os.path.join(output_dir, timestamp)
            os.makedirs(self.session_dir, exist_ok=True)
            
            # File paths for left and right cameras
            self.left_video_file = os.path.join(self.session_dir, 'wrist_left.mp4')
            self.right_video_file = os.path.join(self.session_dir, 'wrist_right.mp4')
            self.left_timestamps_file = os.path.join(self.session_dir, 'wrist_left_timestamps.npy')
            self.right_timestamps_file = os.path.join(self.session_dir, 'wrist_right_timestamps.npy')
            
            # Timestamp storage
            self.left_timestamps = []
            self.right_timestamps = []
            
            # Video writers (will be initialized after getting frame dimensions)
            self.left_writer = None
            self.right_writer = None

        # --- Multi-Device DepthAI Setup ---
        print("Detecting available devices...")

        # Set resolution based on input
        if resolution_str == "720p":
            self.width, self.height = 1280, 720
        elif resolution_str == "1080p":
            self.width, self.height = 1920, 1080
        else:
            raise ValueError("Unsupported resolution. Choose '720p' or '1080p'.")

        # Get all available devices
        available_devices = dai.Device.getAllAvailableDevices()
        print("Available devices:")
        for device in available_devices:
            print(f"  {device.getMxId()} {device.state}")

        # Check if we have at least 2 devices
        if len(available_devices) < 2:
            raise RuntimeError(f"Dual camera setup requires 2 devices, but only {len(available_devices)} found")

        # Use first two devices (these ARE the cameras)
        device_info_left = available_devices[0]
        device_info_right = available_devices[1]
        
        print(f"Using camera devices:")
        print(f"  Left: {device_info_left.getMxId()}")
        print(f"  Right: {device_info_right.getMxId()}")

        # Create simple pipeline for left camera device
        pipeline_left = dai.Pipeline()
        cam_left = pipeline_left.create(dai.node.ColorCamera)
        cam_left.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        cam_left.setInterleaved(False)
        cam_left.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
        cam_left.setFps(self.fps)

        xout_left = pipeline_left.create(dai.node.XLinkOut)
        xout_left.setStreamName("rgb")
        cam_left.video.link(xout_left.input)

        # Create simple pipeline for right camera device
        pipeline_right = dai.Pipeline()
        cam_right = pipeline_right.create(dai.node.ColorCamera)
        cam_right.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        cam_right.setInterleaved(False)
        cam_right.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
        cam_right.setFps(self.fps)

        xout_right = pipeline_right.create(dai.node.XLinkOut)
        xout_right.setStreamName("rgb")
        cam_right.video.link(xout_right.input)

        # Connect to each camera device with its pipeline
        self.device_left = dai.Device(pipeline_left, device_info_left)
        self.device_right = dai.Device(pipeline_right, device_info_right)
        
        # Get output queues from each camera device
        self.q_left = self.device_left.getOutputQueue(name="rgb", maxSize=4, blocking=False)
        self.q_right = self.device_right.getOutputQueue(name="rgb", maxSize=4, blocking=False)

        print("Multi-device pipeline started successfully.")


    def run(self):
        """
        Main loop to grab frames, package them, publish, and record.
        """
        self.start_time = time.time()
        
        # FPS tracking for recording
        fps_counter = 0
        fps_start_time = time.time()
        fps_display_interval = 30
        
        if self.enable_recording:
            print(f"Recording session directory: {self.session_dir}")
            print(f"Recording left camera to: {self.left_video_file}")
            print(f"Recording right camera to: {self.right_video_file}")
            print("Press Ctrl+C to stop recording...")
        
        while self.is_running:
            try:
                # Get frames from both cameras
                frame_left = self.q_left.get()
                frame_right = self.q_right.get()
                
                if frame_left is not None and frame_right is not None:
                    # Get the actual frame data
                    frame_left_data = frame_left.getCvFrame()
                    frame_right_data = frame_right.getCvFrame()
                    
                    # Capture precise timestamps
                    capture_time = time.perf_counter_ns()
                    
                    # Initialize video writers on first frame
                    if self.enable_recording and self.left_writer is None:
                        height, width = frame_left_data.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        self.left_writer = cv2.VideoWriter(self.left_video_file, fourcc, self.fps, (width, height))
                        self.right_writer = cv2.VideoWriter(self.right_video_file, fourcc, self.fps, (width, height))
                        print(f"Initialized video writers for {width}x{height} frames at {self.fps} fps")
                    
                    # Record frames if enabled
                    if self.enable_recording and self.left_writer is not None:
                        self.left_writer.write(frame_left_data)
                        self.right_writer.write(frame_right_data)
                        self.left_timestamps.append(capture_time)
                        self.right_timestamps.append(capture_time)

                    # Convert BGR frames to RGB, as is common for ML models
                    frame_left_rgb = np.ascontiguousarray(frame_left_data[..., ::-1])
                    frame_right_rgb = np.ascontiguousarray(frame_right_data[..., ::-1])
                    
                    # Package frames into a dictionary
                    frames_to_send = {
                        "left": frame_left_rgb,
                        "right": frame_right_rgb
                    }

                    # Serialize and publish the dictionary
                    self.frame_publisher.send_pyobj(frames_to_send)
                    self.count += 1
                    fps_counter += 1
                    
                    # Calculate and print FPS periodically (only if recording)
                    if self.enable_recording and fps_counter % fps_display_interval == 0:
                        current_time = time.time()
                        elapsed_time = current_time - fps_start_time
                        current_fps = fps_display_interval / elapsed_time
                        print(f"Recording... FPS: {current_fps:.2f}, Frames: {self.count}")
                        fps_start_time = current_time

            except Exception as e:
                print(f"Error in frame loop: {e}")
                self.stop()

    def stop(self):
        """
        Cleans up resources, saves recordings, and prints statistics.
        """
        if not self.is_running:
            return
            
        self.is_running = False
        elapsed_time = time.time() - self.start_time
        print(f"\nProcessed {self.count} frames in {elapsed_time:.2f} seconds")
        if elapsed_time > 0:
            print(f"Average FPS: {self.count / elapsed_time:.2f}")
        
        # Clean up recording if enabled
        if self.enable_recording:
            print(f"\nStopping recording... Recorded {self.count} frames for each camera.")
            
            # Release video writers
            if self.left_writer is not None:
                self.left_writer.release()
            if self.right_writer is not None:
                self.right_writer.release()
            
            # Save timestamps
            if self.left_timestamps and self.right_timestamps:
                np.save(self.left_timestamps_file, np.array(self.left_timestamps))
                np.save(self.right_timestamps_file, np.array(self.right_timestamps))
                print(f"\nSession recordings saved to: {self.session_dir}")
                print(f"  Left camera: {os.path.basename(self.left_video_file)}")
                print(f"  Right camera: {os.path.basename(self.right_video_file)}")
                print(f"  Left timestamps: {os.path.basename(self.left_timestamps_file)}")
                print(f"  Right timestamps: {os.path.basename(self.right_timestamps_file)}")
                
                # Convert MP4 files to more compatible format using ffmpeg
                self._convert_video_file(self.left_video_file, "left")
                self._convert_video_file(self.right_video_file, "right")
            else:
                print("No frames were recorded.")
        
        # Properly close the DepthAI devices
        if hasattr(self, 'device_left'):
            self.device_left.close()
        if hasattr(self, 'device_right'):
            self.device_right.close()
        print("DepthAI devices closed.")
    
    def _convert_video_file(self, input_file: str, camera_name: str):
        """Convert a single video file using ffmpeg."""
        base_name = os.path.splitext(input_file)[0]
        converted_output = f"{base_name}_converted.mp4"
        
        print(f"Converting {camera_name} camera to compatible MP4 format...")
        try:
            subprocess.run(['ffmpeg', '-i', input_file, converted_output], 
                         check=True, capture_output=True)
            print(f"Converted {camera_name} recording saved to: {converted_output}")
            # Delete the original unconverted file
            os.remove(input_file)
            print(f"Deleted original {camera_name} file: {input_file}")
        except subprocess.CalledProcessError as e:
            print(f"Warning: FFmpeg conversion failed for {camera_name} camera: {e}")
            print(f"Original {camera_name} recording is still available")
        except FileNotFoundError:
            print(f"Warning: ffmpeg not found. Original {camera_name} recording is still available")


def main(fps: int = 30, resolution: str = "720p", 
         output_dir: str = 'recordings', enable_recording: bool = True) -> None:
    """
    Starts the multi-device OAK-D camera stream publisher with optional recording.
    
    Args:
        fps: The desired frames per second for the camera streams.
        resolution: The desired camera resolution ('720p' or '1080p').
        output_dir: Directory to save recorded video files.
        enable_recording: Whether to record video files (MP4) and timestamps.
    """
    publisher = FramePublisher(fps=fps, resolution_str=resolution, 
                              output_dir=output_dir, enable_recording=enable_recording)
    
    def signal_handler(signum, frame):
        print("\nCtrl+C received. Stopping the publisher...")
        publisher.stop()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    if enable_recording:
        print("Starting FramePublisher with recording enabled. Press Ctrl+C to stop.")
    else:
        print("Starting FramePublisher (streaming only). Press Ctrl+C to stop.")
    publisher.run()


if __name__ == "__main__":
    tyro.cli(main)