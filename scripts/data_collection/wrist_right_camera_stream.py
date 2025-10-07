import time
import signal
import sys
import pickle
import os
import subprocess
from typing import Optional
import warnings

import tyro
import sys
sys.path.append('/home/eyeballisticmissile/mike')
from eye.inference.zmq_tools import Publisher
import depthai as dai
import numpy as np
import cv2

# Right wrist OAK-D camera setup
# Connects to the second available OAK-D device for right wrist camera


class RightCameraPublisher:
    """
    Connects to the second available OAK-D device for right wrist camera,
    captures frames with ColorCamera node, publishes them over ZMQ,
    and records them to MP4 file.
    """
    def __init__(self, fps: int = 30, 
                 output_dir: str = 'data/recordings', enable_recording: bool = True):
        self.count = 0
        # Publisher for sending frames to other processes
        self.frame_publisher = Publisher("ipc:///tmp/wrist_right_frame")

        self.fps = fps
        self.enable_recording = enable_recording
        self.is_running = True
        self.device_started = False

        # Recording setup (only if recording is enabled)
        if enable_recording:
            # Use the provided output directory directly (no subdirectory)
            self.session_dir = output_dir
            os.makedirs(self.session_dir, exist_ok=True)
            
            # File paths for right camera
            self.video_file = os.path.join(self.session_dir, 'wrist_right.mp4')
            self.timestamps_file = os.path.join(self.session_dir, 'wrist_right_timestamps.npy')
            
            # Timestamp storage
            self.timestamps = []
            
            # Video writer (will be initialized after getting frame dimensions)
            self.writer = None


        # Get all available devices
        available_devices = dai.Device.getAllAvailableDevices()

        # Check if we have at least 2 devices (need second one for right camera)
        if len(available_devices) < 2:
            raise RuntimeError(f"Right camera setup requires 2 devices, but only {len(available_devices)} found. Need second device for right camera.")

        # Use second device for right camera
        device_info = available_devices[1]
        print(f"Using OAK-D device for right camera: {device_info.getMxId()}")

        # Create simple pipeline for right camera device
        pipeline = dai.Pipeline()
        cam = pipeline.create(dai.node.ColorCamera)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_720_P)
        cam.setInterleaved(False)
        cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
        cam.setFps(self.fps)

        xout = pipeline.create(dai.node.XLinkOut)
        xout.setStreamName("rgb")
        cam.video.link(xout.input)

        # Connect to camera device
        self.device = dai.Device(pipeline, device_info)
        self.device_started = True
        self.q = self.device.getOutputQueue(name="rgb", maxSize=4, blocking=False)

        print("Right camera device connected successfully.")

    def run(self):
        """
        Main loop to grab frames, package them, publish, and record.
        """
        self.start_time = time.time()
        
        # FPS tracking for recording
        fps_counter = 0
        fps_start_time = time.time()
        fps_display_interval = 30
        
        
        while self.is_running:
            try:
                # Get frame from right camera
                frame = self.q.get()
                
                if frame is not None:
                    # Get the actual frame data
                    frame_data = frame.getCvFrame()
                    
                    # Capture precise timestamps
                    capture_time = time.perf_counter_ns()
                    
                    # Initialize video writer on first frame
                    if self.enable_recording and self.writer is None:
                        height, width = frame_data.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        self.writer = cv2.VideoWriter(self.video_file, fourcc, self.fps, (width, height))
                        print(f"Initialized video writer for {width}x{height} frames at {self.fps} fps")
                    
                    # Record frame if enabled
                    if self.enable_recording and self.writer is not None:
                        self.writer.write(frame_data)
                        self.timestamps.append(capture_time)

                    # Convert BGR frame to RGB, as is common for ML models
                    frame_rgb = np.ascontiguousarray(frame_data[..., ::-1])
                    
                    # Package frame into a dictionary
                    frames_to_send = {"right": frame_rgb}

                    # Serialize and publish the dictionary
                    self.frame_publisher.send_pyobj(frames_to_send)
                    self.count += 1
                    fps_counter += 1
                    
                    # Calculate and print FPS periodically (only if recording)
                    if self.enable_recording and fps_counter % fps_display_interval == 0:
                        current_time = time.time()
                        elapsed_time = current_time - fps_start_time
                        fps_start_time = current_time

            except KeyboardInterrupt:
                print("Keyboard interrupt received, stopping...")
                break
            except Exception as e:
                print(f"Error in main loop: {e}")
                break

    def stop(self):
        """Clean up resources and stop the publisher."""
        self.is_running = False
        
        # Calculate and print summary statistics
        elapsed_time = time.time() - self.start_time
        print(f"\nProcessed {self.count} frames in {elapsed_time:.2f} seconds for right wrist camera")
        if elapsed_time > 0:
            print(f"Average FPS: {self.count / elapsed_time:.2f} for right wrist camera")
        
        # Clean up recording if enabled
        if self.enable_recording:
            
            # Release video writer
            if self.writer is not None:
                self.writer.release()
                print("Video writer released for right wrist camera")
            
            # Save timestamps
            if self.timestamps:
                np.save(self.timestamps_file, np.array(self.timestamps))
                print(f"Saved {len(self.timestamps)} timestamps to {self.timestamps_file}")
        
        # Enhanced cleanup of DepthAI device
        print("Performing enhanced cleanup of right O-D device...")
        if hasattr(self, 'device_started') and self.device_started:
            try:
                # Close the device properly
                self.device.close()
                self.device_started = False
                print("✓ Right OAK-D device closed successfully")
            except Exception as e:
                print(f"✗ Error closing right OAK-D device: {e}")
        
        # Additional cleanup - clear any remaining references
        if hasattr(self, 'q'):
            self.q = None
        if hasattr(self, 'device'):
            self.device = None
        
        print("Right wrist camera cleanup completed")
    


def main(fps: int = 30, 
         output_dir: str = 'data/recordings', enable_recording: bool = True) -> None:
    """
    Starts the right wrist OAK-D camera stream publisher with optional recording.
    
    Args:
        fps: The desired frames per second for the camera stream.
        output_dir: Directory to save recorded video file.
        enable_recording: Whether to record video file (MP4) and timestamps.
    """
    warnings.filterwarnings("ignore")
    publisher = RightCameraPublisher(fps=fps, 
                                    output_dir=output_dir, enable_recording=enable_recording)
    
    def signal_handler(signum, frame):
        print(f"\nSignal {signum} received. Stopping the right camera publisher...")
        publisher.stop()
        # sys.exit(0) # Let the script exit gracefully
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    publisher.run()


if __name__ == "__main__":
    tyro.cli(main)
