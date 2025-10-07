import time
import signal
import sys
import os
import subprocess
from typing import Optional
import tyro
sys.path.append('/home/eyeballisticmissile/mike')
from eye.inference.zmq_tools import Publisher
import pyrealsense2 as rs
import numpy as np
import cv2
import warnings

class FramePublisher:
    def __init__(self, fps: int = 30, width: int = 640, height: int = 480, 
                 output_dir: str = 'data/recordings', enable_recording: bool = True):
        self.count = 0
        self.frame_publisher = Publisher("ipc:///tmp/exo_frame")
        self.is_running = True
        self.enable_recording = enable_recording
        self.fps = fps
        self.width = width
        self.height = height
        self.pipeline_started = False

        # Recording setup (only if recording is enabled)
        if enable_recording:
            # Use the provided output directory directly (no subdirectory)
            self.session_dir = output_dir
            os.makedirs(self.session_dir, exist_ok=True)
            
            # File paths for exo camera
            self.video_file = os.path.join(self.session_dir, 'exo_camera.mp4')
            self.timestamps_file = os.path.join(self.session_dir, 'exo_camera_timestamps.npy')
            
            # Timestamp storage
            self.timestamps = []
            
            # Video writer (will be initialized after getting frame dimensions)
            self.writer = None
        
        # Configure RealSense D405 pipeline
        self.pipeline = rs.pipeline()
        config = rs.config()
        
        # Enable color stream
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        
        # Start streaming
        try:
            self.pipeline.start(config)
            self.pipeline_started = True
            print(f"RealSense D405 camera opened successfully at {width}x{height}@{fps}fps")
        except Exception as e:
            print(f"Failed to open RealSense camera: {e}")
            sys.exit(1)


    def run(self):
        self.start_time = time.time()
        
        # FPS tracking for recording
        fps_counter = 0
        fps_start_time = time.time()
        fps_display_interval = 30
        
        
        while self.is_running:
            try:
                # Wait for frames from RealSense
                frames = self.pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
                
                if not color_frame:
                    continue
                
                # Convert to numpy array (already in BGR format)
                frame_bgr = np.asanyarray(color_frame.get_data())
                
                # Capture precise timestamps
                capture_time = time.perf_counter_ns()
                
                # Initialize video writer on first frame
                if self.enable_recording and self.writer is None:
                    height, width = frame_bgr.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    self.writer = cv2.VideoWriter(self.video_file, fourcc, self.fps, (width, height))
                
                # Record frame if enabled (save BGR format for video)
                if self.enable_recording and self.writer is not None:
                    self.writer.write(frame_bgr)
                    self.timestamps.append(capture_time)
                
                # Convert BGR to RGB for publishing
                frame_rgb = np.ascontiguousarray(frame_bgr[...,::-1])
                self.frame_publisher.send_bytes(frame_rgb)
                self.count += 1
                fps_counter += 1
                
                # Calculate and print FPS periodically (only if recording)
                if self.enable_recording and fps_counter % fps_display_interval == 0:
                    current_time = time.time()
                    elapsed_time = current_time - fps_start_time
                    if elapsed_time > 0:
                        avg_fps = fps_display_interval / elapsed_time
                    fps_start_time = current_time
                        
            except Exception as e:
                print(f"Error in frame_loop: {e}")
                self.stop()

    def stop(self):
        self.is_running = False
        elapsed_time = time.time() - self.start_time
        print(f"\nProcessed {self.count} frames in {elapsed_time:.2f} seconds for exo camera")
        if elapsed_time > 0:
            print(f"Average FPS: {self.count / elapsed_time:.2f} for exo camera")
        
        # Clean up recording if enabled
        if self.enable_recording:
            
            # Release video writer
            if self.writer is not None:
                self.writer.release()
            
            # Save timestamps
            if self.timestamps:
                np.save(self.timestamps_file, np.array(self.timestamps))
                
            #     # Original MP4 file saved (conversion will be handled by combined script if needed)
        
        # Close RealSense pipeline
        if hasattr(self, 'pipeline_started') and self.pipeline_started:
            self.pipeline.stop()
            self.pipeline_started = False
    


def main(fps: int = 30, width: int = 640, height: int = 480, 
         output_dir: str = 'data/recordings', enable_recording: bool = True) -> None:
    """Start the RealSense D405 exo camera stream publisher with optional recording.
    
    Args:
        fps: Frames per second for camera capture.
        width: Camera resolution width.
        height: Camera resolution height.
        output_dir: Directory to save recorded video file.
        enable_recording: Whether to record video file (MP4) and timestamps.
    """
    warnings.filterwarnings("ignore")
    publisher = FramePublisher(fps=fps, width=width, height=height, 
                              output_dir=output_dir, enable_recording=enable_recording)
    
    def signal_handler(signum, frame):
        print(f"\nSignal {signum} received. Stopping the exo camera publisher...")
        publisher.stop()
        # sys.exit(0) # Let the script exit gracefully
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    publisher.run()


if __name__ == "__main__":
    tyro.cli(main)
