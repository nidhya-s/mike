import pyrealsense2 as rs
import numpy as np
import cv2
import time
import os
import signal
import sys
import tyro
import subprocess

# Global flag for graceful shutdown
shutdown_flag = False

def signal_handler(signum, frame):
    """Handle Ctrl+C gracefully"""
    global shutdown_flag
    print("\nReceived interrupt signal. Stopping recording...")
    shutdown_flag = True

def main(output_dir: str = 'recordings', 
         fps: int = 30,
         width: int = 640, 
         height: int = 480):
    
    # Set up signal handler for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate timestamped filename
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f'realsense_recording_{timestamp}.mp4')
    timestamps_file = os.path.join(output_dir, f'realsense_timestamps_{timestamp}.npy')
    
    # Configure RealSense pipeline
    pipeline = rs.pipeline()
    config = rs.config()
    
    # Enable color stream
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    
    # Start streaming
    print("Starting RealSense pipeline...")
    pipeline.start(config)
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
    
    timestamps = []
    frame_count = 0
    
    print(f"Recording to: {output_file}")
    print("Press Ctrl+C to stop recording...")
    
    # FPS tracking variables
    fps_counter = 0
    fps_start_time = time.time()
    fps_display_interval = 30  # Print FPS every 30 frames
    
    try:
        while not shutdown_flag:
            # Wait for frames
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            
            if not color_frame:
                continue
            
            # Capture precise timestamp
            capture_time = time.perf_counter_ns()
            timestamps.append(capture_time)
            
            # Convert to numpy array
            color_image = np.asanyarray(color_frame.get_data())
            
            # Write frame to video file
            out.write(color_image)
            
            frame_count += 1
            fps_counter += 1
            
            # Calculate and print FPS periodically
            if fps_counter % fps_display_interval == 0:
                current_time = time.time()
                elapsed_time = current_time - fps_start_time
                current_fps = fps_display_interval / elapsed_time
                print(f"Recording... FPS: {current_fps:.2f}, Frames: {frame_count}")
                fps_start_time = current_time
            
    except Exception as e:
        print(f"Error during recording: {e}")
    finally:
        print(f"\nStopping recording... Recorded {frame_count} frames.")
        
        # Cleanup
        pipeline.stop()
        if out is not None:
            out.release()
        
        # Save timestamps
        if timestamps:
            np.save(timestamps_file, np.array(timestamps))
            print(f"Recording saved to: {output_file}")
            print(f"Timestamps saved to: {timestamps_file}")
            
            # Convert MP4 to more compatible format using ffmpeg
            base_name = os.path.splitext(output_file)[0]
            converted_output = f"{base_name}_converted.mp4"
            
            print("Converting to compatible MP4 format...")
            try:
                subprocess.run(['ffmpeg', '-i', output_file, converted_output], 
                             check=True, capture_output=True)
                print(f"Converted recording saved to: {converted_output}")
                # Delete the original unconverted file
                os.remove(output_file)
                print(f"Deleted original file: {output_file}")
            except subprocess.CalledProcessError as e:
                print(f"Warning: FFmpeg conversion failed: {e}")
                print("Original recording is still available")
            except FileNotFoundError:
                print("Warning: ffmpeg not found. Original recording is still available")
        else:
            print("No frames were recorded.")

if __name__ == "__main__":
    tyro.cli(main)
