import tyro
import time
import av
import numpy as np
import os
import subprocess

def run_v4l2_ctl(device, control, value):
    """Helper function to run v4l2-ctl commands."""
    command = ['v4l2-ctl', '-d', device, '-c', f'{control}={value}']
    print(f"Running command: {' '.join(command)}")
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        print(f"Successfully set {control}={value}")
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error setting {control}={value}: {e}")
        print(f"Stderr: {e.stderr}")
    except FileNotFoundError:
        print("Error: v4l2-ctl command not found. Is it installed and in PATH?")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

def main(wrist_cam_device: str = '/dev/video5',
         output_dir: str = 'wrist_data'):
    
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'wrist_camera_recording.mp4')
    # Open input device
    run_v4l2_ctl(wrist_cam_device, 'focus_automatic_continuous', 0)
    run_v4l2_ctl(wrist_cam_device, 'focus_absolute', 0)
    input_container = av.open(wrist_cam_device, format='v4l2')
    output_container = av.open(output_file, 'w')

    # Setup streams
    input_stream = input_container.streams.video[0]
    output_stream = output_container.add_stream('libx264', rate=30)
    output_stream.width = input_stream.width
    output_stream.height = input_stream.height
    output_stream.pix_fmt = 'yuv420p'

    timestamps = []
    frame_count = 0
    print("Starting wrist camera recording...")
    try:
        while True:
            for packet in input_container.demux(input_stream):
                for frame in packet.decode():
                    # Capture precise timestamp
                    capture_time = time.perf_counter_ns()
                    
                    timestamps.append(capture_time)
                    
                    # Encode and write
                    for out_packet in output_stream.encode(frame):
                        output_container.mux(out_packet)
                    
                    frame_count += 1
    except KeyboardInterrupt:
        print("\nCtrl+C pressed. Exiting gracefully...")
    finally:
        # Flush encoder
        for packet in output_stream.encode():
            output_container.mux(packet)
        
        input_container.close()
        output_container.close()
        
        wrist_timestamps_file = os.path.join(output_dir, 'wrist_camera_timestamps.npy')

        # Save timestamps
        np.save(wrist_timestamps_file, np.array(timestamps))

if __name__ == "__main__":
    tyro.cli(main)