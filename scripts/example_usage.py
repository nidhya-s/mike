#!/usr/bin/env python3
"""
Example usage script for YAM Bimanual ACT Policy training.
This script demonstrates how to use the training script with different configurations.
"""

import subprocess
import sys
from pathlib import Path

def run_training_example():
    """Run training with example configuration."""
    
    # Example 1: Basic training
    print("Running basic YAM bimanual training...")
    cmd = [
        sys.executable, "train_policy.py",
        "--data_path", "./data/yam_bimanual",
        "--output_dir", "./outputs/yam_basic",
        "--config", "yam_config.json"
    ]
    
    print(f"Command: {' '.join(cmd)}")
    # Uncomment to actually run:
    # subprocess.run(cmd, check=True)
    
    # Example 2: Resume from checkpoint
    print("\nExample: Resume from checkpoint...")
    cmd_resume = [
        sys.executable, "train_policy.py",
        "--data_path", "./data/yam_bimanual",
        "--output_dir", "./outputs/yam_resume",
        "--resume", "./outputs/yam_basic/checkpoint_epoch_50.pt",
        "--config", "yam_config.json"
    ]
    
    print(f"Command: {' '.join(cmd_resume)}")
    # Uncomment to actually run:
    # subprocess.run(cmd_resume, check=True)
    
    # Example 3: Training with custom device
    print("\nExample: Training on specific device...")
    cmd_device = [
        sys.executable, "train_policy.py",
        "--data_path", "./data/yam_bimanual",
        "--output_dir", "./outputs/yam_cuda",
        "--device", "cuda:0",
        "--config", "yam_config.json"
    ]
    
    print(f"Command: {' '.join(cmd_device)}")
    # Uncomment to actually run:
    # subprocess.run(cmd_device, check=True)

def create_sample_data_structure():
    """Create sample data directory structure for testing."""
    
    data_dir = Path("./data/yam_bimanual")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample episode directories
    for episode_id in range(3):
        episode_dir = data_dir / f"episode_{episode_id:03d}"
        episode_dir.mkdir(exist_ok=True)
        
        print(f"Created sample episode directory: {episode_dir}")
        print("Note: You need to populate these directories with actual data:")
        print(f"  - {episode_dir}/left_camera.npy")
        print(f"  - {episode_dir}/right_camera.npy") 
        print(f"  - {episode_dir}/proprio.npy")
        print(f"  - {episode_dir}/actions.npy")

if __name__ == "__main__":
    print("YAM Bimanual ACT Policy Training Examples")
    print("=" * 50)
    
    print("\n1. Creating sample data structure...")
    create_sample_data_structure()
    
    print("\n2. Example training commands:")
    run_training_example()
    
    print("\n3. Data format requirements:")
    print("Each episode directory should contain:")
    print("  - left_camera.npy: Left camera images [T, C, H, W]")
    print("  - right_camera.npy: Right camera images [T, C, H, W]")
    print("  - proprio.npy: Proprioceptive data [T, total_dof + gripper_dof]")
    print("  - actions.npy: Action data [T, total_dof + gripper_dof]")
    
    print("\n4. Expected data shapes:")
    print("  - Camera images: [T, 3, H, W] where T=timesteps, H=height, W=width")
    print("  - Proprio data: [T, 16] (14 DOF + 2 grippers)")
    print("  - Actions: [T, 16] (14 DOF + 2 grippers)")
    
    print("\n5. Training tips:")
    print("  - Ensure you have sufficient GPU memory for batch processing")
    print("  - Use wandb for experiment tracking")
    print("  - Monitor training losses to ensure convergence")
    print("  - Save checkpoints regularly for recovery")
