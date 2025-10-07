# YAM Bimanual Robot ACT Policy Training

This directory contains the adapted ACT (Action Chunking with Transformers) policy for training on the YAM bimanual robot.

## Overview

The YAM bimanual robot ACT policy extends the original ACT architecture to handle dual-arm manipulation tasks. Key adaptations include:

- **Dual-arm control**: Separate action heads for left and right arms
- **Bimanual coordination**: Shared visual processing with independent arm control
- **Gripper control**: Independent gripper control for each arm
- **Enhanced proprioception**: Handles 14 DOF (7 per arm) plus 2 grippers

## Files

- `train_policy.py`: Main training script for YAM bimanual robot
- `yam_config.json`: Configuration file with training parameters
- `example_usage.py`: Example usage and data structure setup
- `README.md`: This documentation file

## Key Features

### Model Architecture

The `YamBimanualActPolicy` class includes:

1. **Shared Visual Processing**: DINO encoder processes both left and right camera feeds
2. **Dual Action Heads**: Separate networks for left and right arm control
3. **Gripper Control**: Independent gripper control for each arm
4. **Transformer Encoder**: Processes multi-modal inputs with attention mechanisms

### Data Format

Each training episode should contain:

```
episode_XXX/
├── left_camera.npy    # [T, 3, H, W] - Left camera images
├── right_camera.npy   # [T, 3, H, W] - Right camera images  
├── proprio.npy        # [T, 16] - Proprioceptive data (14 DOF + 2 grippers)
└── actions.npy        # [T, 16] - Action data (14 DOF + 2 grippers)
```

### Configuration

Key configuration parameters in `yam_config.json`:

- `left_arm_dof`: 7 (degrees of freedom for left arm)
- `right_arm_dof`: 7 (degrees of freedom for right arm)
- `total_dof`: 14 (total degrees of freedom)
- `gripper_dof`: 2 (left and right grippers)
- `action_chunk_size`: 10 (number of future actions to predict)
- `image_size`: 224 (input image size for DINO)

## Usage

### Basic Training

```bash
python train_policy.py --data_path ./data/yam_bimanual --output_dir ./outputs
```

### Training with Configuration

```bash
python train_policy.py --config yam_config.json --data_path ./data/yam_bimanual
```

### Resume from Checkpoint

```bash
python train_policy.py --resume ./outputs/checkpoint_epoch_50.pt --data_path ./data/yam_bimanual
```

### Training on Specific Device

```bash
python train_policy.py --device cuda:0 --data_path ./data/yam_bimanual
```

## Model Outputs

The trained model outputs a dictionary with:

- `left_arm_actions`: [T, B, action_chunk_size, 7] - Left arm joint actions
- `right_arm_actions`: [T, B, action_chunk_size, 7] - Right arm joint actions  
- `left_gripper_actions`: [T, B, action_chunk_size, 1] - Left gripper actions
- `right_gripper_actions`: [T, B, action_chunk_size, 1] - Right gripper actions

## Training Features

- **Multi-modal Input**: Processes visual (dual cameras) and proprioceptive data
- **Action Chunking**: Predicts sequences of future actions
- **Relative Actions**: Can use relative or absolute action spaces
- **Loss Weighting**: Balances arm and gripper control losses
- **Experiment Tracking**: Integrates with Weights & Biases
- **Checkpointing**: Regular model saving for recovery

## Dependencies

Required packages:

- torch
- torchvision
- numpy
- wandb (for experiment tracking)
- tqdm (for progress bars)
- einops (for tensor operations)

## Data Collection

To collect training data for the YAM bimanual robot:

1. Set up the robot hardware and cameras
2. Record demonstrations using teleoperation
3. Save data in the required format (see `example_usage.py`)
4. Ensure proper synchronization between cameras and proprioceptive data

## Notes

- The model uses DINO for visual feature extraction (frozen weights)
- Transformer encoder processes multi-modal inputs with attention
- Separate action heads allow independent arm control
- Gripper control is weighted lower in the loss function
- Supports both relative and absolute action spaces

## Troubleshooting

Common issues:

1. **Memory errors**: Reduce batch size or image size
2. **Data loading errors**: Check data format and file paths
3. **Training instability**: Adjust learning rate or loss weights
4. **Poor performance**: Ensure sufficient training data diversity

For more details, see the example usage script and configuration files.
