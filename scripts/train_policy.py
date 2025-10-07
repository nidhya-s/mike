#!/usr/bin/env python3
"""
Training script for YAM Bimanual Robot ACT Policy
Adapted from the original ACT policy for bimanual manipulation tasks.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import json
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import wandb
from tqdm import tqdm
import argparse
from dataclasses import dataclass

# Add the parent directory to the path to import the policy
sys.path.append(str(Path(__file__).parent.parent))

from ur5_policy_training.policy.act_policy import ActPolicy
from ur5_policy_training.policy.dino_layer import DinoLayer
from ur5_policy_training.policy.transformer import TransformerEncoder

@dataclass
class YamBimanualConfig:
    """Configuration for YAM bimanual robot training."""
    # Model parameters
    image_size: int = 224
    action_chunk_size: int = 10
    num_blocks: int = 8
    proprio_dropout: float = 0.1
    relative_act: bool = True
    dinov3_location: str = "facebook/dinov2-base"
    
    # Training parameters
    batch_size: int = 8
    learning_rate: float = 1e-4
    num_epochs: int = 100
    warmup_epochs: int = 10
    weight_decay: float = 1e-5
    
    # Data parameters
    data_path: str = "./data/yam_bimanual"
    num_workers: int = 4
    pin_memory: bool = True
    
    # YAM robot specific
    left_arm_dof: int = 7  # Degrees of freedom for left arm
    right_arm_dof: int = 7  # Degrees of freedom for right arm
    total_dof: int = 14  # Total DOF for bimanual robot
    gripper_dof: int = 2  # Left and right grippers
    
    # Logging
    log_interval: int = 10
    save_interval: int = 1000
    use_wandb: bool = True
    project_name: str = "yam-bimanual-act"

class YamBimanualActPolicy(nn.Module):
    """
    ACT Policy adapted for YAM bimanual robot.
    Handles dual-arm control with separate action heads for each arm.
    """
    
    def __init__(self, config: YamBimanualConfig, device: torch.device):
        super().__init__()
        self.config = config
        self.device = device
        
        # Image processing (shared between arms)
        self.dino_resize_to = ((config.image_size) // 16) * 16
        self.dino_encoder = DinoLayer(
            image_size=self.dino_resize_to,
            device=device,
            dinov3_location=config.dinov3_location
        )
        
        # Freeze DINO weights
        for param in self.dino_encoder.parameters():
            param.requires_grad = False
            
        self.token_dimension = 384  # DINO dimension
        
        # Transformer encoder
        self.transformer_encoder = TransformerEncoder(
            hidden_size=self.token_dimension,
            mlp_ratio=4.0,
            num_heads=12,
            depth=config.num_blocks,
            axes_dim=[8, 12, 12],
            theta=1000
        )
        
        # Proprioceptive projection
        self.proprio_proj = nn.Sequential(
            nn.Linear(config.total_dof + config.gripper_dof, self.token_dimension),
            nn.LayerNorm(self.token_dimension),
            nn.GELU(approximate='tanh'),
            nn.Dropout(config.proprio_dropout),
            nn.Linear(self.token_dimension, self.token_dimension),
            nn.GELU(approximate='tanh'),
            nn.Dropout(config.proprio_dropout),
            nn.Linear(self.token_dimension, self.token_dimension),
        )
        
        # Joint tokens for each arm
        self.left_joint_token = nn.Parameter(torch.randn(1, 1, 1, self.token_dimension))
        self.right_joint_token = nn.Parameter(torch.randn(1, 1, 1, self.token_dimension))
        
        # Action heads for each arm
        self.left_arm_actor = nn.Sequential(
            nn.LayerNorm(self.token_dimension, elementwise_affine=False),
            nn.Linear(self.token_dimension, 256),
            nn.LayerNorm(256),
            nn.GELU(approximate='tanh'),
            nn.Linear(256, 128),
            nn.GELU(approximate='tanh'),
            nn.Linear(128, config.left_arm_dof),
        )
        
        self.right_arm_actor = nn.Sequential(
            nn.LayerNorm(self.token_dimension, elementwise_affine=False),
            nn.Linear(self.token_dimension, 256),
            nn.LayerNorm(256),
            nn.GELU(approximate='tanh'),
            nn.Linear(256, 128),
            nn.GELU(approximate='tanh'),
            nn.Linear(128, config.right_arm_dof),
        )
        
        # Gripper control heads
        self.left_gripper_actor = nn.Sequential(
            nn.LayerNorm(self.token_dimension, elementwise_affine=False),
            nn.Linear(self.token_dimension, 128),
            nn.LayerNorm(128),
            nn.GELU(approximate='tanh'),
            nn.Linear(128, 1),  # Single gripper control
        )
        
        self.right_gripper_actor = nn.Sequential(
            nn.LayerNorm(self.token_dimension, elementwise_affine=False),
            nn.Linear(self.token_dimension, 128),
            nn.LayerNorm(128),
            nn.GELU(approximate='tanh'),
            nn.Linear(128, 1),  # Single gripper control
        )
        
    def resize_img(self, img):
        """Resize images for DINO processing."""
        T, B, N_img, C, H, W = img.shape
        img = img.view(T * B * N_img, C, H, W)
        scale = self.config.image_size / max(H, W)
        new_height = int(round(H * scale))
        new_width = int(round(W * scale))
        resized = torch.nn.functional.interpolate(
            img, size=(new_height, new_width), mode='bilinear', align_corners=False
        )
        return resized, new_height, new_width
    
    def forward(self, x):
        """
        Forward pass for YAM bimanual robot.
        
        Args:
            x: Dictionary containing:
                - 'left_camera': Left camera image [T, B, C, H, W]
                - 'right_camera': Right camera image [T, B, C, H, W]
                - 'proprio': Proprioceptive data [T, B, total_dof + gripper_dof]
        
        Returns:
            Dictionary with left_arm_actions, right_arm_actions, left_gripper_actions, right_gripper_actions
        """
        assert "left_camera" in x, "left_camera not in x"
        assert "right_camera" in x, "right_camera not in x"
        assert "proprio" in x, "proprio not in x"
        
        T, B, C, H, W = x["left_camera"].shape
        
        # Process both camera images
        left_img = x["left_camera"].unsqueeze(2)  # Add N_img dimension
        right_img = x["right_camera"].unsqueeze(2)
        
        # Resize images
        left_resized, new_h, new_w = self.resize_img(left_img)
        right_resized, _, _ = self.resize_img(right_img)
        
        # Concatenate images
        all_imgs = torch.cat([left_resized, right_resized], dim=0)
        N_img = 2  # Left and right cameras
        
        # Calculate padding
        pad_h = self.config.image_size - new_h
        pad_w = self.config.image_size - new_w
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        
        padded_imgs = torch.nn.functional.pad(
            all_imgs, (pad_left, pad_right, pad_top, pad_bottom), "constant", 0
        )
        
        # Add dimension for DINO encoder
        padded_imgs = padded_imgs.unsqueeze(1)
        
        # Extract image features
        img_feats = self.dino_encoder(padded_imgs)
        img_feats = img_feats.view(T * B * N_img, -1, self.token_dimension)
        img_feats = img_feats.view(B, T, N_img, -1, self.token_dimension)
        img_feat_size = img_feats.shape[3]
        
        # Get positional embeddings
        img_ids = self.dino_encoder.rope_ids.unsqueeze(0).repeat(B, T, N_img, 1)
        if N_img > 1:
            # Offset rope IDs for second camera
            img_ids[:, :, 1, 1] += self.config.image_size
        
        # Process proprioceptive data
        proprio_input = x["proprio"]
        proprio_input = proprio_input.view(T * B, -1)
        proprio_tokens = self.proprio_proj(proprio_input).unsqueeze(1)
        proprio_tokens = proprio_tokens.view(B, T, 1, self.token_dimension)
        proprio_ids = torch.full(
            (B, T, 1, 2), self.config.image_size / 2.0, device=self.device
        )
        
        # Joint tokens for each arm
        left_joint_tokens = self.left_joint_token.repeat(B, T, self.config.action_chunk_size, 1)
        right_joint_tokens = self.right_joint_token.repeat(B, T, self.config.action_chunk_size, 1)
        
        left_joint_ids = torch.full(
            (B, T, self.config.action_chunk_size, 2), 
            self.config.image_size / 2.0, 
            device=self.device
        )
        right_joint_ids = torch.full(
            (B, T, self.config.action_chunk_size, 2), 
            self.config.image_size / 2.0, 
            device=self.device
        )
        
        # Concatenate all tokens
        tokens = torch.cat([
            proprio_tokens, 
            img_feats.view(B, T, -1, self.token_dimension),
            left_joint_tokens,
            right_joint_tokens
        ], dim=2)
        
        ids = torch.cat([
            proprio_ids,
            img_ids.view(B, T, -1, 2),
            left_joint_ids,
            right_joint_ids
        ], dim=2)
        
        # Time IDs
        time_ids = torch.arange(T, device=self.device).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        time_ids = time_ids.repeat(B, 1, tokens.shape[2], 1)
        
        # Future time IDs for joint actions
        left_joint_start_idx = 1 + img_feat_size
        right_joint_start_idx = left_joint_start_idx + self.config.action_chunk_size
        
        left_future_time_ids = torch.arange(
            self.config.action_chunk_size, device=self.device
        ).view(1, 1, -1, 1)
        left_future_time_ids = left_future_time_ids.repeat(B, T, 1, 1)
        left_future_time_ids = left_future_time_ids + torch.arange(
            T, device=self.device
        ).view(1, -1, 1, 1)
        
        right_future_time_ids = torch.arange(
            self.config.action_chunk_size, device=self.device
        ).view(1, 1, -1, 1)
        right_future_time_ids = right_future_time_ids.repeat(B, T, 1, 1)
        right_future_time_ids = right_future_time_ids + torch.arange(
            T, device=self.device
        ).view(1, -1, 1, 1)
        
        # Finalize IDs and reshape
        ids = torch.cat([time_ids, ids], dim=-1)
        ids = ids.view(B, -1, ids.shape[-1])
        tokens = tokens.view(B, -1, self.token_dimension)
        
        # Transformer processing
        feats_per_t = tokens.shape[1] // T
        # Note: You may need to adapt the block mask for bimanual setup
        transformer_output = self.transformer_encoder(tokens, ids)
        transformer_output = transformer_output.view(T, B, -1, self.token_dimension)
        
        # Extract joint outputs
        left_joint_outputs = transformer_output[:, :, left_joint_start_idx:left_joint_start_idx + self.config.action_chunk_size, :]
        right_joint_outputs = transformer_output[:, :, right_joint_start_idx:right_joint_start_idx + self.config.action_chunk_size, :]
        
        # Generate actions
        left_arm_actions = self.left_arm_actor(left_joint_outputs)
        right_arm_actions = self.right_arm_actor(right_joint_outputs)
        left_gripper_actions = self.left_gripper_actor(left_joint_outputs)
        right_gripper_actions = self.right_gripper_actor(right_joint_outputs)
        
        # Apply relative actions if configured
        if self.config.relative_act:
            # Split proprio data into left and right arm states
            left_arm_state = x["proprio"][:, :, :self.config.left_arm_dof]
            right_arm_state = x["proprio"][:, :, self.config.left_arm_dof:self.config.left_arm_dof + self.config.right_arm_dof]
            
            left_arm_actions = left_arm_state.unsqueeze(2) + left_arm_actions
            right_arm_actions = right_arm_state.unsqueeze(2) + right_arm_actions
        
        return {
            'left_arm_actions': left_arm_actions,
            'right_arm_actions': right_arm_actions,
            'left_gripper_actions': left_gripper_actions,
            'right_gripper_actions': right_gripper_actions
        }

class YamBimanualDataset:
    """Dataset class for YAM bimanual robot data."""
    
    def __init__(self, data_path: str, config: YamBimanualConfig):
        self.data_path = Path(data_path)
        self.config = config
        self.episodes = self._load_episodes()
        
    def _load_episodes(self):
        """Load episode data from the dataset."""
        episodes = []
        episode_dirs = [d for d in self.data_path.iterdir() if d.is_dir()]
        
        for episode_dir in episode_dirs:
            episode_data = {
                'left_camera': np.load(episode_dir / 'left_camera.npy'),
                'right_camera': np.load(episode_dir / 'right_camera.npy'),
                'proprio': np.load(episode_dir / 'proprio.npy'),
                'actions': np.load(episode_dir / 'actions.npy'),
            }
            episodes.append(episode_data)
        
        return episodes
    
    def __len__(self):
        return len(self.episodes)
    
    def __getitem__(self, idx):
        episode = self.episodes[idx]
        
        # Convert to tensors
        left_camera = torch.from_numpy(episode['left_camera']).float()
        right_camera = torch.from_numpy(episode['right_camera']).float()
        proprio = torch.from_numpy(episode['proprio']).float()
        actions = torch.from_numpy(episode['actions']).float()
        
        return {
            'left_camera': left_camera,
            'right_camera': right_camera,
            'proprio': proprio,
            'actions': actions
        }

def create_dataloader(config: YamBimanualConfig) -> DataLoader:
    """Create data loader for training."""
    dataset = YamBimanualDataset(config.data_path, config)
    
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=True
    )

def compute_loss(predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Compute loss for bimanual robot actions."""
    losses = {}
    
    # Arm action losses
    losses['left_arm_loss'] = nn.MSELoss()(predictions['left_arm_actions'], targets['left_arm_actions'])
    losses['right_arm_loss'] = nn.MSELoss()(predictions['right_arm_actions'], targets['right_arm_actions'])
    
    # Gripper action losses
    losses['left_gripper_loss'] = nn.MSELoss()(predictions['left_gripper_actions'], targets['left_gripper_actions'])
    losses['right_gripper_loss'] = nn.MSELoss()(predictions['right_gripper_actions'], targets['right_gripper_actions'])
    
    # Total loss with weighting
    total_loss = (
        losses['left_arm_loss'] + 
        losses['right_arm_loss'] + 
        0.1 * losses['left_gripper_loss'] + 
        0.1 * losses['right_gripper_loss']
    )
    
    return total_loss, losses

def train_epoch(model: YamBimanualActPolicy, dataloader: DataLoader, optimizer: optim.Optimizer, 
                config: YamBimanualConfig, epoch: int) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    losses = {}
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(progress_bar):
        optimizer.zero_grad()
        
        # Move to device
        batch = {k: v.to(model.device) for k, v in batch.items()}
        
        # Forward pass
        predictions = model(batch)
        
        # Prepare targets
        actions = batch['actions']  # Shape: [T, B, total_dof + gripper_dof]
        targets = {
            'left_arm_actions': actions[:, :, :config.left_arm_dof].unsqueeze(2).repeat(1, 1, config.action_chunk_size, 1),
            'right_arm_actions': actions[:, :, config.left_arm_dof:config.left_arm_dof + config.right_arm_dof].unsqueeze(2).repeat(1, 1, config.action_chunk_size, 1),
            'left_gripper_actions': actions[:, :, config.total_dof].unsqueeze(2).repeat(1, 1, config.action_chunk_size, 1),
            'right_gripper_actions': actions[:, :, config.total_dof + 1].unsqueeze(2).repeat(1, 1, config.action_chunk_size, 1),
        }
        
        # Compute loss
        loss, loss_dict = compute_loss(predictions, targets)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Update metrics
        total_loss += loss.item()
        for key, value in loss_dict.items():
            if key not in losses:
                losses[key] = 0.0
            losses[key] += value.item()
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'avg_loss': f'{total_loss / (batch_idx + 1):.4f}'
        })
        
        # Log to wandb
        if config.use_wandb and batch_idx % config.log_interval == 0:
            log_dict = {'train/loss': loss.item()}
            log_dict.update({f'train/{k}': v.item() for k, v in loss_dict.items()})
            wandb.log(log_dict, step=epoch * len(dataloader) + batch_idx)
    
    # Average losses
    avg_losses = {k: v / len(dataloader) for k, v in losses.items()}
    avg_losses['total_loss'] = total_loss / len(dataloader)
    
    return avg_losses

def save_checkpoint(model: YamBimanualActPolicy, optimizer: optim.Optimizer, 
                   epoch: int, loss: float, save_path: str):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, save_path)

def load_checkpoint(model: YamBimanualActPolicy, optimizer: optim.Optimizer, 
                   checkpoint_path: str):
    """Load model checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=model.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['loss']

def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train YAM Bimanual ACT Policy')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--data_path', type=str, default='./data/yam_bimanual', help='Path to dataset')
    parser.add_argument('--output_dir', type=str, default='./outputs', help='Output directory')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--device', type=str, default='auto', help='Device to use')
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Load config
    config = YamBimanualConfig()
    if args.config:
        with open(args.config, 'r') as f:
            config_dict = json.load(f)
        for key, value in config_dict.items():
            setattr(config, key, value)
    
    config.data_path = args.data_path
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Setup wandb
    if config.use_wandb:
        wandb.init(
            project=config.project_name,
            config=vars(config),
            name=f"yam_bimanual_act_{wandb.util.generate_id()}"
        )
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create model
    model = YamBimanualActPolicy(config, device)
    model.to(device)
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    # Create dataloader
    dataloader = create_dataloader(config)
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        start_epoch, _ = load_checkpoint(model, optimizer, args.resume)
        logger.info(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    logger.info("Starting training...")
    for epoch in range(start_epoch, config.num_epochs):
        logger.info(f"Epoch {epoch}/{config.num_epochs}")
        
        # Train epoch
        losses = train_epoch(model, dataloader, optimizer, config, epoch)
        
        # Log epoch results
        logger.info(f"Epoch {epoch} losses: {losses}")
        
        if config.use_wandb:
            wandb.log({f'epoch/{k}': v for k, v in losses.items()}, step=epoch)
        
        # Save checkpoint
        if epoch % config.save_interval == 0 or epoch == config.num_epochs - 1:
            checkpoint_path = output_dir / f"checkpoint_epoch_{epoch}.pt"
            save_checkpoint(model, optimizer, epoch, losses['total_loss'], str(checkpoint_path))
            logger.info(f"Saved checkpoint to {checkpoint_path}")
    
    logger.info("Training completed!")
    
    # Save final model
    final_model_path = output_dir / "final_model.pt"
    torch.save(model.state_dict(), final_model_path)
    logger.info(f"Saved final model to {final_model_path}")

if __name__ == "__main__":
    main()
