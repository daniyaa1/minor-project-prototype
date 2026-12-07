"""Denoising Autoencoder (DAE) for Pixel-Tier Anomaly Scoring (S_pixel)."""

import os
from typing import Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class MRIDenoisingAutoencoder(nn.Module):
    """Convolutional Denoising Autoencoder trained on clean MRI scans.
    
    Reconstructs clean 224x224x3 image from input corrupted by additive noise.
    Anomaly score S_pixel(X) is defined as the mean squared reconstruction error:
        S_pixel(X) = (1 / N) * || X - D(E(X)) ||_2^2
    """
    def __init__(self, in_channels: int = 3, latent_dim: int = 128):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            # 224x224x3 -> 112x112x32
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 112x112x32 -> 56x56x64
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 56x56x64 -> 28x28x128
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 28x28x128 -> 14x14x256
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Bottleneck projection to latent_dim
            nn.Conv2d(256, latent_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(latent_dim),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            # 14x14xlatent_dim -> 28x28x128
            nn.ConvTranspose2d(latent_dim, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # 28x28x128 -> 56x56x64
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 56x56x64 -> 112x112x32
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # 112x112x32 -> 224x224x3
            nn.ConvTranspose2d(32, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()  # Pixel intensities strictly in [0.0, 1.0]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction

    def compute_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Computes pixel-tier MSE reconstruction anomaly score S_pixel(X).
        
        x: tensor in [0, 1], shape (B, C, H, W)
        Returns: 1D tensor of anomaly scores, shape (B,)
        """
        with torch.no_grad():
            x_rec = self.forward(x)
            # Per-sample MSE over channels, height, and width
            s_pixel = torch.mean((x - x_rec) ** 2, dim=[1, 2, 3])
        return s_pixel


def train_dae(
    dae_model: MRIDenoisingAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 15,
    lr: float = 1e-3,
    noise_factor: float = 0.10,
    device: torch.device = torch.device('cpu'),
    save_path: Optional[str] = None
) -> Dict[str, Any]:
    """Trains DAE on clean MRI training scans with synthetic noise corruption."""
    dae_model.to(device)
    optimizer = torch.optim.Adam(dae_model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    criterion = nn.MSELoss()

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float('inf')

    for epoch in range(epochs):
        dae_model.train()
        train_loss = 0.0
        n_batches = 0
        
        for batch in train_loader:
            # batch can be (pixel_imgs, norm_imgs, labels, paths) or (pixel_imgs, labels)
            imgs = batch[0].to(device)
            # Add Gaussian noise and clamp to [0, 1]
            noise = torch.randn_like(imgs) * noise_factor
            noisy_imgs = torch.clamp(imgs + noise, 0.0, 1.0)
            
            optimizer.zero_grad()
            reconstructed = dae_model(noisy_imgs)
            loss = criterion(reconstructed, imgs)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            n_batches += 1
            
        avg_train = train_loss / max(n_batches, 1)
        
        # Validation
        dae_model.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch[0].to(device)
                noise = torch.randn_like(imgs) * noise_factor
                noisy_imgs = torch.clamp(imgs + noise, 0.0, 1.0)
                rec = dae_model(noisy_imgs)
                val_loss += criterion(rec, imgs).item()
                n_val += 1
        avg_val = val_loss / max(n_val, 1)
        scheduler.step(avg_val)
        
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        
        if avg_val < best_val_loss and save_path:
            best_val_loss = avg_val
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(dae_model.state_dict(), save_path)
            
    return history
