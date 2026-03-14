# -*- coding: utf-8 -*-
"""
Simple model information viewer.
Prints total parameter count and basic info for a NeuralWave model.
"""

import os
import torch
import gin
import numpy as np
from neuralwave import NeuralWave

def print_model_info(config_file: str, model_path: str = None):
    """
    Print model parameter information.
    
    Args:
        config_file: Path to the configuration file.
        model_path: Path to model weights file (optional).
    """
    print("=" * 60)
    print("NeuralWave Model Information")
    print("=" * 60)
    
    device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    print(f"Loading config: {config_file}")
    gin.clear_config()
    if config_file and os.path.exists(config_file):
        gin.parse_config_file(config_file)
        print("✓ Config loaded successfully")
    else:
        print("⚠ Config file not found, using default settings")
    
    print("\nInitializing model...")
    model = NeuralWave()
    
    # Set wave environment with example coordinates (adjust as needed)
    lon = np.linspace(-180, 180, 10)
    lat = np.linspace(-90, 90, 10) 
    theta = np.linspace(0, 360, 12, endpoint=False)  # 12 directions
    freq = np.logspace(-1, 1, 25)  # 25 frequencies
    
    model.set_wave_environment(
        lon=torch.tensor(lon, dtype=torch.float32, device=device),
        lat=torch.tensor(lat, dtype=torch.float32, device=device),
        theta=torch.tensor(((180 - theta) % 360) * torch.pi / 180.0, dtype=torch.float32, device=device),
        freq=torch.tensor(freq, dtype=torch.float32, device=device)
    )
    
    model.to(device)
    
    if model_path and os.path.exists(model_path):
        print(f"Loading weights: {model_path}")
        try:
            checkpoint = torch.load(model_path, map_location=device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            print("✓ Weights loaded successfully")
        except Exception as e:
            print(f"⚠ Failed to load weights: {e}")
    else:
        print("No model weights provided, showing architecture with random weights")
    
    model.eval()
    
    total_params= sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    
    print("\n" + "=" * 60)
    print("MODEL PARAMETER SUMMARY")
    print("=" * 60)
    print(f"Total parameters:       {total_params:,}")
    print(f"Trainable parameters:   {trainable_params:,}")
    print(f"Non-trainable parameters: {non_trainable_params:,}")
    
    param_size_mb = total_params * 4 / (1024 * 1024)  # assuming float32, 4 bytes per param
    print(f"Estimated model size:   {param_size_mb:.2f} MB")
    
    # print("\n" + "=" * 60)
    # print("MODEL ARCHITECTURE")
    # print("=" * 60)
    
    # print(model)
    
    # print("\n" + "=" * 60)
    # print("WAVE ENVIRONMENT SETUP")
    # print("=" * 60)
    # print(f"Longitude points: {len(lon)}")
    # print(f"Latitude points:  {len(lat)}")
    # print(f"Direction bins:   {len(theta)}")
    # print(f"Frequency bins:   {len(freq)}")
    # print(f"Spatial grid:     {len(lon)} × {len(lat)}")
    # print(f"Spectral grid:    {len(theta)} × {len(freq)}")
    
    print("\n✓ Model info printed successfully!")

def main():
    """Main entry point — modify config paths here as needed."""
    
    # Config paths — modify as needed
    config_file = "./model_configs/model_MoEmlpParam_c5_sdnEmb2_NNTend.gin"
    # model_path = "./saved_models/best_model.pth"  # optional, set to None to skip loading weights
    model_path = None 
    
    try:
        print_model_info(config_file, model_path)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()