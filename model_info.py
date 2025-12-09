# -*- coding: utf-8 -*-
"""
简单的模型信息查看工具
用于打印NeuralWave模型的参数总量和基本信息
"""

import os
import torch
import gin
import numpy as np
from neuralwave import NeuralWave

def print_model_info(config_file: str, model_path: str = None):
    """
    打印模型参数信息
    
    Args:
        config_file: 配置文件路径
        model_path: 模型权重文件路径（可选）
    """
    print("=" * 60)
    print("NeuralWave Model Information")
    print("=" * 60)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # 加载gin配置
    print(f"Loading config: {config_file}")
    gin.clear_config()
    if config_file and os.path.exists(config_file):
        gin.parse_config_file(config_file)
        print("✓ Config loaded successfully")
    else:
        print("⚠ Config file not found, using default settings")
    
    # 创建模型
    print("\nInitializing model...")
    model = NeuralWave()
    
    # 设置波浪环境（使用示例值）
    # 这些是示例坐标，你可以根据实际需求修改
    lon = np.linspace(-180, 180, 10)
    lat = np.linspace(-90, 90, 10) 
    theta = np.linspace(0, 360, 12, endpoint=False)  # 12个方向
    freq = np.logspace(-1, 1, 25)  # 25个频率
    
    model.set_wave_environment(
        lon=torch.tensor(lon, dtype=torch.float32, device=device),
        lat=torch.tensor(lat, dtype=torch.float32, device=device),
        theta=torch.tensor(((180 - theta) % 360) * torch.pi / 180.0, dtype=torch.float32, device=device),
        freq=torch.tensor(freq, dtype=torch.float32, device=device)
    )
    
    model.to(device)
    
    # 加载权重（如果提供）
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
    
    # 计算参数总量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    
    print("\n" + "=" * 60)
    print("MODEL PARAMETER SUMMARY")
    print("=" * 60)
    print(f"Total parameters:       {total_params:,}")
    print(f"Trainable parameters:   {trainable_params:,}")
    print(f"Non-trainable parameters: {non_trainable_params:,}")
    
    # 计算模型大小（MB）
    param_size_mb = total_params * 4 / (1024 * 1024)  # 假设float32，4字节每参数
    print(f"Estimated model size:   {param_size_mb:.2f} MB")
    
    # print("\n" + "=" * 60)
    # print("MODEL ARCHITECTURE")
    # print("=" * 60)
    
    # 打印模型结构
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
    """主函数 - 可以在这里修改配置"""
    
    # 配置路径 - 根据需要修改
    config_file = "./model_configs/model_MoEmlpParam_c5_sdnEmb2_NNTend.gin"
    # model_path = "./saved_models/best_model.pth"  # 可选，设为None跳过权重加载
    model_path = None 
    
    try:
        print_model_info(config_file, model_path)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()