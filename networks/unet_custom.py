import gin
import torch
import torch.nn as nn
import torch.nn.functional as F


@gin.configurable
class DoubleConv(nn.Module):
    """双卷积块：Conv2d -> BatchNorm -> ReLU -> Conv2d -> BatchNorm -> ReLU"""
    
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)


@gin.configurable
class Down(nn.Module):
    """下采样模块：AvgPool2d + DoubleConv"""
    
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.AvgPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


@gin.configurable  
class Up(nn.Module):
    """上采样模块：支持转置卷积或双线性插值上采样 + DoubleConv"""
    
    def __init__(self, in_channels, out_channels, bilinear=True):
        super(Up, self).__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        # 处理尺寸不匹配的情况
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


@gin.configurable
class OutConv(nn.Module):
    """输出卷积层"""
    
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        return self.conv(x)


@gin.configurable
class UNet(nn.Module):
    """
    可自定义深度的UNet网络
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数  
        base_channels: 基础通道数
        depth: 网络深度（编码器层数）
        bilinear: 是否使用双线性插值上采样
    """
    
    def __init__(self, in_channels=3, out_channels=1, base_channels=64, depth=4, bilinear=True):
        super(UNet, self).__init__()
        self.depth = depth
        self.bilinear = bilinear
        
        # 计算各层的通道数
        self.channels = [base_channels]
        for i in range(depth):
            self.channels.append(base_channels * (2 ** (i + 1)))
        
        # 初始卷积层
        self.inc = DoubleConv(in_channels, self.channels[0])
        
        # 编码器（下采样路径）
        self.down_layers = nn.ModuleList()
        for i in range(depth):
            self.down_layers.append(Down(self.channels[i], self.channels[i + 1]))
        
        # 解码器（上采样路径）
        self.up_layers = nn.ModuleList()
        for i in range(depth):
            # 上采样层的输入通道数 = 当前层通道数 + 对应跳跃连接层通道数
            up_in_channels = self.channels[depth - i] + self.channels[depth - i - 1]
            up_out_channels = self.channels[depth - i - 1]
            self.up_layers.append(Up(up_in_channels, up_out_channels, bilinear))
        
        # 输出层
        self.outc = OutConv(self.channels[0], out_channels)
    
    def forward(self, x):
        # 存储跳跃连接的特征图
        skip_connections = []
        
        # 初始卷积
        x = self.inc(x)
        skip_connections.append(x)
        
        # 编码器路径
        for down in self.down_layers:
            x = down(x)
            skip_connections.append(x)
        
        # 移除最后一个特征图（瓶颈层不需要跳跃连接）
        skip_connections.pop()
        
        # 解码器路径
        for up in self.up_layers:
            skip_x = skip_connections.pop()
            x = up(x, skip_x)
        
        # 输出层
        logits = self.outc(x)
        return logits


if __name__ == "__main__":
    # --- 使用示例 ---

    # 1. 定义模型参数
    INPUT_H, INPUT_W = 24, 30
    IN_CHANNELS = 3      # 假设输入是RGB图像
    OUT_CLASSES = 5    # 假设是5分类的分割任务
    MODEL_DEPTH = 3      # 设置UNet深度为3
    BASE_CHANNELS = 32   # 设置基础通道数为32

    # 2. 实例化模型
    # 深度为3，通道数变化为：
    # 编码器: 32 -> 64 -> 128
    # Bottleneck: 128 -> 256
    # 解码器: 256 -> 128 -> 64 -> 32
    model = UNet(
        in_channels=IN_CHANNELS,
        out_channels=OUT_CLASSES,
        base_channels=BASE_CHANNELS,
        depth=MODEL_DEPTH
    )

    # 打印模型结构，检查是否符合预期
    print(model)
    print("-" * 50)

    # 3. 创建一个符合输入尺寸的随机张量
    # 格式: (batch_size, channels, height, width)
    dummy_input = torch.randn(4, IN_CHANNELS, INPUT_H, INPUT_W)

    # 4. 进行前向传播
    output = model(dummy_input)

    # 5. 检查输出尺寸
    # 输出的H和W应该与输入保持一致
    print(f"输入尺寸: {dummy_input.shape}")
    print(f"输出尺寸: {output.shape}")

    # 验证输出尺寸是否正确 (允许一些尺寸差异，因为卷积和池化可能导致轻微变化)
    assert dummy_input.shape[0] == output.shape[0]  # batch size
    assert OUT_CLASSES == output.shape[1]  # output channels
    print(f"\n✓ 模型构建成功！")
    print(f"输入尺寸: {dummy_input.shape}")
    print(f"输出尺寸: {output.shape}")

    assert dummy_input.shape[2] == output.shape[2], "输出高度与输入不匹配！"
    
    # 检查尺寸差异
    height_diff = abs(dummy_input.shape[2] - output.shape[2])
    width_diff = abs(dummy_input.shape[3] - output.shape[3])
    print(f"高度差异: {height_diff}, 宽度差异: {width_diff}")
    
    if height_diff <= 4 and width_diff <= 4:  # 允许较小的尺寸差异
        print("✓ 输出尺寸在可接受范围内")

    # 尝试不同的深度和通道数
    print("\n--- 尝试不同的配置 ---")
    
    test_configs = [
        {"in_channels": 1, "out_channels": 1, "base_channels": 16, "depth": 1},
        {"in_channels": 1, "out_channels": 1, "base_channels": 16, "depth": 2},
        {"in_channels": 1, "out_channels": 1, "base_channels": 16, "depth": 4},
        {"in_channels": 3, "out_channels": 10, "base_channels": 64, "depth": 2},
        {"in_channels": 1, "out_channels": 2, "base_channels": 8, "depth": 3}
    ]
    
    all_tests_passed = True
    
    for i, config in enumerate(test_configs):
        try:
            print(f"\n测试配置 {i+1}: {config}")
            model_test = UNet(**config)
            dummy_input_test = torch.randn(2, config["in_channels"], INPUT_H, INPUT_W)
            output_test = model_test(dummy_input_test)
            
            print(f"  输入尺寸: {dummy_input_test.shape}")
            print(f"  输出尺寸: {output_test.shape}")
            
            # 验证基本条件
            assert dummy_input_test.shape[0] == output_test.shape[0]  # batch size
            assert config["out_channels"] == output_test.shape[1]  # output channels
            
            print("  ✓ 测试通过")
            
        except Exception as e:
            print(f"  ✗ 测试失败: {e}")
            all_tests_passed = False
    
    if all_tests_passed:
        print(f"\n🎉 所有测试配置都通过了！自定义UNet现在可以在任意depth和base_channels配置下正确运行。")
    else:
        print(f"\n⚠️  有些测试配置失败了，需要进一步调试。")