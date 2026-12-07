
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.utils.data import Dataset, DataLoader
from astropy.io import fits
import os
import numpy as np
from sklearn.model_selection import train_test_split
from scipy.fft import fft2, ifft2, fftshift, ifftshift
import torch.fft as fft
from skimage.util import img_as_float
import h5py
from torch.utils import data
import glob,os,random,pickle
import jkf.sim2 as sim
from scipy.ndimage import uniform_filter1d


#####################构建ResNet模型###############
import torch.nn as nn


class MultiScaleFusion(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 每个分支输出 1/4 的通道数，拼接后正好等于 out_channels
        inter_channels = out_channels // 4
        
        # 分支1：标准 3×3 卷积 (感受野 3×3)
        self.conv1 = nn.Conv2d(in_channels, inter_channels, 3, padding=1, dilation=1)
        # 分支2：空洞率 2 (感受野 5×5)
        self.conv2 = nn.Conv2d(in_channels, inter_channels, 3, padding=2, dilation=2)
        # 分支3：空洞率 3 (感受野 7×7)
        self.conv3 = nn.Conv2d(in_channels, inter_channels, 3, padding=3, dilation=3)
        # 分支4：恒等映射 (1×1 卷积保持线性)
        self.conv_id = nn.Conv2d(in_channels, inter_channels, 1)
        
        # 融合层：拼接后通道数为 out_channels，再映射回 out_channels
        self.fuse = nn.Conv2d(out_channels, out_channels, 1)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        # 各分支前向 + 激活（恒等分支不加激活，保留线性）
        x1 = self.act(self.conv1(x))
        x2 = self.act(self.conv2(x))
        x3 = self.act(self.conv3(x))
        x_id = self.conv_id(x)
        
        # 通道拼接 → (B, out_channels, H, W)
        out = torch.cat([x1, x2, x3, x_id], dim=1)
        # 1×1 融合 + 残差连接
        out = self.fuse(out)
        return out + x   # 残差学习


class ReBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(in_channels)
        self.se = ChannelAttention(in_channels, reduction=16)
    
    def forward(self, x):
        residual = x
        x = self.conv1(x)
       # x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
       # x = self.bn2(x)
       # x = self.se(x)###通道注意力
        x += residual
        return self.relu(x)

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)          # 全局平均池化 -> 形状 [B, C, 1, 1]
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),  # 缩减通道
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),  # 恢复通道
            nn.Sigmoid()                                             # 输出0~1的权重
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)          # 压缩为 [B, C]
        y = self.fc(y).view(b, c, 1, 1)          # 扩展为 [B, C, 1, 1]
        return x * y                             # 逐通道加权
    
class ResNetRegressor2(nn.Module):
    def __init__(self, psf_size=31, psf_sigma=1.5, num_blocks=6):
        super().__init__()
        
        self.initial = nn.Sequential(
            nn.BatchNorm2d(1),
            nn.Conv2d(1, 64, 3, padding=1), #卷积
            nn.ReLU(inplace=True),           #激活函数
            
        )
       
        self.res_blocks = nn.Sequential()
        for i in range(num_blocks):
            self.res_blocks.add_module(f'res_block_{i}', ReBlock(64))
            
        # 多尺度特征增强模块
        self.multi_scale = MultiScaleFusion(in_channels=64, out_channels=64)
        
        # 添加通道注意力模块
        self.channel_attention = ChannelAttention(channels=64, reduction=8)
        # 输出处理层
        self.output_processor = nn.Sequential(
            nn.Conv2d(64, 1, 5, padding=2),  # 最终输出通道
            nn.ReLU(inplace=True)
        )
        
        # 创建固定的PSF卷积层
        self.psf_conv = self.create_fixed_conv('D:/ftpshare/wangyun/align_sutri21.1/Re_enhance/model/origin_939/rot/kernel_l1_cut.npy')
        
    
    def create_fixed_conv(self, kernel_path):
        """从npy文件创建固定的卷积层"""
        
        # 加载卷积核
        kernel = np.load(kernel_path)
        
        # 添加batch和channel维度 [1, 1, H, W]
        kernel_tensor = torch.from_numpy(kernel).float()
        
        # 创建卷积层
        kernel_size = kernel[0][0].shape
        conv_layer = nn.Conv2d(
            in_channels=1, 
            out_channels=1, 
            kernel_size=kernel_size,
            padding=tuple(k//2 for k in kernel_size),  # 自动计算padding
            bias=False  # 通常PSF卷积不需要偏置
        )
        
        # 设置权重并从numpy文件初始化
        conv_layer.weight.data = kernel_tensor
        conv_layer.weight.requires_grad = False  # 固定权重，不进行训练
        
        return conv_layer
            
    def forward(self, x):
        
        x = self.initial(x)
        x = self.res_blocks(x)
        # 输出处理
        residual = self.output_processor(x)  
        hr_output = residual
        lr_output = self.psf_conv(hr_output)
        
        return hr_output,lr_output

