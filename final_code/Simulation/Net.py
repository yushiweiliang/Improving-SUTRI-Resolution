# -*- coding: utf-8 -*-
"""
Created on Sun Sep 27 17:22:24 2026

@author: shuaishuai
"""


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
############ RL退卷积 ###################








############## CNN ###############
class ResBlock(nn.Module):
    def __init__(self, in_channels, conv_size):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, in_channels, conv_size, padding = conv_size//2)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels, in_channels, conv_size, padding = conv_size//2)
    
    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x += residual
        return self.relu(x)


import numpy as np

def add_noise_random(image,
                     gauss_sigma_range=(0.001, 0.05),   # 高斯强度：相对背景std的比例
                     poisson_scale_range=(10, 100),     # 泊松增益：越大噪声越弱
                     per_channel=True,
                     bg_clip=3.0,                        # 用 (median ± bg_clip*MAD) 估背景std
                     seed=None):
    """
    给图像随机加高斯 + 泊松噪声。

    参数
    ----------
    image : np.ndarray
        (H,W) 或 (C,H,W)，float32。
    gauss_sigma_range : (lo, hi)
        高斯噪声相对强度范围。实际 sigma = U(lo,hi) * 背景std。
        设成 (0, 0) 表示不加高斯。
    poisson_scale_range : (lo, hi)
        泊松增益范围，每次从 U(lo,hi) 采样一个值。
        越大 → 噪声越弱。设成 None 表示不加泊松。
    per_channel : bool
        是否每个通道独立采样噪声强度。
    bg_clip : float
        用 MAD 估背景 std 时，剔除离群像素的阈值倍数。
    seed : int or None

    返回
    -------
    与输入同形状的加噪图像 (float32)
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    arr = image.astype(np.float32)
    was_2d = (arr.ndim == 2)
    if was_2d:
        arr = arr[None, ...]           # (1,H,W)

    out = arr.copy()
    C = out.shape[0]

    # ---------- 1. 估计每通道的背景 std（用 MAD，抗亮源干扰） ----------
    def bg_std(x):
        med = np.median(x)
        mad = np.median(np.abs(x - med))
        sigma = 1.4826 * mad
        if sigma <= 0:                 # 极端情况退化为全局 std
            sigma = x.std()
        return float(sigma)

    if per_channel:
        sigmas = np.array([bg_std(out[c]) for c in range(C)])
    else:
        sigmas = np.full(C, bg_std(out))

    # ---------- 2. 高斯噪声：每次随机采样一个相对强度 ----------
    if gauss_sigma_range is not None and gauss_sigma_range[1] > 0:
        for c in range(C):
            rel = rng.uniform(*gauss_sigma_range)      # 随机强度
            sigma = rel * sigmas[c]                    # 绝对强度 = 相对 * 背景std
            noise = rng.normal(0.0, sigma, size=out[c].shape).astype(np.float32)
            out[c] += noise

    # ---------- 3. 泊松噪声 ----------
    if poisson_scale_range is not None:
        for c in range(C):
            scale = rng.uniform(*poisson_scale_range)  # 每次随机
            # 可选：让泊松强度也随图像能量自适应，避免暗图过噪
            # 这里用一个温和的归一化，把信号缩放到 [0, scale] 内
            x = out[c]
            x_min = x.min()
            x_shift = x - x_min if x_min < 0 else x
            x_pos = np.maximum(x_shift, 0)

            # 泊松重采样：期望值不变，方差 ≈ x_pos / scale
            pois = rng.poisson(x_pos * scale) / scale
            if x_min < 0:
                pois = pois + x_min

            out[c] = pois.astype(np.float32)

    return out[0] if was_2d else out






from scipy import signal
    
def create_2d_window(shape, window_type='hann'):
    """
    使用scipy创建2D窗函数（更多选项）
    """
    rows, cols = shape
    
    
    # 使用scipy的get_window函数，支持更多窗类型
    window_1d_y = signal.get_window(window_type, rows)
    window_1d_x = signal.get_window(window_type, cols)
    
    
    window_2d = np.outer(window_1d_y, window_1d_x)
    return window_2d

def average_radial_power_spectrum2(image, pixel_size=1.22, window_type='hann',mode=0):
    """
    计算图像的平均径向功率谱，横坐标为空间周期（角秒）
    
    参数:
        image: 输入图像 (2D numpy数组)
        pixel_size: 像素尺寸，单位角秒/像素，默认1.22
        window_type: 窗函数类型
        
    返回:
        spatial_periods: 空间周期（角秒），从大到小排列
        avg_power: 平均对数功率谱
    """
    # 步骤1: 图像预处理
    image = img_as_float(image)
    
    # 步骤1.5: 应用窗函数减少边界效应
    window = create_2d_window(image.shape, window_type)
    image = image * window

    # 步骤2: 二维傅里叶变换
    fft_image = fft2(image)
    fft_shifted = fftshift(fft_image)  # 将零频率移到中心
    
    # 步骤3: 计算功率谱 (|F|^2)
    magnitude = np.abs(fft_shifted)
    if mode==0:
        power_spectrum = magnitude ** 2
    
        # 步骤4: 计算对数功率谱 (log(1 + power))
        log_power = np.log(1 + power_spectrum)
    else:
        power_spectrum = magnitude  
        log_power = np.log(1 + power_spectrum)

    # 步骤5: 创建极坐标网格
    rows, cols = image.shape
    center_row, center_col = rows // 2, cols // 2

    # 创建网格坐标
    y, x = np.indices((rows, cols))
    y = y - center_row
    x = x - center_col

    # 转换为极坐标
    rho = np.sqrt(x ** 2 + y ** 2)  # 径向距离（像素单位）
    
    # 步骤6: 沿径向平均
    # 最大半径对应Nyquist频率（0.5 cycles/pixel）
    # 像素距离转换为归一化频率：freq = rho / min(rows, cols)
    r_max = min(rows, cols) // 2  # 最大半径（像素单位）
    radial_bins = np.arange(0, r_max, 1.0)  # 径向分箱（像素单位）
    
    # 转换为归一化频率（0-0.5）
    frequencies = radial_bins / min(rows, cols)
    
    radial_avg = np.zeros_like(radial_bins)

    # 对每个径向距离进行平均
    for i, r in enumerate(radial_bins):
        # 创建环形掩码 (r <= ρ < r+1)
        mask = (rho >= r) & (rho < r + 1)
        if np.any(mask):
            radial_avg[i] = np.mean(log_power[mask])
        else:
            radial_avg[i] = 0  # 处理空箱

    # 返回归一化频率和平均功率谱
    return frequencies, radial_avg


################ 

def random_position1(n):
        return (np.random.randint(0, n),np.random.randint(0, n))
    

        

#####################构建ResNet模型###############
import torch.nn as nn



class ReBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(in_channels)
        
    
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
            
        
        # 输出处理层
        self.output_processor = nn.Sequential(
            nn.Conv2d(64, 1, 5, padding=2),  # 最终输出通道
            nn.ReLU(inplace=True)
        )
        
        # 创建固定的PSF卷积层
        self.psf_conv = self.create_fixed_conv('D:/ftpshare/wangyun/align_sutri21.1/Re_enhance/dconv/simulation/model_ResNet/conv_kernel_5.npy')
        
    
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


WH=500
mask=(sim.disk(2048,2048,700))[np.newaxis]>0
imsize=500
scale=1 
class FitsSet(data.Dataset): #训练集数据
    def __init__(self,file):
        # 所有数据的绝对路径
        self.imgs=glob.glob(file)
    def __getitem__(self, index):
        img_path = self.imgs[index-1]
        dat,h = sim.fitsread(img_path)
        
        dat=(dat*mask)[:,WH:-WH,WH:-WH] #根据数据文件格式打开文件   
   
        high=dat[0].astype('float32')#高清图像
        low=dat[1].astype('float32') #低清图像
        
        #im=add_noise_random(low)#加噪声
        im=low + np.random.normal(0.0, 5, low.shape).astype('float32')
        h,w=low.shape
        #随机切大小有imsize的图像块
        for i in range(20):
            starth=0
            endh=h-imsize-1
            h0=random.randint(starth,endh)
            startw=0
            endw=w-imsize-1
            w0=random.randint(startw,endw)
            low0=low[h0*scale:(h0+imsize)*scale,w0*scale:(w0+imsize)*scale].astype('float32')
            if ((low0>500).sum()) >100:
                break
        high0=high[h0:h0+imsize,w0:w0+imsize].astype('float32')
        im0=im[h0:h0+imsize,w0:w0+imsize].astype('float32')
        #输入图像和标签数据的亚像元对齐，注意：如果输入和标签图像不是一种图像，不能做这一步
      
#
            
        high0=np.ascontiguousarray(high0, dtype=np.float32) #数据规整到连续内存空间，这步如果不做，有时候会有问题
        low0=np.ascontiguousarray(low0, dtype=np.float32)
        im0=np.ascontiguousarray(im0, dtype=np.float32)

        high0=torch.from_numpy(high0).unsqueeze(0) #对于单输入单输出的网络，要从二维图像，变为三维张量。其中第一维维图像通道数
        low0=torch.from_numpy(low0).unsqueeze(0)
        im0=torch.from_numpy(im0).unsqueeze(0)

        return im0, low0, high0

    def __len__(self):
        return len(self.imgs)
    


