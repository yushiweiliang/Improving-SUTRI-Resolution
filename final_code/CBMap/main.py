# -*- coding: utf-8 -*-
"""
Created on Tue Apr  8 11:18:35 2025

@author: shuaishuai
"""

import random
import numpy as np
import glob,os
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import h5py

#import align

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error,mean_absolute_error, r2_score
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve2d, fftconvolve
import cv2
from astropy.io import fits
from skimage import data, color, transform
from skimage.util import img_as_float
#from Net import DenseNetRegressor, HDF5Dataset



def showim(im,k=3,cmap='gray',title=''):
    """Show image"""
    mi = np.max([im.min(), im.mean() - k * im.std()])
    mx = np.min([im.max(), im.mean() + k * im.std()])
    if len(im.shape) == 3:
        plt.imshow(im, vmin=mi, vmax=mx,cmap=cmap)
    else:
        plt.imshow(im, vmin=mi, vmax=mx, cmap=cmap,interpolation='bicubic')

    plt.title(title)
    return

def fitsread(filein):
    head = '  '
    hdul = fits.open(filein)

    try:
        data0 = hdul[0].data.astype(np.float32)
        head = hdul[0].header
    except:
        hdul.verify('silentfix')
        data0 = hdul[1].data
        head = hdul[1].header

    return data0, head



def average_radial_power_spectrum(image):
    """
    计算图像的平均径向功率谱

    参数:
        image: 输入图像 (2D numpy数组)

    返回:
        radii: 径向频率 (1D数组)
        avg_power: 平均对数功率谱 (1D数组)
    """
    # 步骤1: 图像预处理

    # 将图像转换为浮点数
    image = img_as_float(image)

    # 步骤2: 二维傅里叶变换
    fft_image = fft2(image)
    fft_shifted = fftshift(fft_image)  # 将零频率移到中心

    # 步骤3: 计算功率谱 (|F|^2)
    magnitude = np.abs(fft_shifted)
    power_spectrum = magnitude ** 2

    # 步骤4: 计算对数功率谱 (log(1 + power))
    log_power = np.log10(1 + power_spectrum)

    # 步骤5: 创建极坐标网格
    rows, cols = image.shape
    center_row, center_col = rows // 2, cols // 2

    # 创建网格坐标
    y, x = np.indices((rows, cols))
    y = y - center_row
    x = x - center_col

    # 转换为极坐标
    rho = np.sqrt(x ** 2 + y ** 2)  # 径向距离
    theta = np.arctan2(y, x)  # 角度

    # 步骤6: 沿径向平均
    r_max = min(rows, cols) // 2  # 最大半径 (Nyquist频率)
    radial_bins = np.arange(0, r_max, 1.0)  # 径向分箱
    radial_avg = np.zeros_like(radial_bins)

    # 对每个径向距离进行平均
    for i, r in enumerate(radial_bins):
        # 创建环形掩码 (r <= ρ < r+1)
        mask = (rho >= r) & (rho < r + 1)
        if np.any(mask):
            radial_avg[i] = np.mean(log_power[mask])
        else:
            radial_avg[i] = 0  # 处理空箱

    # 返回径向距离和平均功率谱
    return radial_bins, radial_avg




#####################构建ResNet模型###############
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, 1, padding=0)
        self.bn = nn.BatchNorm2d(in_channels)
        #self.relu = nn.ReLU(inplace=True)
        self.relu = nn.LeakyReLU(negative_slope=0.1)
        self.conv2 = nn.Conv2d(in_channels, in_channels, 1, padding=0)
        #self.bn2 = nn.BatchNorm2d(in_channels)
    
    def forward(self, x):
        residual = x
        
        x = self.conv1(x)
        #x = self.bn(x)
        x = self.relu(x)
        
        x = self.conv2(x)
        #x = self.bn(x)
        x += residual
        
        return self.relu(x)


class ResNetRegressor(nn.Module):
    def __init__(self, psf_size=31, psf_sigma=1.5, num_blocks=6):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(2)
        self.initial = nn.Sequential(
            #nn.BatchNorm2d(2),
            nn.Conv2d(2, 64, 1, padding=0), #卷积
            #nn.BatchNorm2d(64),             #归一化
            nn.LeakyReLU(negative_slope=0.1)
            #nn.ReLU(inplace=True),           #激活函数
            
        )
       
        self.res_blocks = nn.Sequential()
        for i in range(num_blocks):
            self.res_blocks.add_module(f'res_block_{i}', ResidualBlock(64))
            
        # 输出处理层
        self.output_processor = nn.Sequential(
            nn.Conv2d(64, 1, 1, padding=0),  # 最终输出通道
            #nn.LeakyReLU(negative_slope=0.1)
            nn.ReLU(inplace=True)
        )
        
        self.psf_conv = nn.Conv2d(1, 1, kernel_size=psf_size, padding=psf_size//2, bias=False) # 保持空间尺寸
        #self._initialize_psf(psf_size, psf_sigma)
        
            
    def forward(self, x):
        #x =  self.bn0(x)
        x = self.initial(x)
        x = self.res_blocks(x)
        
        # 输出处理
        hr_output = self.output_processor(x)
        lr_output = self.psf_conv(hr_output)
        
        return hr_output,lr_output





file='q_SUTRI_2022-09-04T061616Z.l0.fits'
data,hd = fitsread(file)
print(np.shape(data))

low = data[:2].astype(np.float32).copy()
low[0] *= 100

# 加载模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

checkpoint = torch.load('checkpoint.pth')
model = ResNetRegressor().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
model.load_state_dict(checkpoint['model_dict'])    #模型


criterion = nn.MSELoss()


model.eval()

# 添加批次维度和通道维度
input_tensor = torch.from_numpy(low).unsqueeze(0).float().to(device)
# 形状: [1, 1, H, W]

# ---------- 4. 模型推理 ----------
with torch.no_grad():
    hr, lr = model(input_tensor)


# 转回 numpy（去掉批次和通道维度）
hr_np = hr.squeeze().cpu().numpy()  
lr_np = lr.squeeze().cpu().numpy()


plt.figure()
showim(data[0],title='im304')
plt.figure()
showim(data[1],title='im171')
plt.figure()
showim(data[2],title='im465')
plt.figure()
showim(lr_np,title='lr')
plt.figure()
showim(hr_np,title='hr')

plt.show()

    
