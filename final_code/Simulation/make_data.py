# -*- coding: utf-8 -*-
"""
Created on Sun Sep 27 15:19:47 2026

@author: shuaishuai
"""


import numpy as np
import torch
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.ndimage import rotate

from scipy.signal import fftconvolve
from matplotlib.colors import PowerNorm
from scipy.ndimage import uniform_filter1d
import glob,os
from tqdm import tqdm
from scipy.signal import convolve2d


import numpy as np
from matplotlib.colors import Normalize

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
        x0 = x
        x = self.res_blocks(x)
        #x = x + x0
        # 输出处理
        hr_output = self.output_processor(x)
        lr_output = self.psf_conv(hr_output)
        
        return hr_output,lr_output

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


import os
import glob
import numpy as np
import torch
from astropy.io import fits





kernel1=np.load('kernel_1.npy')




# ---------- 0. 路径配置 ----------
src_dir = r'3channel'
dst_dir = r'simulation/data'
os.makedirs(dst_dir, exist_ok=True)

# 匹配所有 fits 文件（q 开头的也行，直接 *.fits 就行）
file_list = sorted(glob.glob(os.path.join(src_dir, '*.fits')))
print(f'共找到 {len(file_list)} 个文件')

# ---------- 1. 加载模型（只做一次！）----------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checkpoint = torch.load(
    'checkpoint.pth',
    map_location=device
)
model1 = ResNetRegressor().to(device)
model1.load_state_dict(checkpoint['model_dict'])
model1.eval()
print('模型加载完成，设备：', device)

# ---------- 2. 逐文件推理 ----------
with torch.no_grad():
    for idx, file in enumerate(file_list):
        fname = os.path.basename(file)
        try:
            # 读取 fits（假设与你原来一样是 data[0], data[1], data[2]）
            data, hd = fitsread(file)   # 或 fitsread(file)
            data = np.nan_to_num(data, nan=0.0).astype(np.float32)

            # 与训练/测试时保持一致：第 0 通道 ×100，取前 2 通道作为输入
            im465 = data[2].copy()
            data[0] *= 100
            inputim = data[:2]                            # (2, H, W)

            # 组装张量 [1, 2, H, W]
            input_tensor = torch.from_numpy(inputim).unsqueeze(0).float().to(device)

            # 前向
            hr, lr = model1(input_tensor)

            hr_np = hr.squeeze().cpu().numpy()            # (H, W)
            lr_np = lr.squeeze().cpu().numpy()            # (H, W)
            
            # 卷积PSF
            lr1 = convolve2d(hr_np, kernel1, mode='same')

            # 堆成 (2, H, W)
            out = np.stack([hr_np, lr1], axis=0).astype(np.float32)

            # 保存 fits，文件名与原来一致
            out_path = os.path.join(dst_dir, fname)
            fits.writeto(out_path, out,header=hd, overwrite=True)

            print(f'[{idx+1}/{len(file_list)}] 已保存 {fname}  shape={out.shape}')

        except Exception as e:
            print(f'[跳过] {fname} 出错: {e}')
            continue
