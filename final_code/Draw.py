# -*- coding: utf-8 -*-
"""
Created on Fri Mar 27 20:52:16 2026

@author: shuaishuai
"""

import numpy as np
import glob,os
import matplotlib.pyplot as plt
from tqdm import tqdm
import h5py

import sunpy
import sunpy.visualization.colormaps
from mpl_toolkits.mplot3d import Axes3D
from astropy.io import fits
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator
from skimage.util import img_as_float
from scipy.fft import fft2, ifft2, fftshift, ifftshift


def sutri465():
    

    import numpy as np
    import matplotlib as mpl

    cmap465 = [[0., 0., 0.],
               [0.00784314, 0., 0.00392157],
               [0.01960784, 0., 0.01176471],
               [0.02745098, 0., 0.01960784],
               [0.03921569, 0., 0.02745098],
               [0.04705882, 0., 0.03529412],
               [0.05882353, 0.00392157, 0.04313725],
               [0.07058824, 0.00392157, 0.04705882],
               [0.07843137, 0.00392157, 0.05490196],
               [0.09019608, 0.00392157, 0.0627451],
               [0.09803922, 0.00392157, 0.07058824],
               [0.10980392, 0.00784314, 0.07843137],
               [0.12156863, 0.00784314, 0.08627451],
               [0.12941176, 0.00784314, 0.09019608],
               [0.14117647, 0.00784314, 0.09803922],
               [0.14901961, 0.00784314, 0.10588235],
               [0.16078431, 0.01176471, 0.11372549],
               [0.16862745, 0.01176471, 0.12156863],
               [0.18039216, 0.01176471, 0.12941176],
               [0.19215686, 0.01176471, 0.13333333],
               [0.2, 0.01176471, 0.14117647],
               [0.21176471, 0.01568627, 0.14901961],
               [0.21960784, 0.01568627, 0.15686275],
               [0.23137255, 0.01568627, 0.16470588],
               [0.24313725, 0.01568627, 0.17254902],
               [0.25098039, 0.01568627, 0.17647059],
               [0.2627451, 0.01960784, 0.18431373],
               [0.27058824, 0.01960784, 0.19215686],
               [0.28235294, 0.01960784, 0.2],
               [0.29019608, 0.01960784, 0.20784314],
               [0.30196078, 0.01960784, 0.21568627],
               [0.31372549, 0.02352941, 0.21960784],
               [0.32156863, 0.02352941, 0.22745098],
               [0.33333333, 0.02352941, 0.23529412],
               [0.34117647, 0.02352941, 0.24313725],
               [0.35294118, 0.02352941, 0.25098039],
               [0.36470588, 0.02745098, 0.25882353],
               [0.37254902, 0.02745098, 0.2627451],
               [0.38431373, 0.02745098, 0.27058824],
               [0.39215686, 0.02745098, 0.27843137],
               [0.40392157, 0.02745098, 0.28627451],
               [0.41176471, 0.02745098, 0.29411765],
               [0.42352941, 0.03137255, 0.30196078],
               [0.43529412, 0.03137255, 0.30588235],
               [0.44313725, 0.03137255, 0.31372549],
               [0.45490196, 0.03137255, 0.32156863],
               [0.4627451, 0.03137255, 0.32941176],
               [0.4745098, 0.03529412, 0.3372549],
               [0.48627451, 0.03529412, 0.34509804],
               [0.49411765, 0.03529412, 0.34901961],
               [0.50588235, 0.03529412, 0.35686275],
               [0.51372549, 0.03529412, 0.36470588],
               [0.5254902, 0.03921569, 0.37254902],
               [0.53333333, 0.03921569, 0.38039216],
               [0.54509804, 0.03921569, 0.38823529],
               [0.55686275, 0.03921569, 0.39215686],
               [0.56470588, 0.03921569, 0.4],
               [0.57647059, 0.04313725, 0.40784314],
               [0.58431373, 0.04313725, 0.41568627],
               [0.59607843, 0.04313725, 0.42352941],
               [0.60784314, 0.04313725, 0.43137255],
               [0.61568627, 0.04313725, 0.43529412],
               [0.62745098, 0.04705882, 0.44313725],
               [0.63529412, 0.04705882, 0.45098039],
               [0.64705882, 0.04705882, 0.45882353],
               [0.65490196, 0.04705882, 0.46666667],
               [0.66666667, 0.04705882, 0.4745098],
               [0.67843137, 0.05098039, 0.47843137],
               [0.68627451, 0.05098039, 0.48627451],
               [0.69803922, 0.05098039, 0.49411765],
               [0.70588235, 0.05098039, 0.50196078],
               [0.71764706, 0.05098039, 0.50980392],
               [0.72941176, 0.05490196, 0.51764706],
               [0.73333333, 0.05882353, 0.52156863],
               [0.74117647, 0.06666667, 0.5254902],
               [0.74509804, 0.0745098, 0.52941176],
               [0.75294118, 0.07843137, 0.52941176],
               [0.75686275, 0.08627451, 0.53333333],
               [0.76470588, 0.09019608, 0.5372549],
               [0.76862745, 0.09803922, 0.54117647],
               [0.77647059, 0.10588235, 0.54509804],
               [0.78039216, 0.10980392, 0.54509804],
               [0.78431373, 0.11764706, 0.54901961],
               [0.79215686, 0.12156863, 0.55294118],
               [0.79607843, 0.12941176, 0.55686275],
               [0.80392157, 0.13333333, 0.55686275],
               [0.80784314, 0.14117647, 0.56078431],
               [0.81568627, 0.14901961, 0.56470588],
               [0.81960784, 0.15294118, 0.56862745],
               [0.82745098, 0.16078431, 0.57254902],
               [0.83137255, 0.16470588, 0.57254902],
               [0.83921569, 0.17254902, 0.57647059],
               [0.84313725, 0.18039216, 0.58039216],
               [0.85098039, 0.18431373, 0.58431373],
               [0.85490196, 0.19215686, 0.58431373],
               [0.8627451, 0.19607843, 0.58823529],
               [0.86666667, 0.20392157, 0.59215686],
               [0.87058824, 0.21176471, 0.59215686],
               [0.8745098, 0.21568627, 0.59607843],
               [0.8745098, 0.22352941, 0.59607843],
               [0.87843137, 0.23137255, 0.59607843],
               [0.88235294, 0.23529412, 0.6],
               [0.88627451, 0.24313725, 0.6],
               [0.89019608, 0.24705882, 0.6],
               [0.89411765, 0.25490196, 0.60392157],
               [0.89411765, 0.2627451, 0.60392157],
               [0.89803922, 0.26666667, 0.60392157],
               [0.90196078, 0.2745098, 0.60392157],
               [0.90588235, 0.28235294, 0.60784314],
               [0.90980392, 0.28627451, 0.60784314],
               [0.90980392, 0.29411765, 0.60784314],
               [0.91372549, 0.29803922, 0.61176471],
               [0.91764706, 0.30588235, 0.61176471],
               [0.92156863, 0.31372549, 0.61176471],
               [0.9254902, 0.31764706, 0.61568627],
               [0.9254902, 0.3254902, 0.61568627],
               [0.92941176, 0.33333333, 0.61568627],
               [0.93333333, 0.3372549, 0.61960784],
               [0.9372549, 0.34509804, 0.61960784],
               [0.94117647, 0.34901961, 0.61960784],
               [0.94509804, 0.35686275, 0.62352941],
               [0.94509804, 0.36470588, 0.62352941],
               [0.94901961, 0.36862745, 0.62352941],
               [0.95294118, 0.37647059, 0.62352941],
               [0.95686275, 0.38431373, 0.62745098],
               [0.96078431, 0.38823529, 0.62745098],
               [0.96078431, 0.39607843, 0.62745098],
               [0.96470588, 0.4, 0.63137255],
               [0.96862745, 0.40784314, 0.63137255],
               [0.96862745, 0.41568627, 0.63529412],
               [0.96862745, 0.41960784, 0.63529412],
               [0.96862745, 0.42745098, 0.63921569],
               [0.96862745, 0.43529412, 0.64313725],
               [0.96862745, 0.44313725, 0.64313725],
               [0.97254902, 0.44705882, 0.64705882],
               [0.97254902, 0.45490196, 0.64705882],
               [0.97254902, 0.4627451, 0.65098039],
               [0.97254902, 0.46666667, 0.65490196],
               [0.97254902, 0.4745098, 0.65490196],
               [0.97254902, 0.48235294, 0.65882353],
               [0.97254902, 0.49019608, 0.6627451],
               [0.97254902, 0.49411765, 0.6627451],
               [0.97254902, 0.50196078, 0.66666667],
               [0.97254902, 0.50980392, 0.66666667],
               [0.97647059, 0.51764706, 0.67058824],
               [0.97647059, 0.52156863, 0.6745098],
               [0.97647059, 0.52941176, 0.6745098],
               [0.97647059, 0.5372549, 0.67843137],
               [0.97647059, 0.54117647, 0.68235294],
               [0.97647059, 0.54901961, 0.68235294],
               [0.97647059, 0.55686275, 0.68627451],
               [0.97647059, 0.56470588, 0.68627451],
               [0.97647059, 0.56862745, 0.69019608],
               [0.97647059, 0.57647059, 0.69411765],
               [0.97647059, 0.58431373, 0.69411765],
               [0.98039216, 0.58823529, 0.69803922],
               [0.98039216, 0.59607843, 0.70196078],
               [0.98039216, 0.60392157, 0.70196078],
               [0.98039216, 0.61176471, 0.70588235],
               [0.98039216, 0.61568627, 0.70588235],
               [0.98039216, 0.62352941, 0.70980392],
               [0.98039216, 0.62745098, 0.70980392],
               [0.98039216, 0.63137255, 0.71372549],
               [0.98039216, 0.63921569, 0.71372549],
               [0.98039216, 0.64313725, 0.71372549],
               [0.98039216, 0.64705882, 0.71764706],
               [0.98039216, 0.65098039, 0.71764706],
               [0.98039216, 0.65490196, 0.71764706],
               [0.98431373, 0.6627451, 0.72156863],
               [0.98431373, 0.66666667, 0.72156863],
               [0.98431373, 0.67058824, 0.72156863],
               [0.98431373, 0.6745098, 0.7254902],
               [0.98431373, 0.67843137, 0.7254902],
               [0.98431373, 0.68235294, 0.7254902],
               [0.98431373, 0.69019608, 0.72941176],
               [0.98431373, 0.69411765, 0.72941176],
               [0.98431373, 0.69803922, 0.73333333],
               [0.98431373, 0.70196078, 0.73333333],
               [0.98431373, 0.70588235, 0.73333333],
               [0.98431373, 0.71372549, 0.7372549],
               [0.98431373, 0.71764706, 0.7372549],
               [0.98431373, 0.72156863, 0.7372549],
               [0.98431373, 0.7254902, 0.74117647],
               [0.98431373, 0.72941176, 0.74117647],
               [0.98823529, 0.7372549, 0.74117647],
               [0.98823529, 0.74117647, 0.74509804],
               [0.98823529, 0.74509804, 0.74509804],
               [0.98823529, 0.74901961, 0.74509804],
               [0.98823529, 0.75294118, 0.74901961],
               [0.98823529, 0.75686275, 0.74901961],
               [0.98823529, 0.76470588, 0.74901961],
               [0.98823529, 0.76862745, 0.75294118],
               [0.98823529, 0.77254902, 0.75294118],
               [0.98823529, 0.77647059, 0.75686275],
               [0.98823529, 0.78039216, 0.76078431],
               [0.98823529, 0.78431373, 0.76470588],
               [0.98823529, 0.78431373, 0.76862745],
               [0.98823529, 0.78823529, 0.77254902],
               [0.98823529, 0.79215686, 0.77254902],
               [0.98823529, 0.79607843, 0.77647059],
               [0.98823529, 0.8, 0.78039216],
               [0.98823529, 0.80392157, 0.78431373],
               [0.98823529, 0.80392157, 0.78823529],
               [0.98823529, 0.80784314, 0.79215686],
               [0.98823529, 0.81176471, 0.79607843],
               [0.98823529, 0.81568627, 0.8],
               [0.98823529, 0.81960784, 0.80392157],
               [0.98823529, 0.82352941, 0.80784314],
               [0.99215686, 0.82745098, 0.81176471],
               [0.99215686, 0.82745098, 0.81176471],
               [0.99215686, 0.83137255, 0.81568627],
               [0.99215686, 0.83529412, 0.81960784],
               [0.99215686, 0.83921569, 0.82352941],
               [0.99215686, 0.84313725, 0.82745098],
               [0.99215686, 0.84705882, 0.83137255],
               [0.99215686, 0.84705882, 0.83529412],
               [0.99215686, 0.85098039, 0.83921569],
               [0.99215686, 0.85490196, 0.84313725],
               [0.99215686, 0.85882353, 0.84705882],
               [0.99215686, 0.8627451, 0.84705882],
               [0.99215686, 0.86666667, 0.85098039],
               [0.99215686, 0.86666667, 0.85490196],
               [0.99215686, 0.87058824, 0.85882353],
               [0.99215686, 0.8745098, 0.8627451],
               [0.99215686, 0.87843137, 0.86666667],
               [0.99215686, 0.88235294, 0.87058824],
               [0.99215686, 0.88235294, 0.87058824],
               [0.99215686, 0.88627451, 0.8745098],
               [0.99215686, 0.89019608, 0.87843137],
               [0.99215686, 0.89411765, 0.88235294],
               [0.99215686, 0.89411765, 0.88235294],
               [0.99215686, 0.89803922, 0.88627451],
               [0.99607843, 0.90196078, 0.89019608],
               [0.99607843, 0.90588235, 0.89019608],
               [0.99607843, 0.90588235, 0.89411765],
               [0.99607843, 0.90980392, 0.89803922],
               [0.99607843, 0.91372549, 0.90196078],
               [0.99607843, 0.91764706, 0.90196078],
               [0.99607843, 0.91764706, 0.90588235],
               [0.99607843, 0.92156863, 0.90980392],
               [0.99607843, 0.9254902, 0.90980392],
               [0.99607843, 0.92941176, 0.91372549],
               [0.99607843, 0.92941176, 0.91764706],
               [0.99607843, 0.93333333, 0.91764706],
               [0.99607843, 0.9372549, 0.92156863],
               [0.99607843, 0.94117647, 0.9254902],
               [0.99607843, 0.94117647, 0.92941176],
               [0.99607843, 0.94509804, 0.92941176],
               [1., 0.94901961, 0.93333333],
               [1., 0.95294118, 0.9372549],
               [1., 0.95294118, 0.9372549],
               [1., 0.95686275, 0.94117647],
               [1., 0.96078431, 0.94509804],
               [1., 0.96470588, 0.94901961],
               [1., 0.96470588, 0.94901961],
               [1., 1., 1.]]
    cmap465 = mpl.colors.ListedColormap(colors=cmap465)
    return cmap465

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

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

def showim(im,k=3,cmap='gray'):
    """Show image"""
    mi = np.max([im.min(), im.mean() - k * im.std()])
    mx = np.min([im.max(), im.mean() + k * im.std()])
    if len(im.shape) == 3:
        plt.imshow(im, vmin=mi, vmax=mx,cmap=cmap)
    else:
        plt.imshow(im, vmin=mi, vmax=mx, cmap=cmap,interpolation='bicubic')

    return

def showim_ax(ax, im, k=3, cmap='gray',vi=-10,vx=400):
    """在指定坐标轴显示图像，关闭坐标轴，应用对比度拉伸"""
    if vi==-10:
        mi = np.max([im.min(), im.mean() - k * im.std()])
        mx = np.min([im.max(), im.mean() + k * im.std()])
    else:
        mi=vi
        mx=vx
    if len(im.shape) == 3:
        ax.imshow(im, vmin=mi, vmax=mx)
    else:
        ax.imshow(im, vmin=mi, vmax=mx, cmap=cmap)#, interpolation='nearest')
    #ax.set_axis_off()

def show_save_im(im, k=3, cmap='gray', save_path=None):
    """显示图像，可选择保存为无坐标轴、无白边的图片"""
    mi = np.max([im.min(), im.mean() - k * im.std()])
    mx = np.min([im.max(), im.mean() + k * im.std()])
    
    fig, ax = plt.subplots()
    # 关闭坐标轴
    ax.axis('off')
    
    if len(im.shape) == 3:
        ax.imshow(im, vmin=mi, vmax=mx, cmap=cmap)
    else:
        ax.imshow(im, vmin=mi, vmax=mx, cmap=cmap, interpolation='bicubic')
    
    # 去掉图像周围的白边
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    # 如果需要保存
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', pad_inches=0)
        print(f'图像已保存至 {save_path}')
    
    plt.show()
    return fig, ax

def fitsread(filein):
    hdul = fits.open(filein)
    try:
        data0 = hdul[0].data.astype(np.float32)
        head = hdul[0].header
    except:
        hdul.verify('silentfix')
        data0 = hdul[1].data
        head = hdul[1].header
    hdul.close()
    return data0, head

def plot_465_304_171(file):
    data, hd = fitsread(file)

    # 创建一行三列的子图，figsize根据排版需求调整
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))

    # 调整子图间距：wspace控制水平间隔（正值=保留空隙）
    plt.subplots_adjust(wspace=0.08, hspace=0, left=0.05, right=0.98, bottom=0.1, top=0.92)

    # 显示三幅图
    #showim_ax(axes[0], data[0], cmap=sutri465())      # 需提前定义sutri465
    axes[0].imshow(data[0][1000:1500,500:1000], vmin=100, vmax=550, cmap=sutri465(), interpolation='nearest')
    axes[0].set_title('SUTRI 465', fontsize=14)

    showim_ax(axes[1], data[1][1000:1500,500:1000], cmap='sdoaia304')
    axes[1].set_title('AIA 304', fontsize=14)
    showim_ax(axes[2], data[2][1000:1500,500:1000], cmap='sdoaia171')
    axes[2].set_title('AIA 171', fontsize=14)

    # ----- 坐标轴设置 -----
    # 只保留左图的 y 轴，隐藏中、右图的 y 轴
    axes[1].yaxis.set_visible(False)
    axes[2].yaxis.set_visible(False)

    # 所有子图都显示 x 轴，并统一标签

    axes[0].set_xlabel('X [pixel]', fontsize=11)
    axes[1].set_xlabel('X [pixel]', fontsize=11)
    axes[2].set_xlabel('X [pixel]', fontsize=11)
    # 左图单独设置 y 轴标签
    axes[0].set_ylabel('Y [pixel]', fontsize=11)
    plt.savefig('465-304-171.png', bbox_inches='tight', pad_inches=0.1, dpi=300)
    return



def _mask_common(x, y):
    """取两幅图都有效的像素（去掉 NaN / inf）"""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


def _stats_text(x, y):
    """Pearson r、线性拟合、RMS、bias"""
    r = np.corrcoef(x, y)[0, 1]
    slope, intercept = np.polyfit(x, y, 1)
    diff = y - x
    rms = np.sqrt(np.mean(diff ** 2))
    bias = diff.mean()
    return r, slope, intercept, rms, bias

def plot_net1(file,
              dens='hexbin',     # 散点密度显示方式: 'hexbin' | 'hist2d' | 'scatter'
              extra=True,       # True 时把第三行两侧填上残差直方图/强度分布
              clip=0.5,          # 坐标轴按 [clip, 100-clip] 百分位裁剪，抗离群点
              gridsize=110,      # hexbin 六边形分辨率
              err_cmap='gray',   # 误差图色标
              figname='net1.png',
              dpi=600,
              show=True):
    """file: 存放各 npy 的目录"""

    im171 = np.load(file + '/im_171.npy')
    im304 = np.load(file + '/im_304.npy')
    im465 = np.load(file + '/im_465.npy')
    
    
    outh = np.load(file + '/im_h.npy')
    outl = np.load(file + '/im_l.npy')
    psf = np.load('CBMap/kernel_l1.npy')

    # ---------------- 画布 & 网格 ----------------
    fig = plt.figure(figsize=(12.6, 10.4))
    gs = fig.add_gridspec(3, 3,
                          left=0.05, right=0.965, bottom=0.055, top=0.94,
                          wspace=0.2, hspace=0.24)

    ax304 = fig.add_subplot(gs[0, 0])
    ax171 = fig.add_subplot(gs[0, 1])
    ax465 = fig.add_subplot(gs[0, 2])

    axh = fig.add_subplot(gs[1, 0])
    axl = fig.add_subplot(gs[1, 1])
    #axpsf = fig.add_subplot(gs[1, 2])
    
    axe = fig.add_subplot(gs[1, 2])
    axs = fig.add_subplot(gs[2, 2])        # 散点图居中；两侧留白或放辅助图

    # ---------------- 第 1 行：观测输入 ----------------
    showim_ax(ax304, im304, cmap='sdoaia304',vi=-10)
    ax304.set_title('AIA 304', fontsize=11)

    showim_ax(ax171, im171, cmap='sdoaia171',vi=-10)
    ax171.set_title('AIA 171', fontsize=11)

    showim_ax(ax465, im465, cmap=sutri465(),vi=0,vx=400)
    ax465.set_title('SUTRI 465', fontsize=11)

    # ---------------- 第 2 行：重建输出 + 误差 ----------------
    showim_ax(axh, outh, cmap=sutri465(),vi=0,vx=400)
    axh.set_title('Virtual Hr', fontsize=11)

    showim_ax(axl, outl, cmap=sutri465(),vi=0,vx=400)
    axl.set_title('Virtual Lr', fontsize=11)
    
    
    # ---------------- 第 3 行：密度散点图 ----------------
    # 相对误差：用 errstate 屏蔽除零
    with np.errstate(divide='ignore', invalid='ignore'):
        err = (im465 - outl) / im465
        err[~np.isfinite(err)] = np.nan
    showim_ax(axe, err, cmap=err_cmap)
    axe.set_title('Relative residual  (465 - Lr) / 465', fontsize=11)

    im_err = axe.images[-1]                     # 该 axes 中最后绘制的图像
    vmax = np.nanpercentile(np.abs(err), 98)    # 对称色标，避免被少数极值拉爆
    im_err.set_clim(-vmax, vmax)
    fig.colorbar(im_err, ax=axe, fraction=0.046, pad=0.03).ax.tick_params(labelsize=8)

    ###
    x, y = _mask_common(im465 , outl)

    # 坐标范围：两轴取同一区间，保证 1:1 线是对角线
    if clip:
        lo = min(np.percentile(x, clip), np.percentile(y, clip))
        hi = max(np.percentile(x, 100 - clip), np.percentile(y, 100 - clip))
    else:
        lo = min(x.min(), y.min())
        hi = max(x.max(), y.max())

    nb_out = np.count_nonzero((x < lo) | (x > hi) | (y < lo) | (y > hi))

    if dens == 'hexbin':
        # 六边形分箱，颜色 = log10(像素数)：点重叠多少一目了然
        art = axs.hexbin(x, y, gridsize=gridsize, extent=(lo, hi, lo, hi),
                         bins='log', mincnt=1, cmap='inferno', linewidths=0)
        cb = fig.colorbar(art, ax=axs, fraction=0.046, pad=0.03)
        #cb.set_label(r'$\log_{10}N$', fontsize=9)
        cb.ax.tick_params(labelsize=8)

    elif dens == 'hist2d':
        # 二维直方图伪彩 + 等密度等高线：看密度分布形状最清楚
        H, xe, ye = np.histogram2d(x, y, bins=gridsize,
                                   range=[[lo, hi], [lo, hi]])
        art = axs.imshow(H.T, origin='lower', extent=(lo, hi, lo, hi),
                         cmap='inferno', norm=LogNorm(vmin=1), aspect='auto')
        levels = np.geomspace(2, max(H.max(), 3), 6)
        axs.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]),
                    H.T, levels=levels, colors='cyan',
                    linewidths=0.6, alpha=0.7)
        cb = fig.colorbar(art, ax=axs, fraction=0.046, pad=0.03)
        #cb.set_label(r'$\log_{10}N$', fontsize=9)
        cb.ax.tick_params(labelsize=8)

    else:  # 'scatter'：原始 alpha 散点，点数不多时最直观
        axs.scatter(x, y, s=1, c='#2f6fd0', alpha=0.25, rasterized=True)

    # 1:1 参考线（黑白双描，深浅背景下都看得见）
    axs.plot([lo, hi], [lo, hi], color='k', lw=2.2, alpha=0.5, zorder=3)
    axs.plot([lo, hi], [lo, hi], color='w', lw=1.0, ls='--', zorder=4)

    # 线性拟合
    r, slope, intercept, rms, bias = _stats_text(x, y)
    xx = np.array([lo, hi])
    axs.plot(xx, slope * xx + intercept, color='r', lw=1.6, zorder=5)#22d3ee

    axs.set_xlim(lo, hi)
    axs.set_ylim(lo, hi)
    axs.set_aspect('equal', adjustable='box')     # 保证 1:1 是真正的对角线
    axs.set_xlabel('SUTRI 465 Image Intensity', fontsize=10)
    axs.set_ylabel('Virtual Lr Image Intensity', fontsize=10)
    axs.set_title('SUTRI 465  vs  Virtual Lr', fontsize=11)
    axs.tick_params(labelsize=9)

    axs.text(0.04, 0.96,
             'r = {:.4f}\n'.format(r) +
             'y = {:.3f}x + {:.1f}\n'.format(slope, intercept) +
             'RMS = {:.1f}\n'.format(rms) +
             'bias = {:+.1f}'.format(bias),
             transform=axs.transAxes, va='top', ha='left', fontsize=8.5,
             color='k', linespacing=1.5,
             bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='0.6', alpha=0.85))
    if nb_out:
        print('[plot_net1] {:d} 个像素（{:.2f}%）落在坐标范围外，已不在散点图中显示'
              .format(nb_out, 100 * nb_out / x.size))

    # ---------------- 第三行两侧的辅助面板（可选） ----------------
    if extra:
        ax_res = fig.add_subplot(gs[2, 0])
        ax_hist = fig.add_subplot(gs[2, 1])
        
        # 左：相对残差分布
        m = x > 0
        res = (x[m] - y[m]) / x[m]
        #lim = np.percentile(np.abs(res), 99)
        #res = res[np.abs(res) <= lim]
        lim = np.percentile(np.abs(res), 99)   # 只用来定 xlim
        ax_res.hist(res, bins=120,range=(-lim, lim), histtype='stepfilled',
                    color='#4b8fe3', alpha=0.85, edgecolor='none')
        for v, c, lb in [(np.median(res), '#e8303a', 'median'),
                         (np.median(res)+np.std(res), '#111111', r'median$\pm\sigma$'),
                         (np.median(res)-np.std(res), '#111111', None)]:
            ax_res.axvline(v, color=c, lw=1.2, ls='--' , label=lb)#if lb else ':'
        
        #ax_res.set_yscale('log')
        ax_res.set_xlabel('Relative residual', fontsize=10)
        ax_res.set_ylabel('N', fontsize=10)
        ax_res.set_title(r'Relative residual Histogram', fontsize=11)
        ax_res.tick_params(labelsize=9)
        ax_res.legend(fontsize=8, frameon=False)
        
        ax_res.text(0.04, 0.96,
                 'median = {:.3f}\n'.format(np.median(res)) +
                 '$\sigma$ = {:.3f}'.format(np.std(res)),
                 transform=ax_res.transAxes, va='top', ha='left', fontsize=8.5,
                 color='k', linespacing=1.5,
                 bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='0.6', alpha=0.85))
        
        # 右：两幅图的强度分布对比
        bins = np.linspace(lo, hi, 160)    
        ax_hist.hist(x, bins=bins, histtype='step', lw=1.4,
                     color='#e2574c', label='SUTRI 465')
        ax_hist.hist(y, bins=bins, histtype='step', lw=1.4,
                     color='#2f6fd0', label='Virtual Lr')
        ax_hist.set_yscale('log')
        ax_hist.set_xlabel('Intensity', fontsize=10)
        ax_hist.set_ylabel('N', fontsize=10)
        ax_hist.set_title('Intensity distribution', fontsize=11)
        ax_hist.tick_params(labelsize=9)
        ax_hist.legend(fontsize=8, frameon=False)

   
    if figname:
        fig.savefig(figname, dpi=dpi)
        print('[plot_net1] 已保存: ' + figname)
    if show: 
        plt.tight_layout()
        plt.show()
    

    
    return fig


def plot_net2(file,
              dens='hexbin',     # 散点密度显示方式: 'hexbin' | 'hist2d' | 'scatter'
              extra=True,       # True 时把第三行两侧填上残差直方图/强度分布
              clip=0.5,          # 坐标轴按 [clip, 100-clip] 百分位裁剪，抗离群点
              gridsize=110,      # hexbin 六边形分辨率
              err_cmap='gray',   # 误差图色标
              figname='net2.png',
              dpi=600,
              show=True):
    """file: 存放各 npy 的目录"""

    
    im465 = np.load(file + '/dconv_0905_o.npy')[500:1000, 500:1000]
    outh = np.load(file + '/dconv_0905_p.npy')[500:1000, 500:1000]
    outl = np.load(file + '/dconv_0905_l.npy')[500:1000, 500:1000]
    

    # ---------------- 画布 & 网格 ----------------
    fig = plt.figure(figsize=(12.6, 7.2))
    gs = fig.add_gridspec(2, 3,
                          left=0.05, right=0.965, bottom=0.055, top=0.94,
                          wspace=0.3, hspace=0.24)

    ax465 = fig.add_subplot(gs[0, 0])
    axhr = fig.add_subplot(gs[0, 1])
    axlr = fig.add_subplot(gs[0, 2])

    axerr = fig.add_subplot(gs[1, 0])
    axhist = fig.add_subplot(gs[1, 1])
    axdot = fig.add_subplot(gs[1, 2])
    
    # 散点图居中；两侧留白或放辅助图

    # ---------------- 第 1 行：观测输入 ----------------
    #showim_ax(ax465, im465, cmap=sutri465())
    ax465.imshow(im465, vmin=0, vmax=800, cmap=sutri465())
    ax465.set_title('SUTRI 465', fontsize=11)

    #showim_ax(axhr, outh, cmap=sutri465())
    axhr.imshow(outh, vmin=0, vmax=800, cmap=sutri465())
    axhr.set_title('Enhanced 465', fontsize=11)

    #showim_ax(axlr, outl, cmap=sutri465())
    axlr.imshow(outl, vmin=0, vmax=800, cmap=sutri465())
    axlr.set_title('Reconstructed 465', fontsize=11)

   
    
    # ---------------- 第 2 行:误差与散点图 ----------------
    # 相对残差：用 errstate 屏蔽除零
    with np.errstate(divide='ignore', invalid='ignore'):
        err = (im465 - outl) / im465
        err[~np.isfinite(err)] = np.nan
    showim_ax(axerr, err, cmap=err_cmap)
    axerr.set_title('Relative residual ', fontsize=11)

    im_err = axerr.images[-1]                     # 该 axes 中最后绘制的图像
    vmax = np.nanpercentile(np.abs(err), 98)    # 对称色标，避免被少数极值拉爆
    im_err.set_clim(-vmax, vmax)
    cbar = fig.colorbar(im_err, ax=axerr, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=8)
    cbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


    ###
    x, y = _mask_common(im465 , outl)
    # 相对残差分布
    m = x > 0
    res = (x[m] - y[m]) / x[m]
    #lim = np.percentile(np.abs(res), 99)
    #res = res[np.abs(res) <= lim]
    lim = np.percentile(np.abs(res), 99)   # 只用来定 xlim
    axhist.hist(res, bins=120,range=(-lim, lim), histtype='stepfilled',
                color='#4b8fe3', alpha=0.85, edgecolor='none')
    for v, c, lb in [(np.median(res), '#e8303a', 'median'),
                     (np.median(res)+np.std(res), '#111111', r'median$\pm\sigma$'),
                     (np.median(res)-np.std(res), '#111111', None)]:
        axhist.axvline(v, color=c, lw=1.2, ls='--' , label=lb)#if lb else ':'
    
    #ax_res.set_yscale('log')
    axhist.set_xlabel('Relative residual', fontsize=10)
    axhist.set_ylabel('N', fontsize=10)
    axhist.set_title(r'Relative residual Histogram', fontsize=11)
    axhist.tick_params(labelsize=9)
    axhist.legend(fontsize=8, frameon=False)
    axhist.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axhist.text(0.04, 0.96,
             'median = {:.3f}\n'.format(np.median(res)) +
             '$\sigma$ = {:.3f}'.format(np.std(res)),
             transform=axhist.transAxes, va='top', ha='left', fontsize=8.5,
             color='k', linespacing=1.5,
             bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='0.6', alpha=0.85))


    

    # 坐标范围：两轴取同一区间，保证 1:1 线是对角线
    if clip:
        lo = min(np.percentile(x, clip), np.percentile(y, clip))
        hi = max(np.percentile(x, 100 - clip), np.percentile(y, 100 - clip))
    else:
        lo = min(x.min(), y.min())
        hi = max(x.max(), y.max())

    nb_out = np.count_nonzero((x < lo) | (x > hi) | (y < lo) | (y > hi))

    if dens == 'hexbin':
        # 六边形分箱，颜色 = log10(像素数)：点重叠多少一目了然
        art = axdot.hexbin(x, y, gridsize=gridsize, extent=(lo, hi, lo, hi),
                         bins='log', mincnt=1, cmap='inferno', linewidths=0)
        cb = fig.colorbar(art, ax=axdot, fraction=0.046, pad=0.03)
        #cb.set_label(r'$\log_{10}N$', fontsize=9)
        cb.ax.tick_params(labelsize=8)

    

    # 1:1 参考线（黑白双描，深浅背景下都看得见）
    axdot.plot([lo, hi], [lo, hi], color='k', lw=2.2, alpha=0.5, zorder=3)
    axdot.plot([lo, hi], [lo, hi], color='w', lw=1.0, ls='--', zorder=4)

    # 线性拟合
    r, slope, intercept, rms, bias = _stats_text(x, y)
    xx = np.array([lo, hi])
    axdot.plot(xx, slope * xx + intercept, color='r', lw=1.6, zorder=5)#22d3ee

    axdot.set_xlim(lo, hi)
    axdot.set_ylim(lo, hi)
    axdot.set_aspect('equal', adjustable='box')     # 保证 1:1 是真正的对角线
    axdot.set_xlabel('SUTRI 465 Image Intensity', fontsize=10)
    axdot.set_ylabel('Reconstructed 465 Image Intensity', fontsize=10)
    axdot.set_title('SUTRI 465  vs  Reconstructed 465', fontsize=11)
    axdot.tick_params(labelsize=9)

    axdot.text(0.04, 0.96,
             'r = {:.4f}\n'.format(r) +
             'y = {:.3f}x + {:.1f}\n'.format(slope, intercept) +
             'RMS = {:.1f}\n'.format(rms) +
             'bias = {:+.1f}'.format(bias),
             transform=axdot.transAxes, va='top', ha='left', fontsize=8.5,
             color='k', linespacing=1.5,
             bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='0.6', alpha=0.85))
    if nb_out:
        print('[plot_net1] {:d} 个像素（{:.2f}%）落在坐标范围外，已不在散点图中显示'
              .format(nb_out, 100 * nb_out / x.size))

    # ---------------- 第三行两侧的辅助面板（可选） ----------------
    
    if figname:
        fig.savefig(figname, dpi=dpi)
        print('[plot_net1] 已保存: ' + figname)
    if show: 
        plt.tight_layout()
        plt.show()
    

    
    return fig



def plot_psf(psf):
    # ---------- 仅保留中心 25×25，其余置零 ----------
    h, w = psf.shape
    ch, cw = h // 2, w // 2             # 中心坐标 (15, 15) 0‑indexed
    r = 12                              # 半宽，25×25 对应半宽 12
    
    psf_cropped = np.zeros_like(psf)
    psf_cropped[ch-r:ch+r+1, cw-r:cw+r+1] = psf[ch-r:ch+r+1, cw-r:cw+r+1]
    
    # ---------- 二维显示 ----------
    plt.figure()
    plt.imshow(psf_cropped, cmap='gray')
    plt.colorbar()
    plt.title('PSF')
    plt.savefig('psf_2d.png', bbox_inches='tight', pad_inches=0, dpi=300)
    
    # ---------- 三维显示 ----------
    x = np.arange(w)
    y = np.arange(h)
    X, Y = np.meshgrid(x, y)
    
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y, psf_cropped, cmap='viridis', edgecolor='none')
    ax.set_title('3D view of PSF')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Intensity')
    plt.savefig('psf_3d.png', bbox_inches='tight', pad_inches=0.1, dpi=300)
    plt.show()
    return


def plot_power(*imgs, labels=None, figname='power.png'):
    """
    画功率谱（支持任意数量的图像）

    参数
    ----
    *imgs  : 任意数量的图像，例如 plot_power(img, img2, img3, ...)
    labels : 可选，每个图像的标签列表，长度需与 imgs 数量一致
             若不提供，则使用默认标签 'img1', 'img2', ...
    """
    # 默认标签
    if labels is None:
        labels = [f'img{i+1}' for i in range(len(imgs))]

    assert len(labels) == len(imgs), "labels 数量必须与图像数量一致"

    # 创建单个图像
    fig, ax = plt.subplots(figsize=(8, 6))

    # 逐个画功率谱曲线
    for img, label in zip(imgs, labels):
        x, y = average_radial_power_spectrum2(img)
        ax.plot(x, y, label=label)

    ax.grid(True, alpha=0.3)
    ax.set_xlabel(r'pixel$^{-1}$', fontsize=14)
    ax.set_ylabel('Log Power', fontsize=14)
    ax.legend(fontsize=14)
    ax.set_title('Power Spectrum of the Image')
    '''
    # 修改 x 轴刻度标签
    current_ticks = ax.get_xticks()
    new_labels = []
    for tick in current_ticks:
        if tick <= 0:
            new_labels.append('inf')
        else:
            new_labels.append(f'{1.22/tick:.2f}')
    ax.set_xticklabels(new_labels, fontsize=14)
'''
    plt.tight_layout()
    plt.show()
    if figname:
        fig.savefig(figname, dpi=600)
        print('[power] 已保存: ' + figname)
    return 






file = 'Draw_data/jkf21_SUTRI_2022-09-04T061616Z.l0.fits.gz'
#plot 465 304 171
plot_465_304_171(file)

file = 'Draw_data'
plot_net1(file)


plot_net2(file)


hr = np.load(file + '/dconv_0919_h.npy')[5:-5, 5:-5]
lr = np.load(file + '/dconv_0919_o.npy')[5:-5, 5:-5]
plot_power(hr,lr,labels=['Enhanced','Original'])


