# -*- coding: utf-8 -*-
"""
Created on Wed Nov  5 15:03:01 2025

@author: shuaishuai
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
from astropy.io import fits
import matplotlib.pyplot as plt
from tqdm import tqdm
import Net  # 假设Net.py中包含ResDeconvNet类
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split
from scipy.signal import convolve2d
import jkf.sim2 as sim
import torch.nn.functional as F


def build_model_and_optimizer():
    model = Net.ResNetRegressor2().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.8)
    return model, optimizer, scheduler
#####################加载数据###############
import gc




num_epochs = 50



# 初始化模型、损失函数和优化器
# 清理所有可能的内存
torch.cuda.empty_cache()
gc.collect()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


try:
    model = torch.load('deconv.pth')
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # 手动设置新的学习率
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,step_size=20, gamma=0.8)
    
    print('yes')
except:
    model, optimizer, scheduler = build_model_and_optimizer()
    
    print('no')

criterion1 = nn.L1Loss()  # 对于图像恢复，MSE是常用损失函数
criterion2 = nn.MSELoss()



# 创建数据加载器
train_dataset=Net.FitsSet('3channel/train_q*.fits') #训练集
test_dataset=Net.FitsSet('3channel/valid_q_SUTRI_2022*.fits') #验证集


train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                           batch_size=18, 
                                           shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                           batch_size=10, 
                                           shuffle=True)


# 记录训练过程
train_losses = []
test_losses = []


#####TV正则化
def tv_l2(x):
    dx = x[:, :, 1:, :] - x[:, :, :-1, :]
    dy = x[:, :, :, 1:] - x[:, :, :, :-1]
    return torch.mean(dx**2) + torch.mean(dy**2)

def tv_l1(x):
    # 各向同性 TV
    dh = torch.abs(x[..., 1:, :] - x[..., :-1, :])
    dw = torch.abs(x[..., :, 1:] - x[..., :, :-1])
    return torch.mean(dh) + torch.mean(dw)

def adaptive_tv_loss(img, alpha=10.0, eps=1e-6):
    """
    计算自适应总变分损失。
    Args:
        img: 输入图像，shape (B, C, H, W)
        alpha: 控制梯度对权重的影响强度
    Returns:
        loss: 标量损失
    """
    # 计算水平和垂直梯度
    dx = img[:, :, :, 1:] - img[:, :, :, :-1]   # (B, C, H, W-1)
    dy = img[:, :, 1:, :] - img[:, :, :-1, :]   # (B, C, H-1, W)

    # 为了统一维度，可对梯度进行填充或计算梯度幅值图时使用插值
    # 简单方法：分别对dx和dy在相应方向上进行边缘填充，使其与img同尺寸
    dx_pad = F.pad(dx, (0, 1, 0, 0), mode='replicate')  # 右侧填充一列
    dy_pad = F.pad(dy, (0, 0, 0, 1), mode='replicate')  # 底部填充一行

    # 梯度幅值（逐像素）
    grad_mag = torch.sqrt(dx_pad**2 + dy_pad**2 + eps)   # (B, C, H, W)

    # 权重图：梯度越大，权重越小
    weight = 1.0 / (1.0 + alpha * grad_mag)             # (B, C, H, W)

    # 加权TV损失
    tv_loss = (weight * (dx_pad.abs() + dy_pad.abs())).mean()
    return tv_loss



# 在训练循环中添加梯度检查
def check_gradients(model):
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (1. / 2)
    print(f"Gradient norm: {total_norm}")

# 训练函数 - 添加内存清理步骤
def train_epoch(model, train_loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for inputs,targets in tqdm(train_loader, desc='训练'):
        # 将数据移到设备
        inputs = inputs.to(device)
        #targets = targets.to(device, non_blocking=True)
        targets = targets.to(device)

        # 清零梯度
        optimizer.zero_grad(set_to_none=True)  # 使用set_to_none=True更高效

        # 前向传播
        hr,lr = model(inputs)##Res2
        
        loss1 = criterion1(lr[:,:,26:-26,26:-26], targets[:,:,26:-26,26:-26])
        #loss2 = tv_l1(hr[:,:,26:-26,26:-26]) 
        
        # 在损失中使用
        loss= loss1 #+ loss2
        
        
    
        # 反向传播和优化
        loss.backward()
        optimizer.step()
        #check_gradients(model)   ##检查梯度
        total_loss += loss.item() * inputs.size(0)

        # 显式删除变量，帮助垃圾回收
        del inputs, targets, hr, lr, loss

    # 强制垃圾回收
    torch.cuda.empty_cache() if device.type == 'cuda' else None
    loss = total_loss / len(train_loader.dataset)
    return loss



if __name__ == '__main__':
    # 训练循环
    best_test_loss = float('inf')

    # 清理缓存（在训练循环开始时执行）
    torch.cuda.empty_cache()

    # 启用交互模式
    plt.ion()

    # ================== 初始化画布和子图（仅一次） ==================
    fig = plt.figure(figsize=(18, 18))
    gs = gridspec.GridSpec(3, 4, width_ratios=[1, 1, 1, 1], height_ratios=[1,1.2,1.2])

    # 创建所有子图对象
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[0, 3])
    ax5 = fig.add_subplot(gs[1, :2])
    ax6 = fig.add_subplot(gs[1, 2:])
    ax7 = fig.add_subplot(gs[2, :2])
    ax8 = fig.add_subplot(gs[2, 2:])

    # 初始化图像和散点对象（占位符）
    def init_plot(ax, data, title):

        im = ax.imshow(data, cmap='gray')
        # plt.colorbar(im)
        ax.set_title(title)
        return im


    # 初始占位数据
    dummy_data = np.zeros((400, 400))
    im1_obj = init_plot(ax1, dummy_data, 'inputs')
    im2_obj = init_plot(ax2, dummy_data, 'HR')
    im3_obj = init_plot(ax3, dummy_data, 'HR_PSF')
    im4_obj = init_plot(ax4, dummy_data, 'LR')
    
    scatter5 = ax5.scatter([], [], alpha=0.5, s=2)
    line5 = ax5.plot([], [], 'r--', label="Perfect Prediction")[0]
    ax5.legend()
    ax5.grid(True, linestyle='--', alpha=0.6)
    
    # ax6: 折线图
    line6_1, = ax6.plot([], [], 'b-', label='input',linewidth=2)  # 创建折线对象
    line6_2, = ax6.plot([], [], 'r-', label='hr',linewidth=2)  # 创建折线对象
    line6_3, = ax6.plot([], [], 'g-', label='lr',linewidth=2)  # 创建折线对象
    ax6.legend()
    ax6.grid(True, linestyle='--', alpha=0.6)
    
    line_tar_tv, = ax7.plot([], [], label='Tv tar', color='blue')
    line_hr_tv, = ax7.plot([], [], label='Tv hr', color='red')
    line_lr_tv, = ax7.plot([], [], label='Tv lr', color='green')
    ax7.legend()
    ax7.grid(True, linestyle='--', alpha=0.6)
    
    # ax8: noise
    line_tar_noise, = ax8.plot([], [], label='Tar noise', color='blue')
    line_hr_noise, = ax8.plot([], [], label='hr noise', color='red')
    line_lr_noise, = ax8.plot([], [], label='lr noise', color='green')
    ax8.legend()
    ax8.grid(True, linestyle='--', alpha=0.6)


    plt.show(block=False)  # 非阻塞显示
    plt.pause(0.1)  # 初始短暂暂停确保窗口创建

    
    loss_1=[]
    loss_2=[]
    Epoch=[]
    noise_1=[]
    noise_2=[]
    noise_3=[]
    tv_1=[]
    tv_2=[]
    tv_3=[]
    
    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch + 1}/{num_epochs}')
        print('-' * 10)
        
        
        # 在训练前保存当前模型为"上一次的模型"
        if epoch > 0:  # 从第二个epoch开始保存上一次的模型
            last_model_path = f'model/Conv_last_epoch{epoch-1}.pth'
            torch.save(model, last_model_path)
        
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, device)
        train_losses.append(train_loss)

        # 验证

        model.eval()
        total_loss = 0.0
        total_noise1 = 0.0
        total_noise2 = 0.0
        total_noise3 = 0.0
        
        total_tv1 = 0.0
        total_tv2 = 0.0
        total_tv3 = 0.0
        
        # 添加变量来跟踪是否满足停止条件
        should_stop = False

        with torch.no_grad():
            for inputs,targets in tqdm(test_loader, desc='验证'):
                inputs = inputs.to(device)
                targets = targets.to(device)
                

                hr, lr = model(inputs)##Res2
                
                loss1 = criterion1(lr[:,:,26:-26,26:-26], targets[:,:,26:-26,26:-26]) 
                #loss2 = tv_l1(hr[:,:,26:-26,26:-26])

                loss = loss1 #+ loss2
                
                # 提取当前batch的第一个样本
                inputs1 = inputs.squeeze().cpu().numpy()
                targets1 = targets.squeeze().cpu().numpy()
                lr1 = lr.squeeze().detach().cpu().numpy()
                hr1 = hr.squeeze().detach().cpu().numpy()
                
                inp = inputs1[0]
                tar = targets1[0]
                im_lr = lr1[0]
                im_hr = hr1[0]

                def M_ean(im):
                    v_max = (im.mean() + 3 * im.std())
                    v_min = np.maximum(np.mean(im) - 3 * im.std(), 0)
                    return v_max, v_min
                
                ####计算功率谱
                x1, y1 = Net.average_radial_power_spectrum2(inp[26:-26,26:-26])
                x2, y2 = Net.average_radial_power_spectrum2(im_hr[26:-26,26:-26])
                x3, y3 = Net.average_radial_power_spectrum2(im_lr[26:-26,26:-26])

                #####计算噪声/TV
                avg_tv1 = tv_l1(targets[:,:,26:-26,26:-26]).detach().cpu().numpy()
                avg_tv2 = tv_l1(hr[:,:,26:-26,26:-26]).detach().cpu().numpy()
                avg_tv3 = tv_l1(lr[:,:,26:-26,26:-26]).detach().cpu().numpy()
                
                batch_analyzer = Net.BatchNoiseAnalyzer()
                _, avg_noise1 = batch_analyzer.analyze_batch(targets1)
                _, avg_noise2 = batch_analyzer.analyze_batch(hr1)
                _, avg_noise3 = batch_analyzer.analyze_batch(lr1)
                
                
                
                # 更新图像数据
                v_max, v_min = M_ean(tar)
                im1_obj.set_data(inp)
                im1_obj.set_clim(vmin=v_min, vmax=v_max)
                
                im2_obj.set_data(im_hr)
                im2_obj.set_clim(vmin=v_min, vmax=v_max)
                
                #im = convolve2d(im_hr, PSF, mode='same')

                im3_obj.set_data(im_hr)
                im3_obj.set_clim(vmin=v_min, vmax=v_max)

                im4_obj.set_data(im_lr)
                im4_obj.set_clim(vmin=v_min, vmax=v_max)
                
                y_true1 = tar[15:-15,15:-15].flatten()
                y_pred1 = im_lr[15:-15,15:-15].flatten()
                
                scatter5.set_offsets(np.c_[y_true1, y_pred1])
                # 绘制45度参考线
                max_val = max(np.max(y_true1), np.max(y_pred1))
                line5.set_data([0, max_val], [0, max_val])
                ax5.relim()
                ax5.autoscale_view()
                
                
                line6_1.set_data(x1, y1)
                line6_2.set_data(x2, y2)
                line6_3.set_data(x3, y3)
                
                ax6.relim()
                ax6.autoscale_view()
                # 更新刻度标签
                current_ticks = ax6.get_xticks()
                new_labels = []
                for tick in current_ticks:
                    if tick <= 0:
                        new_labels.append('inf')
                    else:
                        new_labels.append(f'{1.22/tick:.2f}')
                ax6.set_xticklabels(new_labels)
                
                
                ###tv
                line_tar_tv.set_data(Epoch, tv_1)
                line_hr_tv.set_data(Epoch, tv_2)
                line_lr_tv.set_data(Epoch, tv_3)
                ax7.relim()
                ax7.autoscale_view()
                
                
                
                ###noise
                line_tar_noise.set_data(Epoch, noise_1)
                line_hr_noise.set_data(Epoch, noise_2)
                line_lr_noise.set_data(Epoch, noise_3)
                ax8.relim()
                ax8.autoscale_view()
                

                # 强制刷新画布
                fig.canvas.draw_idle()  # 请求重绘
                fig.canvas.flush_events()
                plt.pause(0.1)  # 短暂暂停允许GUI更新

                # 手动释放未使用的缓存
                torch.cuda.empty_cache()

                total_loss += loss.item() * inputs.size(0)
                
                total_tv1 += avg_tv1 * inputs.size(0)
                total_tv2 += avg_tv2 * inputs.size(0)
                total_tv3 += avg_tv3 * inputs.size(0)
                
                total_noise1 += avg_noise1 * inputs.size(0)
                total_noise2 += avg_noise2 * inputs.size(0)
                total_noise3 += avg_noise3 * inputs.size(0)

                # 显式删除变量
                del inputs, targets, hr, lr, loss

        # 强制垃圾回收
        torch.cuda.empty_cache() if device.type == 'cuda' else None
        test_loss = total_loss / len(test_loader.dataset)
        test_losses.append(test_loss)
        
        
        loss_1.append(train_loss)
        loss_2.append(test_loss)
        Epoch.append(epoch)
        
        ####TV
        tv1 = total_tv1 / len(test_loader.dataset)
        tv2 = total_tv2 / len(test_loader.dataset)
        tv3 = total_tv3 / len(test_loader.dataset)
        tv_1.append(tv1)
        tv_2.append(tv2)
        tv_3.append(tv3)
        
        ###噪声
        noise1 = total_noise1 / len(test_loader.dataset)
        noise2 = total_noise2 / len(test_loader.dataset)
        noise3 = total_noise3 / len(test_loader.dataset)
        noise_1.append(noise1)
        noise_2.append(noise2)
        noise_3.append(noise3)
        

        print(f'训练损失: {train_loss:.6f}')
        print(f'验证损失: {test_loss:.6f}')
        
        # 学习率调整
        scheduler.step(test_loss)
        
        if epoch % 10 ==0:
            torch.save(model, f'model/Conv_epoch{epoch}.pth')

    # 每个epoch结束后进行垃圾回收
    torch.cuda.empty_cache() if device.type == 'cuda' else None
    torch.save(model, f'model/Conv_1.pth')

    # 绘制损失曲线 - 使用更少的内存绘制
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='train')
    plt.plot(test_losses, label='test')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(f'model/loss.png')
    plt.close()  # 关闭图形释放内存

    print('训练完成！')