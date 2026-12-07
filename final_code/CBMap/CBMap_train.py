# -*- coding: utf-8 -*-
"""
Created on Thu Jul 10 16:08:33 2025

@author: shuaishuai
"""
import numpy as np
import glob,os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score,mean_absolute_error
from torch.optim.lr_scheduler import ReduceLROnPlateau
import random
from astropy.io import fits
import jkf.sim2 as sim
from torch.utils import data



def apply_psf_constraints(model):
    """物理约束：PSF核应为非负且归一化"""
    
    with torch.no_grad():
        for param in model.psf_conv.parameters():
            param.data.clamp_(min=0)
            ww=param.data.sum()
            param.data.div_(ww)
      
def visualize_psf(psf_weights, epoch ,path):
    """可视化PSF卷积核"""
    psf = psf_weights.squeeze().cpu().detach().numpy()
    
    plt.figure(figsize=(10, 5))
    plt.subplot(121)
    plt.imshow(psf, cmap='viridis')
    plt.title(f"PSF Kernel - Epoch {epoch}")
    plt.colorbar()
    
    plt.subplot(122)
    plt.plot(psf[psf.shape[0]//2, :], 'r-')
    plt.title("Horizontal Cross-section")
    
    plt.tight_layout()
    plt.savefig(path+f'psf_epoch_{epoch}.png')
    plt.close()


    
import torch.nn as nn
import torch.nn.functional as F


def random_position1(n):
        return (np.random.randint(0, n),np.random.randint(0, n))
    
#####################构建ResNet模型###############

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
            #nn.LeakyReLU(negative_slope=0.1)
            nn.ReLU(inplace=True),           #激活函数
            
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

imsize=500
WH=500
mask=(sim.disk(2048,2048,700))[np.newaxis]>0
class FitsSet(data.Dataset): #训练集数据
    def __init__(self,file):
        # 所有数据的绝对路径
        self.imgs=glob.glob(file)
    def __getitem__(self, index):
        img_path = self.imgs[index-1]
        dat,h = sim.fitsread(img_path)
        B=h['C-Bright']
        
        C=h['contrast']
        
        dat[0]*=100
        
        dat[2]=(dat[2])/B*100#+1000
        
        dat=(dat*mask)[:,WH:-WH,WH:-WH] #根据数据文件格式打开文件   
   
        high=dat[2].astype('float32')#标签图像
        low=dat[:2].astype('float32') #输入图像
        high=np.maximum(high,0)
        
        #随机数据增广
        flip=random.randint(0,1) #随机数据镜像
        if flip == 1:
            high=high[:,::-1]
            low=low[:,:,::-1]

        flip=random.randint(0,3) #随机数据旋转0，90，180，270度
        if flip==1:
            high=np.rot90(high)
            low=np.rot90(low,1,axes=(-2,-1))
        if flip==2:
            high=np.rot90(high,2)
            low=np.rot90(low,2,axes=(-2,-1))  
        if flip==3:
            high=np.rot90(high,3)
            low=np.rot90(low,3,axes=(-2,-1))     

        _,h,w=low.shape
        #随机切大小有imsize的图像块
        for i in range(100):
            starth=0
            endh=h-imsize-1
            h0=random.randint(starth,endh)
            
            startw=0
            endw=w-imsize-1
            w0=random.randint(startw,endw)
            
            high0=high[h0:(h0+imsize),w0:(w0+imsize)].astype('float32')
            low0=low[:,h0:(h0+imsize),w0:(w0+imsize)].astype('float32')
            if ((high0>100).sum()) >100:
                break
       
        #输入图像和标签数据的亚像元对齐，注意：如果输入和标签图像不是一种图像，不能做这一步
        
        
        
        high0=np.ascontiguousarray(high0, dtype=np.float32)
        low0=np.ascontiguousarray(low0, dtype=np.float32)
        high0=torch.from_numpy(high0).unsqueeze(0) #对于单输入单输出的网络，要从二维图像，变为三维张量。其中第一维维图像通道数
        low0=torch.from_numpy(low0)

        return low0,high0

    def __len__(self):
        return len(self.imgs)
# 在训练循环中添加梯度检查
def check_gradients(model):
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (1. / 2)
    print(f"Gradient norm: {total_norm}")
    return total_norm

def build_model_and_optimizer():
    model = ResNetRegressor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.8)
    return model, optimizer, scheduler
#####################加载数据###############
import gc
# 清理所有可能的内存
torch.cuda.empty_cache()
gc.collect()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


try:
    checkpoint = torch.load('checkpoint1.pth')
    model = ResNetRegressor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.load_state_dict(checkpoint['model_dict'])    #模型
    optimizer.load_state_dict(checkpoint['optimizer_dict'])  #优化器
    # 手动设置新的学习率
    for param_group in optimizer.param_groups:
        param_group['lr'] = 0.00005   # 或你想要的任何值
    
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,step_size=20, gamma=0.8)
    from_scratch = False
    print('yes')
except:
    model, optimizer, scheduler = build_model_and_optimizer()
    from_scratch = True
    print('no')


##定义损失
criterion = nn.MSELoss()
criterion2 = nn.L1Loss()






# 创建数据加载器

train_dataset=FitsSet('3channel/train_q*2022*.fits') #训练集
test_dataset=FitsSet('3channel/valid_q_SUTRI_2022*.fits') #验证集

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True) ###batch_size 批次大小  shuffle 随机抽取
test_loader = DataLoader(test_dataset, batch_size=10, shuffle=False)




# 清理缓存（在训练循环开始时执行）
torch.cuda.empty_cache()

# 启用交互模式                                                    
plt.ion()
    
# ================== 初始化画布和子图（仅一次） ==================
fig = plt.figure(figsize=(18, 10))
gs = gridspec.GridSpec(3, 4, width_ratios=[1,1,1,1], height_ratios=[1.2,1.2,1])

# 创建所有子图对象
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[0, 2])
ax4 = fig.add_subplot(gs[0, 3])
ax5 = fig.add_subplot(gs[1, 0])  # 跨前两列
ax6 = fig.add_subplot(gs[1, 1])  # 跨前两列
ax9 = fig.add_subplot(gs[1, 2:])
ax7 = fig.add_subplot(gs[2, :2])  # 跨最后两列
ax8 = fig.add_subplot(gs[2, 2:])  # 跨最后两列

# 初始化图像和散点对象（占位符）
def init_plot(ax, data, title):
    
    im = ax.imshow(data,cmap='gray')
    #plt.colorbar(im)
    ax.set_title(title)
    return im

# 初始占位数据
dummy_data = np.zeros((400, 400))
im1_obj = init_plot(ax1, dummy_data, 'im171')
im2_obj = init_plot(ax2, dummy_data, 'im304')
im3_obj = init_plot(ax3, dummy_data, 'target')
im4_obj = init_plot(ax4, dummy_data, 'output')
im6_obj = init_plot(ax6, dummy_data, 'hr')


diff_im = ax5.imshow(dummy_data,cmap='gray')
#plt.colorbar(diff_im)
ax5.set_title('im1 - im2')

scatter7 = ax7.scatter([], [], alpha=0.5, s=2)
line7 = ax7.plot([], [], 'r--', label="Perfect Prediction")[0]
ax7.legend()
ax7.grid(True, linestyle='--', alpha=0.6)
ax7.set_title('HR  vs Target')

scatter8 = ax8.scatter([], [], c=[], cmap='hot', alpha=0.5, s=2, vmin=0, vmax=1)
line8 = ax8.plot([], [], 'r--', label="Perfect Prediction")[0]
ax8.legend()
ax8.grid(True, linestyle='--', alpha=0.6)
ax8.set_title('LR  vs Target')

cax8 = fig.add_axes([ax8.get_position().x1 + 0.01,
                     ax8.get_position().y0,
                     0.01,
                     ax8.get_position().height])
cbar8 = plt.colorbar(scatter8, cax=cax8, label='Density')

line_train, = ax9.plot([], [], label='Training Loss', color='blue')
line_val, = ax9.plot([], [], label='Validation Loss', color='red')
ax9.legend()
ax9.grid(True, linestyle='--', alpha=0.6)

# ================== 添加颜色条 ==================
# 为ax5添加颜色条（放在右侧）
cax = fig.add_axes([ax5.get_position().x1 + 0.01,  # x位置
                   ax5.get_position().y0,         # y位置
                   0.01,                          # 宽度
                   ax5.get_position().height])    # 高度
plt.colorbar(diff_im, cax=cax)

plt.show(block=False)  # 非阻塞显示
plt.pause(0.1)  # 初始短暂暂停确保窗口创建



# 训练循环
start=100
begin=200
num_epochs = 100
loss_1=[]
loss_2=[]
learning_rates = []
Epoch=[]

total_step = len(train_loader) #训练集批次（batch)数
test_step=len(test_loader) #验证集批次（batch)数

GRAD_THRESHOLD = 1e-12   # 低于此值视为梯度死亡
EARLY_EPOCHS = 5         # 只在前5个epoch检查（之后梯度为0基本不可能，检查反而拖慢速度）
MAX_RESTARTS = 10        # 防止无限重启
restart_count = 0
restart_needed = False


for epoch in tqdm(range(num_epochs)):
    eploss=0
    model.train()
    #model.eval()
    train_loss = 0.0
    train_samples = 0
    test_samples = 0
    #获取当前学习率并记录
    current_lr = optimizer.param_groups[0]['lr']
   
    

    count=0
    for inputs, targets in tqdm(train_loader,mininterval=0.5,position=0,leave=True):
        
        inputs, targets = inputs.to(device), targets.to(device)
        
        # 混合精度前向
        
        hr, outputs = model(inputs)
        targets = targets  ##########
        
        # Loss计算
        loss = criterion(outputs[:,:,15:-15,15:-15], targets[:,:,15:-15,15:-15])
       
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        if from_scratch and epoch < EARLY_EPOCHS:
            gnorm = check_gradients(model)
            if not np.isfinite(gnorm) or gnorm < GRAD_THRESHOLD:
                restart_needed = True
                break   # 跳出batch循环，不执行optimizer.step()
        
        
        optimizer.step()
        
        apply_psf_constraints(model)  # 每次迭代后应用约束
        
        
        
        train_loss +=loss.item() * inputs.size(0)
        train_samples += inputs.size(0)
        lossvalue=loss.item() #获取loss值
        eploss+=lossvalue #在一个step里面累积loss值
        count+=1
        del hr, outputs, loss, inputs, targets
        torch.cuda.empty_cache()
    
    if restart_needed:
        restart_count += 1
        if restart_count > MAX_RESTARTS:
            raise RuntimeError('梯度反复死亡，请检查网络结构/学习率/数据')
        print(f'>>> 第 {epoch} 个epoch检测到梯度死亡（范数<1e-12），'
              f'第 {restart_count} 次重新初始化，从头训练')
        model, optimizer, scheduler = build_model_and_optimizer()
        loss_1.clear()
        loss_2.clear()
        Epoch.clear()
        restart_needed = False
        continue   # 重新执行当前epoch
    
    
    # 验证阶段
    #model.eval()
    test_loss = 0.0
    # 创建画布和网格布局
    
    Vloss=0
    # ================== 循环内仅更新数据 ==================
    with torch.no_grad():
        test_loss = 0.0
        count = 0
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            hr, outputs = model(inputs)
            
            targets = targets  ##########
            # 组合Loss计算
            loss = criterion(outputs[:,:,15:-15,15:-15], targets[:,:,15:-15,15:-15])
            
            test_loss += loss.item() * inputs.size(0)
            test_samples += inputs.size(0)
            
           
            vloss=loss.item() #获取loss值
            Vloss+=vloss #在一个step里面累积loss值
           
           
            count += 1
    
            # 提取当前batch的第一个样本
            im171 = inputs[0][1].squeeze().cpu().numpy()
            im304 = inputs[0][0].squeeze().cpu().numpy()
            im1 = targets[0].squeeze().cpu().numpy()
            im2 = outputs[0].squeeze().detach().cpu().numpy()
            im_hr = hr[0].squeeze().detach().cpu().numpy()
           
            
            
            im1_float = im1.astype(np.float32)          # 先转浮点，避免整数除法
            diff = np.divide(im1_float - im2, im1_float,
                 where=(im1_float != 0),
                 out=np.zeros_like(im1_float))
                
           
            
            def M_ean(im):
                v_max=(im.mean()+3*im.std())
                v_min=np.maximum(np.mean(im)-3*im.std(),0)
                return v_max,v_min
            
            
            # 更新图像数据
            v_max,v_min=M_ean(im171)
            im1_obj.set_data(im171)
            im1_obj.set_clim(vmin=v_min, vmax=v_max)
            
            v_max,v_min=M_ean(im304)
            im2_obj.set_data(im304)
            im2_obj.set_clim(vmin=v_min, vmax=v_max)
            
            
            v_max,v_min=M_ean(im1)
            im3_obj.set_data(im1)
            im3_obj.set_clim(vmin=v_min, vmax=v_max)
            
    
            v_max,v_min=M_ean(im2)
            im4_obj.set_data(im2)
            im4_obj.set_clim(vmin=v_min, vmax=v_max)
            
            im6_obj.set_data(im_hr)
            im6_obj.set_clim(vmin=v_min, vmax=v_max)
            
            diff_im.set_data(diff)
            diff_im.set_clim(vmin=-1, vmax=1)
            
            
            # 更新散点图
            
            y_true1 = im1[15:-15,15:-15].flatten()
            y_pred1 = im_hr[15:-15,15:-15].flatten()
        
            y_true2 = im1[15:-15,15:-15].flatten()
            y_pred2 = im2[15:-15,15:-15].flatten()
            
            
            
            scatter7.set_offsets(np.c_[y_true1, y_pred1])
            # 绘制45度参考线
            max_val = max(np.max(y_true1), np.max(y_pred1))
            line7.set_data([0, max_val], [0, max_val])
            ax7.relim()
            ax7.autoscale_view()
            
    
            
            # ---- 更新 scatter8 (同理) ----
            hist2, xedges2, yedges2 = np.histogram2d(y_true2, y_pred2, bins=50)
            xbin2 = np.clip(np.digitize(y_true2, xedges2)-1, 0, hist2.shape[0]-1)
            ybin2 = np.clip(np.digitize(y_pred2, yedges2)-1, 0, hist2.shape[1]-1)
            density2 = hist2[xbin2, ybin2]
            
            scatter8.set_offsets(np.c_[y_true2, y_pred2])
            scatter8.set_array(density2)
            scatter8.set_clim(vmin=0, vmax=density2.max())
            cbar8.update_normal(scatter8)
            
            max_val = max(np.max(y_true2), np.max(y_pred2))
            line8.set_data([0, max_val], [0, max_val])
            ax8.relim()
            ax8.autoscale_view()
            
            ###
            
            line_train.set_data(Epoch, loss_1)
            line_val.set_data(Epoch, loss_2)
            ax9.relim()
            ax9.autoscale_view()
            
            
            # 强制刷新画布
            fig.canvas.draw_idle()  # 请求重绘
            fig.canvas.flush_events()
            plt.pause(0.1)  # 短暂暂停允许GUI更新
            
            
            #手动释放未使用的缓存
            del hr, outputs, loss, inputs, targets
            torch.cuda.empty_cache()
    
   
            
    # 打印统计信息
    train_loss = train_loss / train_samples
    test_loss = test_loss / test_samples
    
    print(train_loss,test_loss)
    loss_1.append(train_loss)
    loss_2.append(test_loss)
    Epoch.append(epoch)
    print(f'Epoch {epoch+1:03d} | Train Loss: {train_loss:.4f} | Test Loss: {test_loss:.4f} | lr: {current_lr:.4f}')
    
    scheduler.step() 
    
    
    # 在训练循环中
    if epoch % 10 == 0:
        visualize_psf(model.psf_conv.weight, epoch, path='model/')
        
    if epoch % 10 ==0:
        torch.save(model, 'model/'+f'Resnet_epoch{epoch}.pth')
        
    
    
# 训练结束后保存卷积核权重
final_conv_weights = model.psf_conv.weight.detach().cpu().numpy()
np.save('model/final_conv_kernel.npy', final_conv_weights)

# 可视化卷积核（可选）
plt.figure(figsize=(10, 8))
plt.imshow(final_conv_weights[0, 0], cmap='viridis')
plt.colorbar()
plt.title('Trained Convolution Kernel')
plt.savefig('model/final_conv_kernel.png')
plt.close()
plt.ioff()
plt.show()    


plt.figure()
plt.plot(loss_1,'r')##train
plt.plot(loss_2,'b')##test
plt.ioff()
plt.show()

checkpoint = {
    'model_dict': model.state_dict(),
    'optimizer_dict': optimizer.state_dict(),
    'epoch': epoch,
    'loss_train': loss_1,
    'loss_test': loss_2
}

torch.save(checkpoint, 'model/checkpoint.pth')

