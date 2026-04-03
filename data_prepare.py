import torch
import math
import matplotlib.pyplot as plt

def generate_data(n_samples=2000):
    # 1. 生成 X_0: 二维标准高斯噪声
    x0 = torch.randn(n_samples, 2)
    
    # 2. 生成 X_1: 二维螺旋线 (Swiss Roll 的 2D 平替)
    # 利用极坐标生成：半径 r 和角度 theta 成正比
    # 对 rand 开根号是为了让点在螺旋线上分布得更均匀，不会全挤在中心
    theta = torch.sqrt(torch.rand(n_samples)) * 6 * math.pi 
    r = theta + math.pi 
    
    x1_x = r * torch.cos(theta)
    x1_y = r * torch.sin(theta)
    x1 = torch.stack([x1_x, x1_y], dim=1)
    
    # 将 X_1 标准化 (均值 0，方差 1)，这对模型收敛很重要
    x1 = (x1 - x1.mean(dim=0)) / x1.std(dim=0)
    
    return x0, x1

def plot_distributions(x0, x1):
    plt.figure(figsize=(10, 5))
    
    # 画 X_0
    plt.subplot(1, 2, 1)
    plt.scatter(x0[:, 0].numpy(), x0[:, 1].numpy(), alpha=0.5, s=10, c='#1f77b4')
    plt.title("$X_0$: Gaussian Noise")
    plt.xlim(-4, 4)
    plt.ylim(-4, 4)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # 画 X_1
    plt.subplot(1, 2, 2)
    plt.scatter(x1[:, 0].numpy(), x1[:, 1].numpy(), alpha=0.5, s=10, c='#ff7f0e')
    plt.title("$X_1$: Target Distribution (Spiral)")
    plt.xlim(-4, 4)
    plt.ylim(-4, 4)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # 运行并可视化
    x0, x1 = generate_data(2000)
    plot_distributions(x0, x1)