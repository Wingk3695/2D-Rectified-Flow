import torch
import torch.nn as nn

class FlowNetwork(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        # 输入维度是 3：2D 坐标 (x, y) 加上 1D 的时间 t
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2) # 输出维度是 2：x 和 y 方向的速度
        )

    def forward(self, x, t):
        # 把时间 t 拼接到坐标 x 后面
        # x shape: (Batch, 2), t shape: (Batch, 1)
        xt = torch.cat([x, t], dim=-1)
        return self.net(xt)