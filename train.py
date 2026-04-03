from model import FlowNetwork
import torch
import torch.optim as optim
from tqdm import tqdm
from data_prepare import generate_data

model = FlowNetwork()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

def train(model, optimizer, steps=5000, batch_size=512):
    model.train()
    pbar = tqdm(range(steps))
    for step in pbar:
        x0, x1 = generate_data(batch_size)

        t = torch.rand(batch_size, 1)

        xt = (1 - t) * x0 + t * x1
        v_target = x1 - x0

        optimizer.zero_grad()
        v_pred = model(xt, t)
        loss = torch.mean((v_pred - v_target)**2)
        loss.backward()

        optimizer.step()

        pbar.set_description(f"Loss: {loss.item():.4f}")

if __name__ == "__main__":
    train(model, optimizer)