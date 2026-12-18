import torch
from torch import nn


class LinearModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x: torch.Tensor):
        return self.linear(x)


x = torch.tensor([[1.], [2.], [3.], [4.], [5.]])
target = torch.tensor([[3.], [5.], [7.], [9.], [11.]])

model = LinearModel()

loss_function = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.05
)

for epoch in range(500):

    optimizer.zero_grad()

    prediction = model(x)

    loss = loss_function(prediction, target)

    loss.backward()

    optimizer.step()

    if epoch % 50 == 0:
        print(f"Epoch: {epoch} | Loss: {loss.item():.6f}")


print("Weight:", model.linear.weight.item())
print("Bias:", model.linear.bias.item())

with torch.no_grad():
    print("Prediction:", model(torch.tensor([[10.]])).item())