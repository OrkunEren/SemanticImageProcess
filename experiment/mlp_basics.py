import torch
from torch import nn


class SimpleNetwork(nn.Module):

    def __init__(self, use_activation: bool):
        super().__init__()

        self.layer1 = nn.Linear(1, 16)

        self.activation = (
            nn.ReLU() if use_activation
            else nn.Identity()
        )

        self.layer2 = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor):

        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)

        return x

def train(model, x, target, epochs=2000):

    loss_function = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.01
    )

    for epoch in range(epochs):

        optimizer.zero_grad()

        prediction = model(x)

        loss = loss_function(prediction, target)

        loss.backward()

        optimizer.step()

        if epoch % 500 == 0:
            print(
                f"Epoch: {epoch} | "
                f"Loss: {loss.item():.6f}"
            )

    with torch.no_grad():
        final_loss = loss_function(model(x), target)

    return final_loss.item()

x = torch.linspace(-3, 3, 101).reshape(-1, 1)
target = x ** 2

torch.manual_seed(42)
linear_model = SimpleNetwork(use_activation=False)

torch.manual_seed(42)
nonlinear_model = SimpleNetwork(use_activation=True)

print("\nTraining Linear Model")

linear_loss = train(linear_model, x, target)

print("\nTraining Nonlinear Model")

nonlinear_loss = train(nonlinear_model, x, target)

print("\nFinal Results")

print("Linear Loss:", linear_loss)
print("Nonlinear Loss:", nonlinear_loss)

test_x = torch.tensor([
    [-2.75],
    [-1.25],
    [0.25],
    [1.75],
    [2.75]
])

with torch.no_grad():

    print("Target:")
    print(test_x ** 2)

    print("Linear Prediction:")
    print(linear_model(test_x))

    print("Nonlinear Prediction:")
    print(nonlinear_model(test_x))