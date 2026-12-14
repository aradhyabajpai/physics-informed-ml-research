
import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(42)

epochs = 5000
learning_rate = 0.001
t = torch.linspace(0, 10, 200).reshape(-1, 1)t.requires_grad_(True)

model = nn.Sequential(
    nn.Linear(1, 16),
    nn.Tanh(),
    nn.Linear(16, 16),
    nn.Tanh(),
    nn.Linear(16, 1))

optimizer = optim.Adam(model.parameters(), lr=learning_rate)
t_initial = torch.tensor([[0.0]], requires_grad=True)

loss_history = []
physics_history = []

for epoch in range(epochs):
    optimizer.zero_grad()
    x_pred = model(t)
    dx_dt = torch.autograd.grad(
        x_pred,
        t,
        grad_outputs=torch.ones_like(x_pred),
        create_graph=True)[0]

    d2x_dt2 = torch.autograd.grad(
        dx_dt,
        t,
        grad_outputs=torch.ones_like(dx_dt),
        create_graph=True)[0]

    residual = d2x_dt2 + 4 * x_pred
    physics_loss = torch.mean(residual ** 2)
    x_initial = model(t_initial)

    dx_initial = torch.autograd.grad(
        x_initial,
        t_initial,
        grad_outputs=torch.ones_like(x_initial),
        create_graph=True)[0]
    initial_loss = (
        (x_initial - 1) ** 2
        + dx_initial ** 2).mean()
  
    loss = physics_loss + initial_loss

    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())
    physics_history.append(physics_loss.item())
  
model.eval()
t_test = torch.linspace(0, 10, 200).reshape(-1, 1)
t_test.requires_grad_(True)
x_exact = torch.cos(2 * t_test)
x_pinn = model(t_test)
with torch.no_grad():
    mse = torch.mean((x_pinn - x_exact) ** 2).item()

print("PINN-01 RESULTS")
print(f"Total Loss: {loss_history[-1]:.8f}")
print(f"Physics Loss: {physics_history[-1]:.8f}")
print(f"Validation MSE: {mse:.8f}")


