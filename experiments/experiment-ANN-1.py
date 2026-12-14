
import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(42)

omega = 2.0
epochs = 3000
learning_rate = 0.01

t = torch.linspace(0, 10, 200).reshape(-1, 1)
x = torch.cos(omega * t)

train_t = t[:160]
train_x = x[:160]
test_t = t[160:]
test_x = x[160:]

model = nn.Sequential(
    nn.Linear(1, 16),
    nn.Tanh(),
    nn.Linear(16, 16),
    nn.Tanh(),
    nn.Linear(16, 1)
)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

loss_history = []
for epoch in range(epochs):
    predictions = model(train_t)
    loss = criterion(predictions, train_x)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    loss_history.append(loss.item())

model.eval()
with torch.no_grad():
    train_predictions = model(train_t)
    test_predictions = model(test_t)
    all_predictions = model(t)

train_mse = criterion(train_predictions, train_x).item()
test_mse = criterion(test_predictions, test_x).item()

print("ANN-01 RESULTS")
print(f"Training MSE: {train_mse:.8f}")
print(f"Testing MSE:  {test_mse:.8f}")

