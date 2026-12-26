# use to expeiment with various variables 

import torch 
import torch.nn as nn 
import matplotlib.pyplot as plt


t_values = torch.linspace(0,10,200).reshape(-1,1)

x_values = torch.cos(2*t_values)

group_t = torch.split(t_values, 160)

train_t = group_t[0]
test_t = group_t[1]

group_x = torch.split(x_values, 160)

train_x = group_x[0]
test_x = group_x[1]

model = nn.Sequential(
    torch.nn.Linear(1,16),
    nn.Tanh(),
    nn.Linear(16,16),
    nn.Tanh(),
    nn.Linear(16,1)
)

loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
 
for epoch in range(3000):
   predictions = model(train_t)
   loss = loss_fn(predictions,train_x)

   optimizer.zero_grad()

   loss.backward()

   optimizer.step()

train_loss = loss_fn(model(train_t), train_x)

test_loss = loss_fn(model(test_t),test_x)

plt.plot(t_values.numpy(),model(t_values).detach().numpy(),label="Model Prediction")

plt.plot(t_values.numpy(), x_values.numpy(), label="Actual Solution")

plt.legend()

plt.xlabel("Time")
plt.ylabel("Displacement")

plt.title("Harmonic Oscillator: Model Prediction vs Actual Solution")

plt.savefig("ANN_visualization.png")

plt.show()