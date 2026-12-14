import torch 

#intialize the values
w1 = torch.tensor(0.8, requires_grad=True)
b1 = torch.tensor(0.1, requires_grad=True)

w2 = torch.tensor(-0.4, requires_grad=True)
b2 = torch.tensor(0.3, requires_grad=True)

v1 = torch.tensor(0.7, requires_grad=True)
v2 = torch.tensor(0.5, requires_grad=True)
c = torch.tensor(0.1, requires_grad=True)

x = torch.tensor(0.5)
target = torch.tensor(1.0)

#forward pass
h1 = torch.relu(w1 * x + b1)
h2 = torch.relu(w2 * x + b2)

output = v1 * h1 + v2 *  h2 + c 
loss = (output - target) ** 2

#Backpropogation
loss.backward()

# 

#outputs of the parameters 
for name,parameter in [("w1", w1), ("b1", b1),
    ("w2", w2), ("b2", b2),
    ("v1", v1), ("v2", v2), ("c", c)
]:
    print(name, parameter.grad.item())




