

# Input and target
x = 0.5
target = 1

# Hidden layer: 2 neurons
w1, b1 = 0.8, 0.1
w2, b2 = -0.4, 0.3

# Output layer
v1, v2, c = 0.7, 0.5, 0.1

learning_rate = 0.01

for epoch in range(100):

    # 1. Forward pass
    z1 = x * w1 + b1
    z2 = x * w2 + b2

    a1 = max(0, z1)
    a2 = max(0, z2)

    z_out = v1 * a1 + v2 * a2 + c
    prediction = max(0, z_out)

    # 2. Calculate loss
    loss = (prediction - target) ** 2

    # 3. Backpropagate through output ReLU
    dL_dzout = 2 * (prediction - target)

    if z_out <= 0:
        dL_dzout = 0

    # 4. Gradients for output layer
    dL_dv1 = dL_dzout * a1
    dL_dv2 = dL_dzout * a2
    dL_dc = dL_dzout

    # 5. Gradients for hidden layer
    dL_da1 = dL_dzout * v1
    dL_da2 = dL_dzout * v2

    dL_dz1 = dL_da1 if z1 > 0 else 0
    dL_dz2 = dL_da2 if z2 > 0 else 0

    dL_dw1 = dL_dz1 * x
    dL_db1 = dL_dz1

    dL_dw2 = dL_dz2 * x
    dL_db2 = dL_dz2

    # 6. Update all parameters
    w1 -= learning_rate * dL_dw1
    b1 -= learning_rate * dL_db1

    w2 -= learning_rate * dL_dw2
    b2 -= learning_rate * dL_db2

    v1 -= learning_rate * dL_dv1
    v2 -= learning_rate * dL_dv2
    c -= learning_rate * dL_dc

    if epoch % 10 == 0:
        print(epoch, "loss:", loss, "prediction:", prediction)

# Recalculate using the final parameters
z1 = x * w1 + b1
z2 = x * w2 + b2

a1 = max(0, z1)
a2 = max(0, z2)

z_out = v1 * a1 + v2 * a2 + c
prediction = max(0, z_out)
loss = (prediction - target) ** 2

print("Final prediction:", prediction)
print("Final loss:", loss)
