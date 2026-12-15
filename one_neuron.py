import math, random

random.seed(5)

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

# one neuron, two inputs, learning OR
data = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 1)]

w1, w2, b = random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1)
lr = 2.0

def guess(x1, x2):
    return sigmoid(w1 * x1 + w2 * x2 + b)

def loss():
    return sum((guess(x1, x2) - y) ** 2 for (x1, x2), y in data) / len(data)

print("before training, loss", round(loss(), 4))
for (x1, x2), y in data:
    print(f"{x1} {x2}  want {y}  got {guess(x1, x2):.3f}")

print("epoch   loss")
for epoch in range(1, 3001):
    g1 = g2 = gb = 0.0
    for (x1, x2), y in data:
        out = guess(x1, x2)
        d = 2 * (out - y) * out * (1 - out) / len(data)
        g1 += d * x1
        g2 += d * x2
        gb += d
    w1 -= lr * g1
    w2 -= lr * g2
    b -= lr * gb
    if epoch % 500 == 0:
        print(f"{epoch:6d}  {loss():.4f}")

print("final loss", round(loss(), 4))
for (x1, x2), y in data:
    print(f"{x1} {x2}  want {y}  got {guess(x1, x2):.3f}")
