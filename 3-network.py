import math, random

random.seed(6)

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

data = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]

HIDDEN = 3
w1 = [[random.uniform(-1, 1), random.uniform(-1, 1)] for _ in range(HIDDEN)]
b1 = [random.uniform(-1, 1) for _ in range(HIDDEN)]
w2 = [random.uniform(-1, 1) for _ in range(HIDDEN)]
b2 = random.uniform(-1, 1)
lr = 2.0

def forward(x1, x2):
    h = [sigmoid(w1[j][0] * x1 + w1[j][1] * x2 + b1[j]) for j in range(HIDDEN)]
    out = sigmoid(sum(w2[j] * h[j] for j in range(HIDDEN)) + b2)
    return h, out

def loss():
    return sum((forward(x1, x2)[1] - y) ** 2 for (x1, x2), y in data) / len(data)

print("epoch   loss")
for epoch in range(1, 6001):
    gw1 = [[0.0, 0.0] for _ in range(HIDDEN)]
    gb1 = [0.0] * HIDDEN
    gw2 = [0.0] * HIDDEN
    gb2 = 0.0
    for (x1, x2), y in data:
        h, out = forward(x1, x2)
        d = 2 * (out - y) * out * (1 - out) / len(data)
        for j in range(HIDDEN):
            gw2[j] += d * h[j]
        gb2 += d
        dh = [d * w2[j] * h[j] * (1 - h[j]) for j in range(HIDDEN)]
        for j in range(HIDDEN):
            gw1[j][0] += dh[j] * x1
            gw1[j][1] += dh[j] * x2
            gb1[j] += dh[j]
    for j in range(HIDDEN):
        w1[j][0] -= lr * gw1[j][0]
        w1[j][1] -= lr * gw1[j][1]
        b1[j] -= lr * gb1[j]
        w2[j] -= lr * gw2[j]
    b2 -= lr * gb2
    if epoch % 500 == 0:
        print(f"{epoch:6d}  {loss():.4f}")

print("final loss", round(loss(), 4))
for (x1, x2), y in data:
    h, out = forward(x1, x2)
    hs = " ".join(f"{v:.2f}" for v in h)
    print(f"{x1} {x2}  want {y}  hidden [{hs}]  got {out:.3f}")
