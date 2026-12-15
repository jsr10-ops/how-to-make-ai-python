import math, random

data = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 1)]

def train(lr, epochs=3000, seed=5):
    random.seed(seed)
    def sigmoid(z): return 1 / (1 + math.exp(-z))
    w1, w2, b = random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1)
    def guess(x1, x2): return sigmoid(w1 * x1 + w2 * x2 + b)
    for epoch in range(epochs):
        g1 = g2 = gb = 0.0
        for (x1, x2), y in data:
            out = guess(x1, x2)
            d = 2 * (out - y) * out * (1 - out) / len(data)
            g1 += d * x1; g2 += d * x2; gb += d
        w1 -= lr * g1; w2 -= lr * g2; b -= lr * gb
    l = sum((guess(x1, x2) - y) ** 2 for (x1, x2), y in data) / len(data)
    return l, [round(guess(x1, x2), 3) for (x1, x2), y in data]

print("lr      loss     answers")
for lr in (0.05, 0.5, 2.0, 20.0, 50.0, 200.0):
    l, outs = train(lr)
    print(f"{lr:6.2f}  {l:.4f}   {outs}")
