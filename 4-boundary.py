import math, random

random.seed(5)
def sigmoid(z): return 1 / (1 + math.exp(-z))
data = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 1)]
w1, w2, b = random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1)
lr = 2.0
def guess(x1, x2): return sigmoid(w1 * x1 + w2 * x2 + b)
def loss(): return sum((guess(x1, x2) - y) ** 2 for (x1, x2), y in data) / len(data)
for epoch in range(3000):
    g1 = g2 = gb = 0.0
    for (x1, x2), y in data:
        out = guess(x1, x2)
        d = 2 * (out - y) * out * (1 - out) / len(data)
        g1 += d * x1; g2 += d * x2; gb += d
    w1 -= lr * g1; w2 -= lr * g2; b -= lr * gb
print("after training: w1 %.3f  w2 %.3f  b %.3f" % (w1, w2, b))
print("loss %.4f" % loss())
print()
print("the line where the neuron is exactly unsure:")
print("  %.3f * x1 + %.3f * x2 + %.3f = 0" % (w1, w2, b))
if abs(w2) > 1e-9:
    print("  x2 = %.3f - %.3f * x1" % (-b / w2, -w1 / w2))
print()
print("new points it never saw:")
for p in [(0.2, 0.9), (0.9, 0.1), (0.1, 0.1), (0.6, 0.6), (0.05, 0.3)]:
    print("  %s -> %.3f  %s" % (p, guess(*p), "yes" if guess(*p) > 0.5 else "no"))
