import math, random, time

SIZE = 14
NIN = SIZE * SIZE
NH = 40

def read_images(path):
    with open(path, "rb") as f:
        f.read(16)
        return f.read()

def read_labels(path):
    with open(path, "rb") as f:
        f.read(8)
        return f.read()

def pixels(raw, i):
    out = []
    base = i * 784
    step = 28 // SIZE
    for y in range(SIZE):
        for x in range(SIZE):
            s = 0
            for dy in range(step):
                for dx in range(step):
                    s += raw[base + (y * step + dy) * 28 + (x * step + dx)]
            out.append(s / (255.0 * step * step))
    return out

def sigmoid(z):
    if z < -60:
        return 0.0
    return 1 / (1 + math.exp(-z))

train_x = read_images("data/train-images-idx3-ubyte")
train_y = read_labels("data/train-labels-idx1-ubyte")
test_x = read_images("data/t10k-images-idx3-ubyte")
test_y = read_labels("data/t10k-labels-idx1-ubyte")

random.seed(1)
w1 = [[random.uniform(-0.5, 0.5) for _ in range(NIN)] for _ in range(NH)]
b1 = [0.0] * NH
w2 = [[random.uniform(-0.5, 0.5) for _ in range(NH)] for _ in range(10)]
b2 = [0.0] * 10

def forward(x):
    h = []
    for j in range(NH):
        z = b1[j]
        wj = w1[j]
        for i in range(NIN):
            z += wj[i] * x[i]
        h.append(sigmoid(z))
    out = []
    for k in range(10):
        z = b2[k]
        wk = w2[k]
        for j in range(NH):
            z += wk[j] * h[j]
        out.append(sigmoid(z))
    return h, out

def predict(x):
    h, out = forward(x)
    best = 0
    for k in range(1, 10):
        if out[k] > out[best]:
            best = k
    return best

def test_accuracy(limit=1000):
    right = 0
    for i in range(limit):
        if predict(pixels(test_x, i)) == test_y[i]:
            right += 1
    return 100.0 * right / limit

def main():
    print("before training, accuracy %.1f%%" % test_accuracy())
    lr = 0.08
    t0 = time.time()
    for epoch in range(1, 31):
        for i in range(epoch * 1000 - 1000, epoch * 1000):
            x = pixels(train_x, i)
            y = train_y[i]
            h, out = forward(x)
            d2 = []
            for k in range(10):
                want = 1.0 if k == y else 0.0
                d2.append(2 * (out[k] - want) * out[k] * (1 - out[k]))
            d1 = []
            for j in range(NH):
                s = 0.0
                for k in range(10):
                    s += d2[k] * w2[k][j]
                d1.append(s * h[j] * (1 - h[j]))
            for k in range(10):
                for j in range(NH):
                    w2[k][j] -= lr * d2[k] * h[j]
                b2[k] -= lr * d2[k]
            for j in range(NH):
                wj = w1[j]
                for i2 in range(NIN):
                    wj[i2] -= lr * d1[j] * x[i2]
                b1[j] -= lr * d1[j]
        print("epoch %d  accuracy %.1f%%  %.1f s" % (epoch, test_accuracy(), time.time() - t0))
    print()
    print("the first five it gets wrong:")
    wrong = 0
    for i in range(1000):
        x = pixels(test_x, i)
        got = predict(x)
        if got != test_y[i]:
            print("  image %3d  it says %d  the answer is %d" % (i, got, test_y[i]))
            wrong += 1
            if wrong == 5:
                break

if __name__ == "__main__":
    main()
