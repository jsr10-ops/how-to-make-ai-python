# How to make AI - the code

The Python from the "How to make AI" video: one neuron, then a small network, then a digit recogniser, all written from scratch.

Pure Python. No third-party libraries, no NumPy - only `math` and `random` from the standard library.

## Run order

1. `one_neuron.py` - one neuron with two inputs learning OR by gradient descent, printing the loss as it trains.
2. `xor_one.py` - the same single neuron on XOR, which it cannot learn; the loss stops falling.
3. `network.py` - the same idea with a hidden layer of three neurons, and XOR starts working.
4. `boundary.py` - prints the trained weights and the decision line `w1*x1 + w2*x2 + b = 0`, then classifies points it never saw.
5. `lr_sweep.py` - the same training at six learning rates, from 0.05 to 200, to show what too large a step does.
6. `digit.py` - a 196-40-10 sigmoid network trained on MNIST, around 90% on the test set after 30 epochs.

Run each one with `python3 one_neuron.py`, `python3 xor_one.py`, and so on.

## MNIST data for digit.py

`digit.py` reads four files from a folder named `data/` next to it:

```
data/train-images-idx3-ubyte
data/train-labels-idx1-ubyte
data/t10k-images-idx3-ubyte
data/t10k-labels-idx1-ubyte
```

These are the original MNIST files from Yann LeCun's MNIST page, which is no longer online. They are still served by the CVDF mirror that TensorFlow Datasets uses, gzipped:

- https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz
- https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz
- https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz
- https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz

A GitHub mirror of the same four files is at https://github.com/fgnt/mnist.

Download them, gunzip them, and put the unpacked files in `data/` with the names above:

```bash
mkdir -p data
cd data
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -O "https://storage.googleapis.com/cvdf-datasets/mnist/$f.gz"
  gunzip "$f.gz"
done
cd ..
python3 digit.py
```

How the loader works: it opens each file in binary, skips the 16-byte header on the image files and the 8-byte header on the label files, and turns each 28x28 digit into 196 numbers by averaging each 2x2 block and dividing by 255, so every input is between 0 and 1.
