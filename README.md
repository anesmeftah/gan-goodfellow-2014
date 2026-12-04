# GAN Implementation from Paper

A PyTorch implementation and experimental study of Generative Adversarial Networks on MNIST.

## Overview

Generative Adversarial Networks (GANs) train two models against each other. A generator learns to produce realistic samples from random noise. A discriminator learns to tell real samples from generated ones.

This project implements the original fully connected GAN proposed by Goodfellow et al. (2014). The goal is to understand and reproduce the core ideas behind adversarial training.

## Paper

Ian Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, Sherjil Ozair, Aaron Courville, Yoshua Bengio.
**Generative Adversarial Nets**, 2014. [arXiv:1406.2661](https://arxiv.org/abs/1406.2661)

## Implementation Details

| Component | Details |
|-----------|---------|
| Framework | PyTorch, torchvision |
| Dataset | MNIST (28x28 grayscale, flattened to 784, normalized to [-1, 1]) |
| Loss | Binary Cross Entropy (`nn.BCELoss`) |
| Optimizer | Adam, learning rate 0.0002, for both networks |
| Latent dimension | 100 (z ~ N(0, I)) |
| Batch size | 64 |
| Epochs | 100 in `scripts/train.py`, 200 in `main.ipynb` |

**Generator**

```
z (100) -> Linear(256) -> ReLU -> Linear(512) -> ReLU -> Linear(784) -> Tanh
```

**Discriminator**

```
x (784) -> Linear(512) -> LeakyReLU -> Linear(256) -> LeakyReLU -> Linear(1) -> Sigmoid
```

The discriminator outputs the probability that an input image is real. The generator is trained with the non-saturating loss: it maximizes log D(G(z)) by using real labels for generated images.

**Evaluation**

Both FID scripts compare 10,000 generated samples with the MNIST test set.

- `scripts/fid_inception.py`: standard FID using InceptionV3 features (via `pytorch-fid`). Comparable with published values.
- `scripts/fid.py`: Fréchet distance on features from a small MNIST classifier (`scripts/cnn_classifier.py`). Useful as an MNIST-specific check, but not comparable with standard FID.

## Results

The generator learns quickly. Samples go from noise at the start of training to recognizable digits. A fixed noise batch of 64 vectors is saved after every epoch in `generated/`.

| Epoch 1 | Epoch 200 |
|---------|-----------|
| ![Epoch 1](generated/epoch_000.png) | ![Epoch 200](generated/epoch_199.png) |

By epoch 200 the samples are dominated by a few classes, mostly 1 and 7. This is a sign of partial mode collapse.

| Metric | Value |
|--------|-------|
| FID (InceptionV3) | _To be added_ |
| FID (MNIST CNN features) | 37.48 |

## Project Structure

```
.
├── main.ipynb                 # Exploratory notebook (200-epoch training run)
├── models/
│   ├── generator.py           # Generator network
│   ├── discriminator.py       # Discriminator network
│   ├── generator_weights.pth  # Trained generator weights
│   └── model_weights.pth      # CNN classifier weights used for FID
├── scripts/
│   ├── train.py               # GAN training
│   ├── generate.py            # Generates 10,000 samples into generated_samples/
│   ├── cnn_classifier.py      # MNIST classifier used as a feature extractor
│   ├── fid.py                 # FID on MNIST classifier features
│   └── fid_inception.py       # Standard FID (InceptionV3)
├── generated/                 # Per-epoch sample grids
├── generated_samples/         # Samples used for evaluation
└── data/                      # MNIST (downloaded automatically)
```

## How to Run

Run these commands from the repository root.

```bash
git clone <repository-url>
cd GAN
pip install -r requirements.txt

# Train the GAN (saves models/generator_weights.pth and generated/epoch_*.png)
python -m scripts.train

# Generate 10,000 samples for evaluation
python -m scripts.generate

# Standard FID (downloads InceptionV3 weights on first run)
python scripts/fid_inception.py

# Optional: FID on MNIST classifier features
python scripts/cnn_classifier.py
python scripts/fid.py
```

## Future Improvements

- Experiment with DCGAN (convolutional generator and discriminator)
- Add Inception Score and precision/recall metrics
- Train on more complex datasets
