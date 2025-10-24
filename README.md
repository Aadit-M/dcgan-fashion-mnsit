# DCGAN for Fashion-MNIST Generation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A Deep Convolutional Generative Adversarial Network (DCGAN) built with PyTorch. This model is trained on the Fashion-MNIST dataset to generate novel, realistic images of clothing items.

This project is a hands-on implementation of a foundational generative AI model, demonstrating the principles of adversarial training.

## Table of Contents
- [Project Overview](#project-overview)
- [Results](#results)
- [Architecture](#architecture)
- [How to Use](#how-to-use)
- [Technologies Used](#technologies-used)
- [License](#license)

## Project Overview

This project implements a DCGAN, a model composed of two competing neural networks:
* **The Generator**: A deconvolutional network (reverse CNN) that attempts to create realistic 64x64 grayscale images from a 100-dimension random noise vector.
* **The Discriminator**: A standard convolutional network (CNN) that acts as a binary classifier, attempting to distinguish between real images (from the dataset) and fake images (from the Generator).

Over 50 epochs of training, the Generator learns to produce convincing fakes, while the Discriminator gets better at spotting them, resulting in a model capable of generating new clothing items.

## Results

The model was successfully trained for 50 epochs. The progression from random noise to coherent images is clear.

| Epoch 1 (Initial Noise) | Epoch 50 (Final Result) |
| :---: | :---: |
| <img src="epoch_1.png" width="400"> | <img src="epoch_50.png" width="400"> |

The final generated images show recognizable (though not perfect) shapes of shoes, trousers, shirts, and bags, demonstrating that the model learned the underlying patterns of the Fashion-MNIST dataset.

## Architecture
The network architectures are based on the original DCGAN paper:
* **Generator**: Uses `ConvTranspose2d` layers to upsample the latent vector, with `BatchNorm2d` and `ReLU` activations. The final layer uses a `Tanh` activation.
* **Discriminator**: Uses `Conv2d` layers to downsample the input image, with `BatchNorm2d` and `LeakyReLU(0.2)` activations.

## How to Use

You can explore this project in two ways:

### 1. Run the Notebook
The file `dcgans-fashionmnist.ipynb` contains the complete end-to-end code, from data loading to training and visualization. You can run this in an environment like Kaggle or Google Colab (ensure a GPU is enabled).

### 2. Use the Pre-trained Models
To skip the 20-30 minute training process, you can load the included pre-trained model weights.

The files `generator.pth` and `discriminator.pth` contain the model weights after 50 epochs of training.

```python
import torch
import torch.nn as nn
# --- (Ensure the Generator class definition is present) ---

# Define model parameters
latent_dim = 100
image_channels = 1
features_g = 64
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize model and load weights
gen = Generator(latent_dim, image_channels, features_g).to(device)
gen.load_state_dict(torch.load("generator.pth", map_location=device))
gen.eval() # Set to evaluation mode

# --- Now you can generate images ---
noise = torch.randn(1, latent_dim, 1, 1, device=device)
fake_image = gen(noise)
```

---

## Technologies Used

This project leverages the following tools and frameworks:

- Python 3
- PyTorch
- NumPy
- Matplotlib
- Kaggle / Google Colab (for GPU-accelerated training)
- Git & GitHub
---

## License
This project is licensed under the MIT License — see the LICENSE file for details.
