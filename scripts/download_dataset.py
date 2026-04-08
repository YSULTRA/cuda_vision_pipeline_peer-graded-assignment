#!/usr/bin/env python3
# Copyright 2024 CUDA Vision Pipeline
# Downloads 2,000 CIFAR-10 images as 8-bit grayscale PNGs to data/input/.
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT       = os.path.dirname(SCRIPT_DIR)
OUT_DIR    = os.path.join(ROOT, 'data', 'input')
os.makedirs(OUT_DIR, exist_ok=True)

existing = len([f for f in os.listdir(OUT_DIR) if f.endswith('.png')])
if existing >= 2000:
    print(f"Dataset already present ({existing} PNGs). Skipping.")
    sys.exit(0)

import torchvision
import torchvision.transforms as T
from PIL import Image

print("Downloading CIFAR-10...")
dataset = torchvision.datasets.CIFAR10(
    root='/tmp/cifar10', train=True, download=True, transform=T.ToTensor())

for i in range(2000):
    img_tensor, _ = dataset[i]
    gray = (0.299 * img_tensor[0]
          + 0.587 * img_tensor[1]
          + 0.114 * img_tensor[2]).numpy()
    Image.fromarray((gray * 255).astype('uint8')).save(
        os.path.join(OUT_DIR, f'img_{i:05d}.png'))
    if i % 500 == 0:
        print(f"  {i} / 2000")

saved = len([f for f in os.listdir(OUT_DIR) if f.endswith('.png')])
print(f"Done — {saved} PNGs saved to {OUT_DIR}")
