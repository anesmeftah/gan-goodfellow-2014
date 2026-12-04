import os

import torch
from torchvision.utils import save_image

from models.generator import Generator

LATENT_DIM = 100
NUM_IMAGES = 10000
BATCH_SIZE = 500
WEIGHTS_PATH = "models/generator_weights.pth"
OUTPUT_DIR = "generated_samples"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

generator = Generator(latent_dim=LATENT_DIM)
generator.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
generator.to(device)
generator.eval()

os.makedirs(OUTPUT_DIR, exist_ok=True)

count = 0
with torch.no_grad():
    while count < NUM_IMAGES:
        n = min(BATCH_SIZE, NUM_IMAGES - count)
        z = torch.randn(n, LATENT_DIM, device=device)
        images = generator(z).view(-1, 1, 28, 28)
        images = (images + 1) / 2  # [-1, 1] -> [0, 1]

        for img in images:
            save_image(img, os.path.join(OUTPUT_DIR, f"{count:05d}.png"))
            count += 1

print(f"Saved {count} images to {OUTPUT_DIR}/")
