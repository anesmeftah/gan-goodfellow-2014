import torch
import torch.nn as nn
from cnn_classifier import CNNClassifier
from torch.utils.data import DataLoader , Dataset
from PIL import Image
from pathlib import Path
from torchvision.transforms import v2
import numpy as np
from scipy.linalg import sqrtm
from  torchvision import datasets

# using same preprocessing as in training
tfm = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32 , scale= True),
    v2.Normalize(mean=[0.5] , std=[0.5])
])

class ImageFiles(Dataset):
    def __init__(self, folder):
        self.paths = sorted(p for p in Path(folder).rglob("*")
                            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        return tfm(Image.open(self.paths[i]).convert("L"))  # [1, 28, 28], like MNIST

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


model = CNNClassifier()
model.load_state_dict(torch.load("models/model_weights.pth" , map_location=device))
model.to(device=device)



model.eval()

@torch.no_grad()
def extract(folder, bs=64):
    """Return 128-d features for every image in folder, shape [N, 128]."""
    loader = DataLoader(ImageFiles(folder), batch_size=bs, num_workers=4)
    feats = [model.extract_features(x.to(device)).cpu() for x in loader]
    return torch.cat(feats, dim=0)


def FID(f1 ,f2, standardize=True):

    f1 = f1.detach().cpu().double().numpy()
    f2 = f2.detach().cpu().double().numpy()

    if standardize:
        mean, std = f2.mean(0), f2.std(0) + 1e-8
        f1 = (f1 - mean) / std
        f2 = (f2 - mean) / std

    mu1 , mu2 = f1.mean(0) , f2.mean(0)
    s1 , s2 = np.cov(f1 , rowvar=False) , np.cov(f2 , rowvar=False)
    cov_sqrt = sqrtm(s1 @ s2)

    if np.iscomplexobj(cov_sqrt):
        cov_sqrt = cov_sqrt.real

    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cov_sqrt))


if __name__ == "__main__":
    gen_features = extract("generated_samples")

    real_dataset = datasets.MNIST(
        root='data',
        train=False,
        transform=tfm
    )
    real_loader = DataLoader(
        real_dataset,
        batch_size=64,
        shuffle=False
    )

    real_features = []

    with torch.no_grad():
        for images, _ in real_loader:
            images = images.to(device)

            features = model.extract_features(images)

            real_features.append(features.cpu())

    real_features = torch.cat(real_features, dim=0)


    print(FID(gen_features , real_features))
