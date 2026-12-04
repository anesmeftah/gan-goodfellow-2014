import torch
import torch.nn as nn
from models.discriminator import Discriminator
from models.generator import Generator
from torchvision import datasets
from torchvision.transforms import v2
from torch.utils.data import DataLoader

LATENT_DIM = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.0002

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# charge training and test data

training_data = datasets.MNIST(
    root='data',
    train=True,
    download=True,
    transform=v2.Compose([
        v2.ToImage() , v2.ToDtype(torch.float32 , scale=True),
        v2.Normalize(mean=[0.5] , std=[0.5]),
        v2.Lambda(torch.flatten),
        
        ])
)

test_data = datasets.MNIST(
    root='data',
    train=False,
    download=True,
    transform=v2.Compose([v2.ToImage() , v2.ToDtype(torch.float32 , scale=True),
                          v2.Normalize(mean=[0.5] , std=[0.5]),
                          v2.Lambda(torch.flatten)
                          ])
)

train_dataloader = DataLoader(training_data , batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_data , batch_size=64 , shuffle=False)

#  INIT models and move to gpu

discriminator = Discriminator(LATENT_DIM)
generator = Generator()
generator.to(device)
discriminator.to(device)

z = torch.randn(64, LATENT_DIM)
fake_images = generator(z)

predictions = discriminator(fake_images)

criterion = nn.BCELoss()

optimizer_D = torch.optim.Adam(
    discriminator.parameters(),
    lr = LEARNING_RATE
)

optimizer_G = torch.optim.Adam(
    generator.parameters(),
    lr = LEARNING_RATE
)
