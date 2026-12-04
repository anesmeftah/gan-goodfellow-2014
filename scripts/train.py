import torch
import torch.nn as nn
from models.generator import Generator
from models.discriminator import Discriminator
from torchvision.transforms import v2
from torchvision import datasets
from torch.utils.data import DataLoader

from torchvision.utils import save_image
import os

os.makedirs("generated", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    transform=v2.Compose([v2.ToImage() , v2.ToDtype(torch.float32 , scale=True)
                          , v2.Normalize(mean=[0.5] , std=[0.5]),
                          v2.Lambda(torch.flatten),])
)

train_dataloader = DataLoader(training_data , batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_data , batch_size=64 , shuffle=False)





generator = Generator(latent_dim=100)
discriminator = Discriminator()

generator.to(device)
discriminator.to(device)


criterion = nn.BCELoss()

optimizer_D = torch.optim.Adam(
    discriminator.parameters(),
    lr = 0.0002
)

optimizer_G = torch.optim.Adam(
    generator.parameters(),
    lr = 0.0002
)


def train_one_epoch(epoch_index , batch_size = 64):
    running_loss = 0.
    last_loss = 0.

    for real_images, _ in train_dataloader:
        real_images = real_images.to(device)

        optimizer_D.zero_grad()

        real_labels = torch.ones(real_images.size(0), 1 , device=device)


        output_real = discriminator(real_images)
        loss_real = criterion(output_real, real_labels)


        z = torch.randn(real_images.size(0), 100 , device=device)

        fake_images = generator(z).detach()

        fake_labels = torch.zeros(fake_images.size(0), 1 , device=device)

        output_fake = discriminator(fake_images)
        loss_fake = criterion(output_fake, fake_labels)


        loss_D = loss_real + loss_fake

        loss_D.backward()
        optimizer_D.step()

        z = torch.randn(real_images.size(0), 100 , device=device)
        optimizer_G.zero_grad()

        fake_images = generator(z)
        fake_images = fake_images
        output = discriminator(fake_images)

        real_labels = torch.ones(real_images.size(0),1 , device=device)
        loss_G = criterion(output, real_labels)

        

        loss_G.backward()

        optimizer_G.step()

        running_loss += loss_D.item() + loss_G.item()

    
    last_loss = running_loss / len(train_dataloader)
    return last_loss




num_epochs = 100
fixed_noise = torch.randn(64, 100, device=device)


for epoch in range(num_epochs):
    loss = train_one_epoch(epoch)
    print(f"Epoch {epoch+1}/{num_epochs} | Loss: {loss:.4f}")

    generator.eval()

    with torch.no_grad():
        fake_images = generator(fixed_noise)

        fake_images = fake_images.view(-1, 1, 28, 28)
        fake_images = (fake_images + 1) / 2

        save_image(
            fake_images,
            f"generated/epoch_{epoch:03d}.png",
            nrow=8
        )


    generator.train()

torch.save(generator.state_dict(), "models/generator_weights.pth")




    