import torch.nn as nn


class Generator(nn.Module):
    def __init__(self , latent_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(latent_dim , 256),
            nn.ReLU(),
            nn.Linear(256,512),
            nn.ReLU(),
            nn.Linear(512,784),
            nn.Tanh()
        )
    def forward(self , x):
        return self.layers(x)
