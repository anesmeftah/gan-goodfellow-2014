import torch 
import torch.nn as nn
from torchvision import datasets
from torchvision.transforms import v2
from torch.utils.data import DataLoader

# get available device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# define model architecture
class CNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1,64,kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2),
            nn.Conv2d(64,128,kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1152,128),

        )

        self.classifier = nn.Sequential(nn.ReLU(),nn.Linear(128, 10))

    def forward(self, x):
        x = self.features(x)
        logits = self.classifier(x)
        return logits

    def extract_features(self, x):
        x = self.features(x)
        return x


def train_one_epoch(model, dataloader, criterion, optimizer):
    running_loss = 0.

    model.train()
    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        predicts = model(images)
        loss = criterion(predicts, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(dataloader)


def main():
    # train a small cnn classifier on mnist
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5], std=[0.5])
    ])

    training_data = datasets.MNIST(root='data', train=True, transform=transform)
    test_data = datasets.MNIST(root='data', train=False, transform=transform)

    epochs = 100
    batch_size = 64

    train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    model = CNNClassifier()
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params=model.parameters(), lr=0.005)

    for epoch in range(epochs):
        loss = train_one_epoch(model, train_dataloader, criterion, optimizer)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {loss:.4f}")

    # Save parameters
    torch.save(model.state_dict(), "models/model_weights.pth")


if __name__ == "__main__":
    main()
