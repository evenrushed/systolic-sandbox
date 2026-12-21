"""Train a 784 -> 64 -> 10 MLP on MNIST and save the float weights."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from qmodel import DATA_DIR, FLOAT_WEIGHTS

EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
HIDDEN = 64


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x.flatten(1)))
        return self.fc2(x)


def evaluate(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            correct += (model(images).argmax(dim=1) == labels).sum().item()
    return correct / len(loader.dataset)


def main():
    torch.manual_seed(0)
    to_tensor = transforms.ToTensor()
    train_set = datasets.MNIST(DATA_DIR, train=True, download=True, transform=to_tensor)
    test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=to_tensor)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000)

    model = MLP()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            loss = loss_fn(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        acc = evaluate(model, test_loader)
        print(f"epoch {epoch + 1}/{EPOCHS}: train loss {total_loss / len(train_set):.4f}, "
              f"test accuracy {acc:.2%}")

    np.savez(
        FLOAT_WEIGHTS,
        w1=model.fc1.weight.detach().numpy(), b1=model.fc1.bias.detach().numpy(),
        w2=model.fc2.weight.detach().numpy(), b2=model.fc2.bias.detach().numpy(),
    )
    print(f"saved {FLOAT_WEIGHTS}")


if __name__ == "__main__":
    main()
