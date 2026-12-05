import torch

from data_loader import train_loader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Get one batch of training images
images, labels = next(iter(train_loader))

# Move the batch to GPU
images = images.to(device)
labels = labels.to(device)

print("GPU Batch Test Successful!")
print("Device:", device)
print("Image batch shape:", images.shape)
print("Labels shape:", labels.shape)
print("GPU memory allocated:",
      round(torch.cuda.memory_allocated(0) / 1024**2, 2), "MB")