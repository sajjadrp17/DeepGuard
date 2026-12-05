import torch
import torch.nn as nn
from torchvision import models

# Select GPU or CPU
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# Load pretrained EfficientNet-B0
model = models.efficientnet_b0(
    weights=models.EfficientNet_B0_Weights.DEFAULT
)

# Get input features
input_features = model.classifier[1].in_features

# Replace final layer with two output classes
model.classifier[1] = nn.Linear(input_features, 2)

# Move model to GPU or CPU
model = model.to(device)

print("\nDeepGuard Model Ready!")
print("Architecture: EfficientNet-B0")
print("Input Features:", input_features)
print("Output Classes: 2")
print("Device:", next(model.parameters()).device)