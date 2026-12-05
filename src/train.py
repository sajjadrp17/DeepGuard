import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from dataset import DeepGuardDataset

import os

# 1. Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 2. Load FaceForensics++ datasets
train_dataset = DeepGuardDataset(
    "dataset/faceforensics_split/train",
    augment=True
)

val_dataset = DeepGuardDataset(
    "dataset/faceforensics_split/validation"
)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

# 3. Calculate class weights
labels = torch.tensor(train_dataset.labels)

class_counts = torch.bincount(labels)

class_weights = len(labels) / (
    len(class_counts) * class_counts.float()
)

class_weights = class_weights.to(device)

print("Class counts:", class_counts.tolist())
print("Class weights:", class_weights.tolist())

# 4. Load EfficientNet-B0
model = models.efficientnet_b0(
    weights=models.EfficientNet_B0_Weights.DEFAULT
)

# Fine-tune the complete model
input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(input_features, 2)

model = model.to(device)

# 5. Loss and optimizer
criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001
)

# 6. Training configuration
EPOCHS = 10

os.makedirs("models", exist_ok=True)

best_accuracy = 0.0

# 7. Training loop
for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        predicted = torch.argmax(outputs, dim=1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_accuracy = 100 * correct / total
    train_loss = running_loss / len(train_loader)

    # 8. Validation
    model.eval()

    val_correct = 0
    val_total = 0
    val_loss = 0.0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predicted = torch.argmax(outputs, dim=1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    validation_accuracy = 100 * val_correct / val_total
    validation_loss = val_loss / len(val_loader)

    # 9. Display results
    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {validation_loss:.4f}")
    print(f"Validation Accuracy: {validation_accuracy:.2f}%")

    # 10. Save best model
    if validation_accuracy > best_accuracy:

        best_accuracy = validation_accuracy

        torch.save(
            model.state_dict(),
            "models/faceforensics_best_model.pth"
        )

        print("Best FaceForensics++ model saved!")

print("\nTraining completed!")
print("Best Validation Accuracy:", best_accuracy)