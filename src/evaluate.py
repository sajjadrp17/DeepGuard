import torch
import torch.nn as nn

from torchvision import models
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from dataset import DeepGuardDataset


# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# Load test dataset
test_dataset = DeepGuardDataset("dataset/split/test")

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)


# Load EfficientNet-B0
model = models.efficientnet_b0(weights=None)

input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(input_features, 2)


# Load trained weights
model.load_state_dict(torch.load("models/augmented_best_model.pth", map_location=device, weights_only=True))

model = model.to(device)
model.eval()


# Store predictions
actual_labels = []
predicted_labels = []


# Evaluate model
with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        _, predictions = torch.max(outputs, 1)

        actual_labels.extend(labels.numpy())
        predicted_labels.extend(predictions.cpu().numpy())


# Calculate metrics
accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

precision = precision_score(
    actual_labels,
    predicted_labels,
    zero_division=0
)

recall = recall_score(
    actual_labels,
    predicted_labels,
    zero_division=0
)

f1 = f1_score(
    actual_labels,
    predicted_labels,
    zero_division=0
)


# Display results
print("\nDEEPGUARD TEST RESULTS")
print("----------------------")

print("Test Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))


# Confusion Matrix
print("\nConfusion Matrix:")

cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=[0, 1]
)

print(cm)


# Classification report
print("\nClassification Report:")

print(
    classification_report(
        actual_labels,
        predicted_labels,
        labels=[0, 1],
        target_names=["Real", "Fake"],
        zero_division=0
    )
)

print("\nEvaluation completed!")