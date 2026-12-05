import torch
import torch.nn as nn

from pathlib import Path
from torchvision import models
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from dataset import DeepGuardDataset


# 1. Device configuration
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# 2. Load test dataset
test_dataset = DeepGuardDataset(
    "dataset/faceforensics_split/test"
)


# 3. Load trained model
model = models.efficientnet_b0(weights=None)

input_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(input_features, 2)

model.load_state_dict(
    torch.load(
        "models/faceforensics_best_model.pth",
        map_location=device,
        weights_only=True
    )
)

model = model.to(device)
model.eval()


# 4. Manipulation categories
categories = [
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures"
]


# 5. Select real images
real_images = [
    (path, label)
    for path, label in zip(
        test_dataset.images,
        test_dataset.labels
    )
    if label == 0
    and Path(path).name.startswith("youtube_")
]


print("\nReal images available:", len(real_images))


# 6. Evaluate each manipulation category
print("\n========== CATEGORY-WISE EVALUATION ==========")

for category in categories:

    fake_images = [
        (path, label)
        for path, label in zip(
            test_dataset.images,
            test_dataset.labels
        )
        if label == 1
        and Path(path).name.startswith(category + "_")
    ]

    if not fake_images or not real_images:
        print(f"\nInsufficient images for {category}")
        continue

    # Combine real and category-specific fake images
    selected_images = real_images + fake_images

    category_dataset = DeepGuardDataset(
        "dataset/faceforensics_split/test"
    )

    category_dataset.images = [
        item[0] for item in selected_images
    ]

    category_dataset.labels = [
        item[1] for item in selected_images
    ]

    loader = DataLoader(
        category_dataset,
        batch_size=16,
        shuffle=False
    )

    actual = []
    predicted = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            actual.extend(labels.numpy())
            predicted.extend(predictions.cpu().numpy())

    # Calculate metrics
    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual, predicted, zero_division=0
    )

    recall = recall_score(
        actual, predicted, zero_division=0
    )

    f1 = f1_score(
        actual, predicted, zero_division=0
    )

    cm = confusion_matrix(
        actual, predicted, labels=[0, 1]
    )

    print(f"\n{category}")
    print("--------------------------")
    print("Real images:", len(real_images))
    print("Fake images:", len(fake_images))
    print("Total images:", len(actual))

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("Confusion Matrix:")
    print(cm)


print("\nCategory evaluation completed!")