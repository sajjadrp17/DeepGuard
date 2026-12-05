import torch
import torch.nn as nn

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


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# Load validation dataset
val_dataset = DeepGuardDataset(
    "dataset/faceforensics_split/validation"
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False
)

print("Validation images:", len(val_dataset))


# Load model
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


# Collect fake probabilities
actual_labels = []
fake_probabilities = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        fake_probs = probabilities[:, 1]

        actual_labels.extend(labels.numpy())
        fake_probabilities.extend(fake_probs.cpu().numpy())


# Test different thresholds
thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

print("\n========== THRESHOLD ANALYSIS ==========")

print(
    f"{'Threshold':<12}"
    f"{'Accuracy':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1 Score':<12}"
)

results = []

for threshold in thresholds:

    predictions = [
        1 if probability >= threshold else 0
        for probability in fake_probabilities
    ]

    accuracy = accuracy_score(actual_labels, predictions)
    precision = precision_score(
        actual_labels, predictions, zero_division=0
    )
    recall = recall_score(
        actual_labels, predictions, zero_division=0
    )
    f1 = f1_score(
        actual_labels, predictions, zero_division=0
    )

    cm = confusion_matrix(
        actual_labels,
        predictions,
        labels=[0, 1]
    )

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positives": cm[0][1],
        "false_negatives": cm[1][0]
    })

    print(
        f"{threshold:<12.2f}"
        f"{accuracy * 100:<12.2f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{f1:<12.4f}"
    )

print("\n========== CONFUSION DETAILS ==========")

for result in results:

    print(
        f"Threshold {result['threshold']:.2f} | "
        f"False Positives: {result['false_positives']} | "
        f"False Negatives: {result['false_negatives']}"
    )

print("\nThreshold analysis completed!")