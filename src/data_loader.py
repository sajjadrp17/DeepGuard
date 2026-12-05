from torch.utils.data import DataLoader
from dataset import DeepGuardDataset

# Load training dataset
train_dataset = DeepGuardDataset("dataset/split/train")

# Load validation dataset
val_dataset = DeepGuardDataset("dataset/split/validation")

# Load testing dataset
test_dataset = DeepGuardDataset("dataset/split/test")

# Set batch size
BATCH_SIZE = 16

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("DeepGuard DataLoaders Created!")
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Testing images:", len(test_dataset))

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))
