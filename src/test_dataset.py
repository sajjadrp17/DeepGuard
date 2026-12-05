from dataset import DeepGuardDataset

# Load training dataset
train_dataset = DeepGuardDataset("dataset/split/train")

# Display dataset information
print("DeepGuard Dataset Test")
print("-----------------------")

print("Total images:", len(train_dataset))

# Load one image
image, label = train_dataset[0]

print("Image tensor shape:", image.shape)
print("Image label:", label)

# Display label meaning
if label == 0:
    print("Category: REAL")
else:
    print("Category: FAKE")

print("Dataset loaded successfully!")