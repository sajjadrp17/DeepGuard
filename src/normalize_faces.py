import torch
from torchvision import transforms
from PIL import Image
import os

# Input folder
input_folder = "results/resized_faces"

# Select one image for testing
images = os.listdir(input_folder)

if not images:
    print("No images found!")
    exit()

image_path = os.path.join(input_folder, images[0])

# Open image
image = Image.open(image_path).convert("RGB")

# Define normalization
transform = transforms.Compose([
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Apply transformations
image_tensor = transform(image)

# Display information
print("Image:", images[0])
print("Tensor Shape:", image_tensor.shape)
print("Minimum Value:", image_tensor.min().item())
print("Maximum Value:", image_tensor.max().item())

print("Image normalization completed!")