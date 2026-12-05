import os
from PIL import Image

# Dataset folder locations
dataset_path = "dataset/raw"

categories = ["real", "fake"]

for category in categories:

    folder_path = os.path.join(dataset_path, category)

    total_images = 0
    valid_images = 0
    invalid_images = 0

    for filename in os.listdir(folder_path):

        image_path = os.path.join(folder_path, filename)

        if filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):

            total_images += 1

            try:
                with Image.open(image_path) as image:
                    image.verify()

                valid_images += 1

            except Exception:
                invalid_images += 1

    print(f"\nCategory: {category.upper()}")
    print("Total images:", total_images)
    print("Valid images:", valid_images)
    print("Invalid images:", invalid_images)

print("\nDataset verification completed!")