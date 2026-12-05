import cv2
import os

# Input and output folders
input_folder = "results/cropped_faces"
output_folder = "results/resized_faces"

os.makedirs(output_folder, exist_ok=True)

# Target dimensions
target_size = (224, 224)

# Process images
for filename in os.listdir(input_folder):

    if filename.lower().endswith((".jpg", ".jpeg", ".png")):

        image_path = os.path.join(input_folder, filename)

        image = cv2.imread(image_path)

        if image is None:
            continue

        # Resize image
        resized_image = cv2.resize(image, target_size)

        # Save resized image
        output_path = os.path.join(output_folder, filename)

        cv2.imwrite(output_path, resized_image)

        print("Resized:", filename)

print("All images resized successfully!")