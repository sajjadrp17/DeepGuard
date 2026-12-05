import cv2
import os

# Input folder containing original frames
input_folder = "results/frames_51"

# Output folder for cropped faces
output_folder = "results/cropped_faces"

os.makedirs(output_folder, exist_ok=True)

# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Process every image
for filename in os.listdir(input_folder):

    if filename.lower().endswith(".jpg"):

        image_path = os.path.join(input_folder, filename)

        image = cv2.imread(image_path)

        if image is None:
            continue

        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )

        face_count = 0

        # Crop each detected face
        for (x, y, w, h) in faces:

            face = image[y:y+h, x:x+w]

            face_filename = f"{filename[:-4]}_face_{face_count}.jpg"

            face_path = os.path.join(
                output_folder,
                face_filename
            )

            cv2.imwrite(face_path, face)

            face_count += 1

        print(filename, "- Cropped faces:", face_count)

print("Face cropping completed!")