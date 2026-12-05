import cv2
import os

# Step 1: Define input and output folders
input_folder = "results/frames_51"
output_folder = "results/detected_faces"

os.makedirs(output_folder, exist_ok=True)

# Step 2: Load Haar Cascade face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Step 3: Process each extracted frame
for filename in os.listdir(input_folder):

    if filename.endswith(".jpg"):

        image_path = os.path.join(input_folder, filename)

        image = cv2.imread(image_path)

        # Step 4: Convert image to grayscale
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Step 5: Detect faces
        faces = face_detector.detectMultiScale(
            gray_image,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )

        print(filename, "- Faces detected:", len(faces))

        # Step 6: Draw rectangles around faces
        for (x, y, w, h) in faces:

            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        # Step 7: Save processed image
        output_path = os.path.join(output_folder, filename)

        cv2.imwrite(output_path, image)

print("Face detection completed!")