import cv2
import os

# Step 1: Define video path
video_path = "uploads/51.mp4"

# Step 2: Create output folder
output_folder = "results/frames_51"
os.makedirs(output_folder, exist_ok=True)

# Step 3: Open video
video = cv2.VideoCapture(video_path)

if not video.isOpened():
    print("Error: Could not open video!")
    exit()

# Step 4: Get video information
fps = video.get(cv2.CAP_PROP_FPS)
total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

print("Video FPS:", fps)
print("Total Frames:", total_frames)

# Step 5: Extract one frame per second
frame_interval = max(1, round(fps))
frame_count = 0
saved_count = 0

while True:

    success, frame = video.read()

    if not success:
        break

    if frame_count % frame_interval == 0:

        frame_name = f"frame_{saved_count:03d}.jpg"
        frame_path = os.path.join(output_folder, frame_name)

        cv2.imwrite(frame_path, frame)

        saved_count += 1

    frame_count += 1

# Step 6: Release video
video.release()

print("Frame extraction completed!")
print("Total extracted frames:", saved_count)
print("Saved inside:", output_folder)