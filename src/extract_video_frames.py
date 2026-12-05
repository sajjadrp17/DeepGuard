import cv2
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset" / "faceforensics"
OUTPUT_DIR = BASE_DIR / "dataset" / "extracted_frames"

FRAMES_PER_VIDEO = 5
IMAGE_SIZE = (224, 224)

CATEGORIES = {
    "original_sequences/youtube": "Real",
    "manipulated_sequences/Deepfakes": "Fake",
    "manipulated_sequences/Face2Face": "Fake",
    "manipulated_sequences/FaceSwap": "Fake",
    "manipulated_sequences/NeuralTextures": "Fake",
}

CASCADE_PATH = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(CASCADE_PATH)

if face_detector.empty():
    raise RuntimeError("Face detector could not be loaded.")


def build_source_pair_mapping():

    mapping = {}

    deepfake_folder = (
        DATASET_DIR
        / "manipulated_sequences"
        / "Deepfakes"
        / "c23"
        / "videos"
    )

    for video in deepfake_folder.glob("*.mp4"):

        parts = video.stem.split("_")

        if len(parts) != 2:
            continue

        pair_id = "_".join(sorted(parts))

        for source_id in parts:

            if source_id in mapping and mapping[source_id] != pair_id:
                raise ValueError(
                    f"Source {source_id} belongs to multiple pairs."
                )

            mapping[source_id] = pair_id

    return mapping


def get_source_pair(video_path, category, mapping):

    if category == "original_sequences/youtube":
        return mapping.get(video_path.stem)

    parts = video_path.stem.split("_")

    return "_".join(sorted(parts))


def extract_frames(video_path, output_folder, category):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Cannot open: {video_path.name}")
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return []

    positions = [
        int((i + 1) * total_frames / (FRAMES_PER_VIDEO + 1))
        for i in range(FRAMES_PER_VIDEO)
    ]

    saved_images = []

    for index, position in enumerate(positions):

        cap.set(cv2.CAP_PROP_POS_FRAMES, position)

        success, frame = cap.read()

        if not success:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        if len(faces) == 0:
            continue

        x, y, w, h = max(
            faces,
            key=lambda face: face[2] * face[3]
        )

        face = frame[y:y+h, x:x+w]

        face = cv2.resize(face, IMAGE_SIZE)

        filename = (
            f"{category}_{video_path.stem}_frame_{index}.jpg"
        )

        output_path = output_folder / filename

        success = cv2.imwrite(str(output_path), face)

        if success:
            saved_images.append(output_path)

    cap.release()

    return saved_images


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    mapping = build_source_pair_mapping()

    print("Source pair mapping created:", len(mapping), "videos")

    metadata_path = OUTPUT_DIR / "metadata.csv"

    total_videos = 0
    total_frames = 0

    with open(
        metadata_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csvfile:

        writer = csv.writer(csvfile)

        writer.writerow([
            "image_path",
            "label",
            "category",
            "video_name",
            "source_pair"
        ])

        for category_path, label in CATEGORIES.items():

            video_folder = (
                DATASET_DIR
                / category_path
                / "c23"
                / "videos"
            )

            if not video_folder.exists():
                print("Folder missing:", video_folder)
                continue

            category_name = category_path.split("/")[-1]

            print("\nProcessing:", category_name)

            output_folder = OUTPUT_DIR / label
            output_folder.mkdir(parents=True, exist_ok=True)

            for video_path in sorted(video_folder.glob("*.mp4")):

                source_pair = get_source_pair(
                    video_path,
                    category_path,
                    mapping
                )

                if source_pair is None:
                    print("Skipping unknown source:", video_path.name)
                    continue

                images = extract_frames(
                    video_path,
                    output_folder,
                    category_name
                )

                for image_path in images:

                    writer.writerow([
                        str(image_path.relative_to(BASE_DIR)),
                        label,
                        category_name,
                        video_path.name,
                        source_pair
                    ])

                total_videos += 1
                total_frames += len(images)

                print(
                    f"{video_path.name}: "
                    f"{len(images)} frames"
                )

    print("\n========== EXTRACTION COMPLETE ==========")
    print("Videos processed:", total_videos)
    print("Frames extracted:", total_frames)
    print("Metadata:", metadata_path)


if __name__ == "__main__":
    main()