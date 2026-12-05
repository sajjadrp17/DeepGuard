import csv
import shutil
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = Path(__file__).resolve().parent.parent

METADATA_FILE = BASE_DIR / "dataset" / "extracted_frames" / "metadata.csv"
OUTPUT_DIR = BASE_DIR / "dataset" / "faceforensics_split"

# Do not overwrite an existing split.
if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"{OUTPUT_DIR} already contains files. "
        "Rename or back up that folder before creating a new split."
    )

# Read metadata
with open(METADATA_FILE, "r", newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise ValueError("No images found in metadata.csv")

# Check required information
for row in rows:
    if not row["source_pair"] or not row["image_path"]:
        raise ValueError("Missing source_pair or image_path in metadata.")

# Split by source pair, not individual images
groups = [row["source_pair"] for row in rows]
indices = list(range(len(rows)))

# 70% training, 30% temporary
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=42
)

train_idx, temp_idx = next(
    splitter.split(indices, groups=groups)
)

# Divide temporary data into validation and testing
temp_groups = [groups[i] for i in temp_idx]

splitter2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_relative, test_relative = next(
    splitter2.split(temp_idx, groups=temp_groups)
)

val_idx = [temp_idx[i] for i in val_relative]
test_idx = [temp_idx[i] for i in test_relative]

splits = {
    "train": train_idx,
    "validation": val_idx,
    "test": test_idx
}

# Copy images into their respective folders
for split_name, selected_indices in splits.items():

    for index in selected_indices:

        row = rows[index]

        label = row["label"].lower()

        source = BASE_DIR / row["image_path"]

        if not source.exists():
            raise FileNotFoundError(f"Image not found: {source}")

        destination_folder = OUTPUT_DIR / split_name / label
        destination_folder.mkdir(parents=True, exist_ok=True)

        shutil.copy2(source, destination_folder / source.name)

# Display results
print("\n========== DATASET SPLIT COMPLETE ==========")

for split_name, selected_indices in splits.items():

    selected_rows = [rows[i] for i in selected_indices]

    unique_groups = len({
        row["source_pair"] for row in selected_rows
    })

    real_count = sum(
        row["label"].lower() == "real"
        for row in selected_rows
    )

    fake_count = sum(
        row["label"].lower() == "fake"
        for row in selected_rows
    )

    print(f"\n{split_name.upper()}")
    print("Source pairs:", unique_groups)
    print("Real images:", real_count)
    print("Fake images:", fake_count)
    print("Total images:", len(selected_rows))

print("\nOutput folder:", OUTPUT_DIR)