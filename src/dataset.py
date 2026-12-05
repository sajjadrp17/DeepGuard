
import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class DeepGuardDataset(Dataset):

    def __init__(self, root_dir, augment=False):

        self.root_dir = root_dir
        self.images = []
        self.labels = []

        # Transformations for training images
        if augment:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=5),
                transforms.ColorJitter(
                    brightness=0.1,
                    contrast=0.1
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

        # Transformations for validation and testing
        else:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

        categories = {
            "real": 0,
            "fake": 1
        }

        for category, label in categories.items():

            folder = os.path.join(root_dir, category)

            for filename in os.listdir(folder):

                if filename.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".webp")
                ):

                    image_path = os.path.join(folder, filename)

                    self.images.append(image_path)
                    self.labels.append(label)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_path = self.images[index]

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        label = self.labels[index]

        return image, label
