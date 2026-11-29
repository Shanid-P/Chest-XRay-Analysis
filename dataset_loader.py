from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from orientation import IMG_SIZE, OrientationCorrector


class ChestXrayDataset(Dataset):
    """
    Pipeline per image:
        load -> grayscale -> resize(224x224) -> [rotate to upright] -> tensor in [0,1]

    orient_weights : path to orientation_model.pth. If None, no rotation is
                     applied (your original pipeline).
    min_angle      : deviations smaller than this (degrees) are left untouched.
    cache          : keep processed images in RAM (uint8) after the first load.
    augment        : TRAINING SET ONLY. Small random rotation (+-7 deg), shift,
                     zoom and brightness/contrast changes. No horizontal flip
                     (the heart is on the left, flipping would be unrealistic).
    """

    def __init__(self, root_dir, orient_weights=None, min_angle=45.0, cache=True, augment=False):
        self.root_dir = Path(root_dir)
        self.min_angle = min_angle
        self.cache = {} if cache else None
        self.augment = transforms.Compose([
            transforms.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.93, 1.07)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]) if augment else None
        self.corrector = OrientationCorrector(orient_weights) if orient_weights else None

        self.samples = []
        self.class_to_idx = {"covid": 0, "normal": 1, "pneumonia": 2}
        for class_name, label in self.class_to_idx.items():
            for file in (self.root_dir / class_name).glob("*"):
                self.samples.append((file, label))

    def __len__(self):
        return len(self.samples)

    def _load(self, image_path):
        image = Image.open(image_path).convert("L")
        image = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        if self.corrector is not None:
            image, _ = self.corrector.correct(image, self.min_angle)
        return np.asarray(image, dtype=np.uint8)

    def __getitem__(self, index):
        image_path, label = self.samples[index]

        if self.cache is not None and index in self.cache:
            arr = self.cache[index]
        else:
            arr = self._load(image_path)
            if self.cache is not None:
                self.cache[index] = arr

        tensor = torch.from_numpy(arr).float().div(255.0).unsqueeze(0)   # (1, H, W)
        if self.augment is not None:
            tensor = self.augment(tensor)
        return tensor, label, str(image_path)


if __name__ == "__main__":
    from model import ChestXrayDenseNet

    dataset = ChestXrayDataset("./dataset/atrain", orient_weights="orientation_model.pth")
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    images, labels, paths = next(iter(loader))
    print(images.shape, ChestXrayDenseNet(pretrained=False)(images).shape)
