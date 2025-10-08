import os.path
import random
import shutil
from collections import Counter
from glob import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import (DataLoader, Dataset, WeightedRandomSampler,
                              random_split)
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet


class ImageDataset(Dataset):
    def __init__(
            self,
            image_dataframe_path: str | Path,
            transform_train: transforms.Compose | None = None,
            transform_test: transforms.Compose | None = None
    ):
        self.image_dataframe = pd.read_csv(image_dataframe_path)
        self.transforms_train = transform_train
        self.transforms_test = transform_test
        assert transform_train is None or transform_test is None
        self.target_idx = {class_name: i for i, class_name in enumerate(sorted(self.image_dataframe["label"].unique()))}

    def __len__(self):
        return len(self.image_dataframe)

    def __getitem__(self, item):
        filename_path = self.image_dataframe["image_path"][item]

        # img = cv2.imread(filename_path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
        img = Image.open(filename_path).convert('RGB')
        img = np.array(img)
        img = img[:, :, ::-1].copy()

        h, w, c = img.shape
        assert c == 3, f"Wrong number of channels: {c}"

        if img is None:
            print(filename_path)
            exit(1)
        target_label = self.image_dataframe["label"][item]
        target = self.target_idx[target_label]

        if img is None:
            print(filename_path)

        if self.transforms_train:
            img = self.transforms_train(img)

        elif self.transforms_test:
            img = self.transforms_test(img)

        if target is None:
            return img

        return img, target

    def get_target_names(self):
        return self.target_idx


class BalancedDataLoader:
    def __init__(
            self,
            dataset: ImageDataset,
            batch_size: int
    ):
        self.dataset = dataset
        self.batch_size = batch_size

        # Кэшируем метки
        self.labels = self._extract_labels()
        self.sampler = self._create_sampler()
        self.dataloader = self._create_dataloader()

    def _extract_labels(self):
        labels = list()
        for i in range(len(self.dataset)):
            if hasattr(self.dataset, 'targets'):  # For standard torchvision dataset
                labels.append(self.dataset.targets[i])
            else:
                _, label = self.dataset[i]
                labels.append(label)
        return np.array(labels)

    def _create_sampler(self):
        class_counts = Counter(self.labels)
        class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
        sample_weights = [class_weights[label] for label in self.labels]

        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

    def _create_dataloader(self):
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            sampler=self.sampler
        )

    def __iter__(self):
        return iter(self.dataloader)

    def __len__(self):
        return len(self.dataloader)
