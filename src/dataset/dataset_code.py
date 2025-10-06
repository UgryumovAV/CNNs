import os.path
import random
import shutil
from glob import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, random_split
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
