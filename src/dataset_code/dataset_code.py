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


def get_dataset(
        dataset_path: str | Path | None = None,
        show_dataset_flag: bool = True,
        downloading_dataset_flag: bool = False
) -> str:
    root_path = Path(__file__).resolve(strict=True).parent.parent.parent

    if dataset_path is None:
        dataset_path = os.path.join(
            root_path,
            Path("data/dataset")
        )
    else:
        if not os.path.isabs(dataset_path):
            dataset_path = os.path.join(
                root_path,
                Path(dataset_path)
            )

    Path(dataset_path).mkdir(parents=True, exist_ok=True)

    if downloading_dataset_flag:
        shutil.rmtree(dataset_path)
        print("Downloading dataset...")
        OxfordIIITPet(root=dataset_path, download=True)
        print("Downloading done.")

    dataset_path = os.path.join(
        dataset_path,
        Path(glob(dataset_path + "/*")[0])
    )
    if show_dataset_flag:
        show_dataset(dataset_path=dataset_path)
    return dataset_path


def show_dataset(
        dataset_path: str | Path,
        number_of_examples: int = 16,
        num_of_columns: int = 4,
        show_shape: tuple[int, int] = (250, 250),
        save_paths_list: bool = True
) -> None:
    print(f"Dataset path: {dataset_path}")
    images_paths = glob(
        os.path.join(dataset_path, Path("images")) + "/*"
    )
    images_paths_names = [
        Path(image_path).name.split(Path(image_path).suffix)[0] for image_path in images_paths
    ]
    print(f"Total number of images: {len(images_paths)}")
    with open(os.path.join(dataset_path, Path("annotations/trainval.txt")), "r") as file:
        train_val_names = file.read().split("\n")
    while "" in train_val_names:
        train_val_names.pop(train_val_names.index(""))
    train_val_names = [name.split(" ")[0] for name in train_val_names]
    print(f"Dataset train+validation length: {len(train_val_names)}")
    with open(os.path.join(dataset_path, Path("annotations/test.txt")), "r") as file:
        test_names = file.read().split("\n")
    while "" in test_names:
        test_names.pop(test_names.index(""))
    test_names = [name.split(" ")[0] for name in test_names]
    print(f"Dataset test length: {len(test_names)}")
    total_names = [name for name in train_val_names + test_names]
    total_classes = ["".join(name.split("_")[:-1]) for name in total_names]
    print(f"Number of classes: {len(set(total_classes))}")
    print("Class names:")
    for name in sorted(set(total_classes)):
        print("\t" + name)

    if save_paths_list:
        train_val_paths = list()
        test_paths = list()
        passed_names = list()
        for i in range(len(images_paths_names)):
            name = images_paths_names[i]
            if name in passed_names:
                print(f"Duplicate name: {name}")
            passed_names.append(name)
            if name in test_names:
                if Path(images_paths[i]).suffix in [".png", ".jpg", ".jpeg"]:
                    test_paths.append(images_paths[i])
                else:
                    print(f"Wrong format: {images_paths[i]}")
                continue
            elif name in train_val_names:
                if Path(images_paths[i]).suffix in [".png", ".jpg", ".jpeg"]:
                    train_val_paths.append(images_paths[i])
                else:
                    print(f"Wrong format: {images_paths[i]}")
                continue
        with open(os.path.join(dataset_path, Path("trainval_paths.txt")), "w") as file:
            file.write("\n".join(train_val_paths))
        with open(os.path.join(dataset_path, Path("test_paths.txt")), "w") as file:
            file.write("\n".join(test_paths))
        with open(os.path.join(dataset_path, Path("classes.txt")), "w") as file:
            file.write("\n".join(total_classes))
        print("Paths files saved.")

    show_images_paths_list = list()
    passed_numbers = list()
    random_sample = random.sample(range(0, len(images_paths_names)), number_of_examples)
    for number in random_sample:
        new_number_flag = True
        while True:
            if not new_number_flag:
                while True:
                    number = random.randint(0, len(images_paths_names) - 1)
                    if number not in random_sample + passed_numbers:
                        break
            passed_numbers.append(number)
            new_number_flag = False
            sample_image_name = images_paths_names[number]
            if sample_image_name in total_names:
                show_images_paths_list.append(images_paths[number])
                break

    images_list = list()
    for i in range(len(show_images_paths_list)):
        image = cv2.imread(
                    show_images_paths_list[i],
                    cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR
                )
        cv2.putText(
            image,
            str("".join(Path(show_images_paths_list[i]).name.split("_")[:-1])),
            (5, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (240, 10, 240),
            2,
            2
        )
        images_list.append(
            cv2.resize(image, show_shape)
        )

    if number_of_examples > 0:
        if len(images_list) <= num_of_columns:
            image = np.hstack(([picture for picture in images_list]))
        else:
            images_rows_list = list()
            for i in range(len(images_list) // num_of_columns):
                images_rows_list.append(
                    np.hstack(([picture for picture in images_list[i * num_of_columns:(i + 1) * num_of_columns]]))
                )
            if len(images_list) % num_of_columns != 0:
                last_stack = np.hstack(
                    ([picture for picture in images_list[(len(images_list) // num_of_columns) * num_of_columns:]])
                )
                for _ in range(num_of_columns - (len(images_list) % num_of_columns)):
                    last_stack = np.hstack(
                        (last_stack, np.zeros((show_shape[0], show_shape[1], 3), dtype=np.uint8))
                    )
                images_rows_list.append(last_stack)
            image = np.vstack(([row for row in images_rows_list]))
        print(f"Show {number_of_examples} examples, for quit press 'q'.")
        cv2.imshow("sample_images", image)
        if cv2.waitKey(0) == ord("q"):
            cv2.destroyAllWindows()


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


if __name__ == "__main__":
    dataset_path_new = get_dataset(show_dataset_flag=True)
    train_validation_set = ImageDataset(
        image_dataframe_path=os.path.join(
            dataset_path_new,
            Path("trainval_paths.txt")
        ),
        classes_names_path=os.path.join(
            dataset_path_new,
            Path("classes.txt")
        )
    )
    train_ratio = 0.8
    val_ratio = 1 - train_ratio
    total_size = len(train_validation_set)
    train_size = int(train_ratio * total_size)
    val_size = total_size - train_size
    train_dataset, val_dataset = random_split(
        train_validation_set,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # Optional: for reproducibility
    )
    test_set = ImageDataset(
        image_dataframe_path=os.path.join(
            dataset_path_new,
            Path("test_paths.txt")
        ),
        classes_names_path=os.path.join(
            dataset_path_new,
            Path("classes.txt")
        )
    )
    print(len(train_validation_set))
    print(len(train_dataset) + len(val_dataset))
    print(len(train_dataset))
    print(len(val_dataset))
    print(len(test_set))
