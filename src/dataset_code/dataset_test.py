import json
import os.path
from glob import glob
from pathlib import Path

import pandas as pd
from torchvision.datasets import ImageNet


def download_dataset():
    root_path = Path(__file__).resolve(strict=True).parent.parent.parent
    save_dataset_path = os.path.join(
        root_path,
        Path("data/dataset")
    )
    ImageNet(root=save_dataset_path, download=True)  # RuntimeError: The archive ILSVRC2012_devkit_t12.tar.gz is not present in the root directory or is corrupted.
    # You can download dataset from kaggle
    # https://www.kaggle.com/datasets/liusha249/imagenet10/data


def imagenet_create_csvs():
    root_path = Path(__file__).resolve(strict=True).parent.parent.parent
    dataset_path = os.path.join(
        root_path,
        Path("data/dataset/imagenet-10")
    )
    classes_names_path = os.path.join(root_path, Path("data/dataset/imagenet-10/classes.json"))
    with open(classes_names_path, "r") as file:
        classes = json.load(file)
    images_paths = glob(dataset_path + "/*/*")

    df = pd.DataFrame(columns=["image_path", "label"])
    for image_path in images_paths:
        new_row = {
            "image_path": image_path,
            "label": classes[Path(image_path).parent.name]
        }
        df = df._append(new_row, ignore_index=True)
    df_train = pd.DataFrame(columns=["image_path", "label"])
    df_val = pd.DataFrame(columns=["image_path", "label"])
    df_test = pd.DataFrame(columns=["image_path", "label"])
    for label in df["label"].unique():
        df_temp = df[df["label"] == label]
        df_temp_train = df_temp.sample(n=600)
        df_temp_2 = df_temp.loc[~df_temp.index.isin(df_temp_train.index)]
        df_temp_val = df_temp_2.sample(n=200)
        df_temp_test = df_temp_2.loc[~df_temp_2.index.isin(df_temp_val.index)]
        df_train = pd.concat([df_train, df_temp_train], ignore_index=True)
        df_val = pd.concat([df_val, df_temp_val], ignore_index=True)
        df_test = pd.concat([df_test, df_temp_test], ignore_index=True)

    df_train = df_train.sample(frac=1).reset_index(drop=True)
    df_val = df_val.sample(frac=1).reset_index(drop=True)
    df_test = df_test.sample(frac=1).reset_index(drop=True)

    train_paths_file_path = os.path.join(root_path, Path("data/dataset/imagenet-10/train_paths.csv"))
    val_paths_file_path = os.path.join(root_path, Path("data/dataset/imagenet-10/val_paths.csv"))
    test_paths_file_path = os.path.join(root_path, Path("data/dataset/imagenet-10/test_paths.csv"))
    df_train.to_csv(train_paths_file_path)
    df_val.to_csv(val_paths_file_path)
    df_test.to_csv(test_paths_file_path)

    return train_paths_file_path, val_paths_file_path, test_paths_file_path


if __name__ == "__main__":
    imagenet_create_csvs()
    