from src.dataset.dataset_test import imagenet_create_csvs
from src.train.train_code import (train_alexnet, train_efficientnet,
                                  train_lenet, train_resnet50)


def main():
    train_csv_path, val_csv_path, test_csv_path = imagenet_create_csvs()
    train_lenet(train_csv_path, val_csv_path, test_csv_path)
    train_alexnet(train_csv_path, val_csv_path, test_csv_path)
    train_resnet50(train_csv_path, val_csv_path, test_csv_path)
    train_efficientnet(train_csv_path, val_csv_path, test_csv_path)


if __name__ == "__main__":
    main()

