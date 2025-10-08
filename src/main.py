from src.dataset.dataset_test import imagenet_create_csvs
from src.train.train_code import (train_alexnet, train_efficientnet,
                                  train_lenet, train_resnet50)
import argparse


def main(
        model_name: str,
        epochs: int
):
    train_csv_path, val_csv_path, test_csv_path = imagenet_create_csvs()
    if model_name == "all":
        train_lenet(train_csv_path, val_csv_path, test_csv_path, epochs)
        train_alexnet(train_csv_path, val_csv_path, test_csv_path, epochs)
        train_resnet50(train_csv_path, val_csv_path, test_csv_path, epochs)
        train_efficientnet(train_csv_path, val_csv_path, test_csv_path, epochs)
    elif model_name == "lenet":
        train_lenet(train_csv_path, val_csv_path, test_csv_path, epochs)
    elif model_name == "alexnet":
        train_alexnet(train_csv_path, val_csv_path, test_csv_path, epochs)
    elif model_name == "resnet":
        train_resnet50(train_csv_path, val_csv_path, test_csv_path, epochs)
    elif model_name == "efficientnet":
        train_efficientnet(train_csv_path, val_csv_path, test_csv_path, epochs)
    else:
        raise ValueError(f"Wrong model name value: {model_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "lenet", "alexnet", "resnet", "efficientnet"],
        help="This allows you to explore all the models or one of the models presented."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="This parameter allows you to set the number of training epochs."
    )

    args = parser.parse_args()

    main(
        model_name=args.model.lower(),
        epochs=args.epochs
    )
