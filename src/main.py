import datetime
import os.path
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

from src.dataset_code import ImageDataset, get_dataset
from src.models.AlexNet import AlexNet
from src.models.EfficientNet import EfficientNet
from src.models.LeNet import LeNetRGB
from src.models.ResNet import resnet50
from src.dataset_code.dataset_test import imagenet_create_csvs


def train_lenet(train_path, val_path, test_path):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    batch_size = 1024
    learning_rate = 0.01
    epochs = 50

    # Data transformations
    transformations_train = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((28, 28)),
        transforms.RandomHorizontalFlip(p=0.3),
        # transforms.RandomGrayscale(p=0.1),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
        transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),
        transforms.RandomPosterize(bits=2, p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    transformations_test = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Load datasets
    train_dataset = ImageDataset(
        image_dataframe_path=train_path,
        transform_train=transformations_train
    )
    val_dataset = ImageDataset(
        image_dataframe_path=val_path,
        transform_test=transformations_test
    )
    test_dataset = ImageDataset(
        image_dataframe_path=test_path,
        transform_test=transformations_test
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
    )

    # Initialize model, loss function, and optimizer
    model = LeNetRGB(num_classes=len(train_dataset.get_target_names())).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)

    train(
        device=device,
        epochs=epochs,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        model=model,
        criterion=criterion,
        optimizer=optimizer
    )


def train_alexnet(train_path, val_path, test_path):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    batch_size = 1024
    learning_rate = 0.0001
    epochs = 50

    # Data transformations
    transformations_train = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((227, 227)),
        transforms.RandomHorizontalFlip(p=0.3),
        # transforms.RandomGrayscale(p=0.1),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
        transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),
        transforms.RandomPosterize(bits=2, p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    transformations_test = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((227, 227)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Load datasets
    train_dataset = ImageDataset(
        image_dataframe_path=train_path,
        transform_train=transformations_train
    )
    val_dataset = ImageDataset(
        image_dataframe_path=val_path,
        transform_test=transformations_test
    )
    test_dataset = ImageDataset(
        image_dataframe_path=test_path,
        transform_test=transformations_test
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
    )

    # Initialize model, loss function, and optimizer
    model = AlexNet(num_classes=len(train_dataset.get_target_names())).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    # optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)

    train(
        device=device,
        epochs=epochs,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        model=model,
        criterion=criterion,
        optimizer=optimizer
    )


def train_resnet50(train_path, val_path, test_path):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    batch_size = 128
    learning_rate = 0.0001
    epochs = 50

    # Data transformations
    transformations_train = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.3),
        # transforms.RandomGrayscale(p=0.1),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
        transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),
        transforms.RandomPosterize(bits=2, p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    transformations_test = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Load datasets
    train_dataset = ImageDataset(
        image_dataframe_path=train_path,
        transform_train=transformations_train
    )
    val_dataset = ImageDataset(
        image_dataframe_path=val_path,
        transform_test=transformations_test
    )
    test_dataset = ImageDataset(
        image_dataframe_path=test_path,
        transform_test=transformations_test
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
    )

    # Initialize model, loss function, and optimizer
    model = resnet50(num_classes=len(train_dataset.get_target_names())).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    train(
        device=device,
        epochs=epochs,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        model=model,
        criterion=criterion,
        optimizer=optimizer
    )


def train_efficientnet(train_path, val_path, test_path):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    batch_size = 128
    learning_rate = 0.0001
    epochs = 50

    # Data transformations
    transformations_train = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.3),
        # transforms.RandomGrayscale(p=0.1),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
        transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),
        transforms.RandomPosterize(bits=2, p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    transformations_test = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Load datasets
    train_dataset = ImageDataset(
        image_dataframe_path=train_path,
        transform_train=transformations_train
    )
    val_dataset = ImageDataset(
        image_dataframe_path=val_path,
        transform_test=transformations_test
    )
    test_dataset = ImageDataset(
        image_dataframe_path=test_path,
        transform_test=transformations_test
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
    )

    # Initialize model, loss function, and optimizer
    model = EfficientNet(num_classes=len(train_dataset.get_target_names())).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    train(
        device=device,
        epochs=epochs,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        model=model,
        criterion=criterion,
        optimizer=optimizer
    )


def train(
        device,
        epochs,
        train_loader,
        val_loader,
        test_loader,
        model,
        criterion,
        optimizer
) -> None:
    # Training loop
    for epoch in range(epochs):
        start_time = datetime.datetime.now()
        model.train()
        running_loss = 0.0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass
            output = model(data)
            loss = criterion(output, target)

            # Backward pass and optimize
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            # if batch_idx % 100 == 0:
            #     print(f'Epoch: {epoch + 1}/{epochs} | '
            #           f'Batch: {batch_idx}/{len(train_loader)} | '
            #           f'Loss: {loss.item():.4f}')

        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                loss = criterion(outputs, target)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

        end_time = datetime.datetime.now()
        print(f'Epoch: {epoch + 1}/{epochs} | '
              f'Training Loss: {running_loss / len(train_loader):.4f} | '
              f'Validation Loss: {val_loss / len(val_loader):.4f} | '
              f'Validation Accuracy: {100 * correct / total:.2f}% | '
              f'Time: {end_time - start_time}')

    # Test the model
    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            loss = criterion(outputs, target)

            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    print(f'\nTest Results:')
    print(f'Test Loss: {test_loss / len(test_loader):.4f} | '
          f'Test Accuracy: {100 * correct / total:.2f}%')


def create_dataset_split_files(split_ratio: float = 0.8):
    assert 0 < split_ratio < 1, f"wrong split_ratio: {split_ratio}"
    root_path = Path(__file__).resolve(strict=True).parent.parent
    trainval_paths_file_path = os.path.join(root_path, Path("data/dataset/oxford-iiit-pet/trainval_paths.txt"))
    with open(trainval_paths_file_path, "r") as file:
        images_paths_list = file.read().split("\n")
    while "" in images_paths_list:
        images_paths_list.pop(images_paths_list.index(""))
    trainval_df = pd.DataFrame(images_paths_list, columns=["image_path"])
    trainval_df["label"] = trainval_df["image_path"].apply(
        lambda x: "".join(Path(x).name.split(Path(x).suffix)[0].split("_")[:-1])
    )
    df_train = pd.DataFrame(columns=["image_path", "label"])
    df_val = pd.DataFrame(columns=["image_path", "label"])
    for label in trainval_df["label"].unique():
        df_temp = trainval_df[trainval_df["label"] == label]
        df_temp_train = df_temp.sample(frac=split_ratio)
        df_temp_val = df_temp.loc[~df_temp.index.isin(df_temp_train.index)]
        df_train = pd.concat([df_train, df_temp_train], ignore_index=True)
        df_val = pd.concat([df_val, df_temp_val], ignore_index=True)
    df_train = df_train.sample(frac=1).reset_index(drop=True)
    df_val = df_val.sample(frac=1).reset_index(drop=True)
    train_paths_file_path = os.path.join(root_path, Path("data/dataset/oxford-iiit-pet/train_paths.csv"))
    val_paths_file_path = os.path.join(root_path, Path("data/dataset/oxford-iiit-pet/val_paths.csv"))
    df_train.to_csv(train_paths_file_path)
    df_val.to_csv(val_paths_file_path)
    print(df_train["image_path"][0])
    print(df_train.nunique())
    print(df_val.nunique())
    test_paths_file_path = os.path.join(root_path, Path("data/dataset/oxford-iiit-pet/test_paths.txt"))
    with open(test_paths_file_path, "r") as file:
        images_paths_list = file.read().split("\n")
    while "" in images_paths_list:
        images_paths_list.pop(images_paths_list.index(""))
    test_df = pd.DataFrame(images_paths_list, columns=["image_path"])
    test_df["label"] = test_df["image_path"].apply(
        lambda x: "".join(Path(x).name.split(Path(x).suffix)[0].split("_")[:-1])
    )
    test_paths_file_path = os.path.join(root_path, Path("data/dataset/oxford-iiit-pet/test_paths.csv"))
    test_df.to_csv(test_paths_file_path)
    print(test_df.nunique())


if __name__ == "__main__":
    train_csv_path, val_csv_path, test_csv_path = imagenet_create_csvs()
    train_lenet(train_csv_path, val_csv_path, test_csv_path)
    # train_alexnet(train_csv_path, val_csv_path, test_csv_path)
    # train_resnet50(train_csv_path, val_csv_path, test_csv_path)
    # train_efficientnet(train_csv_path, val_csv_path, test_csv_path)
