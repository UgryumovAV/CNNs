import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from src.dataset.dataset_code import ImageDataset
from src.models.AlexNet import AlexNet
from src.models.EfficientNet import EfficientNet
from src.models.LeNet import LeNetRGB
from src.models.ResNet import resnet50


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
