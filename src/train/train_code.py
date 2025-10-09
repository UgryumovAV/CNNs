import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
# from torch.utils.data import DataLoader
from torchvision import transforms

from src.dataset.dataset_code import BalancedDataLoader, ImageDataset
from src.metrics.metrics import calculate_metrics, plot_metrics_subplots
from src.models.AlexNet import AlexNet
from src.models.EfficientNet import EfficientNet
from src.models.LeNet import LeNetRGB
from src.models.ResNet import resnet50
from src.tools.path_tools import create_log_file


def train_lenet(
        train_path: str | Path,
        val_path: str | Path,
        test_path: str | Path,
        epochs: int
) -> None:
    model_name = "lenet"

    # Set log file
    log_file = create_log_file(model_name)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    batch_size = 1024
    learning_rate = 0.01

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
    # train_loader = DataLoader(
    #     train_dataset,
    #     batch_size=batch_size,
    #     shuffle=True,
    # )
    # val_loader = DataLoader(
    #     val_dataset,
    #     batch_size=batch_size,
    #     shuffle=False,
    # )
    # test_loader = DataLoader(
    #     test_dataset,
    #     batch_size=1,
    #     shuffle=False,
    # )
    balanced_train_loader = BalancedDataLoader(
        train_dataset,
        batch_size=batch_size,
    )
    balanced_val_loader = BalancedDataLoader(
        val_dataset,
        batch_size=batch_size,
    )
    balanced_test_loader = BalancedDataLoader(
        test_dataset,
        batch_size=batch_size,
    )

    # Initialize model, loss function, and optimizer
    model = LeNetRGB(num_classes=len(train_dataset.get_target_names())).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)

    train(
        device=device,
        epochs=epochs,
        # train_loader=train_loader,
        # val_loader=val_loader,
        # test_loader=test_loader,
        train_loader=balanced_train_loader,
        val_loader=balanced_val_loader,
        test_loader=balanced_test_loader,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        log_file=log_file,
        model_name=model_name
    )


def train_alexnet(
        train_path: str | Path,
        val_path: str | Path,
        test_path: str | Path,
        epochs: int
) -> None:
    model_name = "alexnet"

    # Set log file
    log_file = create_log_file(model_name)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    batch_size = 1024
    learning_rate = 0.0001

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
    # train_loader = DataLoader(
    #     train_dataset,
    #     batch_size=batch_size,
    #     shuffle=True,
    # )
    # val_loader = DataLoader(
    #     val_dataset,
    #     batch_size=batch_size,
    #     shuffle=False,
    # )
    # test_loader = DataLoader(
    #     test_dataset,
    #     batch_size=1,
    #     shuffle=False,
    # )
    balanced_train_loader = BalancedDataLoader(
        train_dataset,
        batch_size=batch_size,
    )
    balanced_val_loader = BalancedDataLoader(
        val_dataset,
        batch_size=batch_size,
    )
    balanced_test_loader = BalancedDataLoader(
        test_dataset,
        batch_size=batch_size,
    )

    # Initialize model, loss function, and optimizer
    model = AlexNet(num_classes=len(train_dataset.get_target_names())).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    # optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)

    train(
        device=device,
        epochs=epochs,
        # train_loader=train_loader,
        # val_loader=val_loader,
        # test_loader=test_loader,
        train_loader=balanced_train_loader,
        val_loader=balanced_val_loader,
        test_loader=balanced_test_loader,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        log_file=log_file,
        model_name=model_name
    )


def train_resnet50(
        train_path: str | Path,
        val_path: str | Path,
        test_path: str | Path,
        epochs: int
) -> None:
    model_name = "resnet"

    # Set log file
    log_file = create_log_file(model_name)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    batch_size = 128
    learning_rate = 0.0001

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
    # train_loader = DataLoader(
    #     train_dataset,
    #     batch_size=batch_size,
    #     shuffle=True,
    # )
    # val_loader = DataLoader(
    #     val_dataset,
    #     batch_size=batch_size,
    #     shuffle=False,
    # )
    # test_loader = DataLoader(
    #     test_dataset,
    #     batch_size=1,
    #     shuffle=False,
    # )
    balanced_train_loader = BalancedDataLoader(
        train_dataset,
        batch_size=batch_size,
    )
    balanced_val_loader = BalancedDataLoader(
        val_dataset,
        batch_size=batch_size,
    )
    balanced_test_loader = BalancedDataLoader(
        test_dataset,
        batch_size=batch_size,
    )

    # Initialize model, loss function, and optimizer
    model = resnet50(num_classes=len(train_dataset.get_target_names())).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    train(
        device=device,
        epochs=epochs,
        # train_loader=train_loader,
        # val_loader=val_loader,
        # test_loader=test_loader,
        train_loader=balanced_train_loader,
        val_loader=balanced_val_loader,
        test_loader=balanced_test_loader,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        log_file=log_file,
        model_name=model_name
    )


def train_efficientnet(
        train_path: str | Path,
        val_path: str | Path,
        test_path: str | Path,
        epochs: int
) -> None:
    model_name = "efficientnet"

    # Set log file
    log_file = create_log_file(model_name)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    batch_size = 128
    learning_rate = 0.0001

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
    # train_loader = DataLoader(
    #     train_dataset,
    #     batch_size=batch_size,
    #     shuffle=True,
    # )
    # val_loader = DataLoader(
    #     val_dataset,
    #     batch_size=batch_size,
    #     shuffle=False,
    # )
    # test_loader = DataLoader(
    #     test_dataset,
    #     batch_size=1,
    #     shuffle=False,
    # )
    balanced_train_loader = BalancedDataLoader(
        train_dataset,
        batch_size=batch_size,
    )
    balanced_val_loader = BalancedDataLoader(
        val_dataset,
        batch_size=batch_size,
    )
    balanced_test_loader = BalancedDataLoader(
        test_dataset,
        batch_size=batch_size,
    )

    # Initialize model, loss function, and optimizer
    model = EfficientNet(num_classes=len(train_dataset.get_target_names())).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    train(
        device=device,
        epochs=epochs,
        # train_loader=train_loader,
        # val_loader=val_loader,
        # test_loader=test_loader,
        train_loader=balanced_train_loader,
        val_loader=balanced_val_loader,
        test_loader=balanced_test_loader,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        log_file=log_file,
        model_name=model_name
    )


def train(
        device,
        epochs,
        train_loader,
        val_loader,
        test_loader,
        model,
        criterion,
        optimizer,
        log_file,
        model_name: str
) -> None:
    validation_metrics = {
        "accuracy": list(),
        "precision": list(),
        "recall": list(),
        "f1_micro": list(),
        "f1_macro": list(),
        "roc_auc": list(),
    }
    # Training loop
    for epoch in range(epochs):
        start_time = datetime.datetime.now()
        model.train()
        running_loss = 0.0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)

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

        accuracy = 0
        precision = 0
        recall = 0
        f1_micro = 0
        f1_macro = 0
        roc_auc = 0
        batch_numbers = 0

        with torch.no_grad():
            for data, target in val_loader:
                batch_numbers += 1
                data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
                outputs = model(data)
                loss = criterion(outputs, target)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

                result_metrics = calculate_metrics(outputs.data, target)
                accuracy += result_metrics.accuracy
                precision += result_metrics.precision
                recall += result_metrics.recall
                f1_micro += result_metrics.f1_micro
                f1_macro += result_metrics.f1_macro
                roc_auc += result_metrics.roc_auc


        end_time = datetime.datetime.now()

        total_accuracy = accuracy / batch_numbers
        total_precision = precision / batch_numbers
        total_recall = recall / batch_numbers
        total_f1_micro = f1_micro / batch_numbers
        total_f1_macro = f1_macro / batch_numbers
        total_roc_auc = roc_auc / batch_numbers
        result_string = (
            f'Epoch: {epoch + 1}/{epochs} | '
            f'Time: {end_time - start_time} | '
            f'Training Loss: {running_loss / len(train_loader):.3f} | '
            f'Validation Loss: {val_loss / len(val_loader):.3f} | '
            # f'Validation Accuracy: {100 * correct / total:.3f}% | '
            
            f'Validation Accuracy: {total_accuracy:.3f}% | '
            f'Precision: {total_precision:.3f} | '
            f'Recall: {total_recall:.3f} | '
            f'F1-Micro: {total_f1_micro:.3f} | '
            f'F1-Macro: {total_f1_macro:.3f} | '
            f'ROC-AUC: {total_roc_auc:.3f}'
        )
        print(result_string)
        log_file.write(result_string + "\n")
        validation_metrics["accuracy"].append(total_accuracy)
        validation_metrics["precision"].append(total_precision)
        validation_metrics["recall"].append(total_recall)
        validation_metrics["f1_micro"].append(total_f1_micro)
        validation_metrics["f1_macro"].append(total_f1_macro)
        validation_metrics["roc_auc"].append(total_roc_auc)
        plot_metrics_subplots(validation_metrics, model_name)

    # Test the model
    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            outputs = model(data)
            loss = criterion(outputs, target)

            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    print(f'\nTest Results:')
    print(f'Test Loss: {test_loss / len(test_loader):.4f} | '
          f'Test Accuracy: {100 * correct / total:.2f}%')
