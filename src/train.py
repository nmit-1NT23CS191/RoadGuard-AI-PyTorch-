"""Manual PyTorch training and validation loop for RoadGuard AI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from src.dataset import CLASS_NAMES, IMAGE_SIZE, create_dataloaders
from src.model import RoadDamageCNN


def run_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one full pass over a DataLoader.

    If `optimizer` is provided, executes training mode (forward + backward + step).
    Otherwise, executes evaluation mode without gradient tracking.
    """
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_training:
                # Clear old gradients before computing gradients for the current batch
                optimizer.zero_grad()

            # 1. Forward propagation: compute raw class scores (logits)
            outputs = model(images)

            # 2. Compute CrossEntropyLoss between logits and true integer labels
            loss = criterion(outputs, labels)

            if is_training:
                # 3. Backpropagation: compute gradients d(loss)/d(weight)
                loss.backward()
                # 4. Optimizer step: update weights using Adam
                optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += batch_size

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def train_model(
    processed_dir: str | Path = "dataset/processed",
    model_save_path: str | Path = "models/best_model.pth",
    history_save_path: str | Path = "models/training_history.json",
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    image_size: int = IMAGE_SIZE,
    num_workers: int = 0,
) -> dict[str, list[float]]:
    """Train RoadDamageCNN with Adam + CrossEntropyLoss and save the best checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    train_loader, val_loader, _ = create_dataloaders(
        processed_dir=processed_dir,
        batch_size=batch_size,
        image_size=image_size,
        num_workers=num_workers,
    )

    model = RoadDamageCNN(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    save_path = Path(model_save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )
        val_loss, val_acc = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch:>2}/{epochs}] "
            f"| Train Loss: {train_loss:.4f}, Train Acc: {train_acc * 100:5.2f}% "
            f"| Val Loss: {val_loss:.4f}, Val Acc: {val_acc * 100:5.2f}%"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "image_size": image_size,
                "best_val_loss": best_val_loss,
                "val_acc": val_acc,
            }
            torch.save(checkpoint, save_path)
            print(f"  -> Saved improved model checkpoint to {save_path}")

    hist_path = Path(history_save_path)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training history saved to {hist_path}")
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RoadGuard AI CNN from scratch.")
    parser.add_argument("--processed-dir", type=str, default="dataset/processed")
    parser.add_argument("--model-path", type=str, default="models/best_model.pth")
    parser.add_argument("--history-path", type=str, default="models/training_history.json")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_model(
        processed_dir=args.processed_dir,
        model_save_path=args.model_path,
        history_save_path=args.history_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )


if __name__ == "__main__":
    main()
