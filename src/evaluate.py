"""Evaluate the trained RoadGuard AI CNN on the held-out test set and plot diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch

from src.dataset import CLASS_NAMES, IMAGE_SIZE, create_dataloaders
from src.model import RoadDamageCNN


def load_trained_model(
    model_path: str | Path, device: torch.device
) -> tuple[RoadDamageCNN, list[str], int]:
    """Load saved checkpoint weights and metadata into RoadDamageCNN."""
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    class_names = checkpoint.get("class_names", CLASS_NAMES)
    image_size = int(checkpoint.get("image_size", IMAGE_SIZE))

    model = RoadDamageCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, class_names, image_size


def plot_training_curves(
    history_path: str | Path, output_path: str | Path | None = None
) -> None:
    """Plot training vs. validation loss and accuracy curves."""
    history = json.loads(Path(history_path).read_text(encoding="utf-8"))
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="Validation Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], marker="o", label="Train Accuracy")
    axes[1].plot(
        epochs, [a * 100 for a in history["val_acc"]], marker="o", label="Validation Accuracy"
    )
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150)
        print(f"Saved training curves to {output_path}")
    else:
        plt.show()
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray, class_names: list[str], output_path: str | Path | None = None
) -> None:
    """Render and optionally save a labeled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title="RoadGuard AI — Confusion Matrix",
        ylabel="True Label",
        xlabel="Predicted Label",
    )

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150)
        print(f"Saved confusion matrix to {output_path}")
    else:
        plt.show()
    plt.close(fig)


def evaluate_model(
    processed_dir: str | Path = "dataset/processed",
    model_path: str | Path = "models/best_model.pth",
    history_path: str | Path = "models/training_history.json",
    plots_dir: str | Path = "models",
    batch_size: int = 32,
) -> dict[str, object]:
    """Compute test-set classification metrics and generate diagnostic plots."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, image_size = load_trained_model(model_path, device)

    _, _, test_loader = create_dataloaders(
        processed_dir=processed_dir,
        batch_size=batch_size,
        image_size=image_size,
    )

    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))

    print("=== Test Set Evaluation ===")
    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision:.4f} (macro)")
    print(f"Recall    : {recall:.4f} (macro)")
    print(f"F1-score  : {f1:.4f} (macro)\n")
    print("Per-class report:")
    print(
        classification_report(
            all_labels,
            all_preds,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0,
        )
    )
    print("Confusion Matrix:")
    print(cm)

    plots_out = Path(plots_dir)
    plot_confusion_matrix(cm, class_names, output_path=plots_out / "confusion_matrix.png")

    if Path(history_path).exists():
        plot_training_curves(history_path, output_path=plots_out / "training_curves.png")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained RoadGuard AI CNN.")
    parser.add_argument("--processed-dir", type=str, default="dataset/processed")
    parser.add_argument("--model-path", type=str, default="models/best_model.pth")
    parser.add_argument("--history-path", type=str, default="models/training_history.json")
    parser.add_argument("--plots-dir", type=str, default="models")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    evaluate_model(
        processed_dir=args.processed_dir,
        model_path=args.model_path,
        history_path=args.history_path,
        plots_dir=args.plots_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
