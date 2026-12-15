"""Single-image inference module for RoadGuard AI."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
import torch
from torchvision import transforms

from src.dataset import CLASS_NAMES, DAMAGE_INFO, IMAGE_SIZE, NORM_MEAN, NORM_STD
from src.evaluate import load_trained_model


def build_inference_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Create the deterministic preprocessing pipeline for inference."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ]
    )


def predict_image(
    image_input: str | Path | Image.Image,
    model_path: str | Path = "models/best_model.pth",
) -> dict[str, object]:
    """Predict the road damage class and confidence for a single image."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, image_size = load_trained_model(model_path, device)

    if isinstance(image_input, Image.Image):
        pil_image = image_input.convert("RGB")
    else:
        pil_image = Image.open(image_input).convert("RGB")

    transform = build_inference_transform(image_size=image_size)
    # Transform yields (3, H, W); unsqueeze(0) adds the batch dimension -> (1, 3, H, W)
    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu()

    pred_idx = int(torch.argmax(probabilities).item())
    pred_code = class_names[pred_idx]
    confidence = float(probabilities[pred_idx].item())

    prob_map = {
        code: float(probabilities[idx].item()) for idx, code in enumerate(class_names)
    }
    info = DAMAGE_INFO.get(
        pred_code,
        {"name": pred_code, "description": "No description available."},
    )

    return {
        "class_code": pred_code,
        "class_name": info["name"],
        "confidence": confidence,
        "description": info["description"],
        "probabilities": prob_map,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict road damage class from a single image.")
    parser.add_argument("--image", type=str, required=True, help="Path to road image")
    parser.add_argument("--model-path", type=str, default="models/best_model.pth")
    args = parser.parse_args()

    result = predict_image(image_input=args.image, model_path=args.model_path)
    print(f"Predicted Damage : {result['class_code']} — {result['class_name']}")
    print(f"Confidence       : {result['confidence'] * 100:.2f}%")
    print(f"Description      : {result['description']}")
    print("All class probabilities:")
    for code in CLASS_NAMES:
        prob = result["probabilities"].get(code, 0.0)
        print(f"  {code}: {prob * 100:5.2f}%")


if __name__ == "__main__":
    main()
