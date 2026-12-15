"""Dataset preparation, custom PyTorch Dataset, transforms, and DataLoaders for RoadGuard AI."""

from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import cv2
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Target road damage categories from RDD2022
CLASS_NAMES = ["D00", "D10", "D20", "D40"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# Human-readable titles and descriptions for UI and reporting
DAMAGE_INFO = {
    "D00": {
        "name": "Longitudinal Crack",
        "description": (
            "Cracks running roughly parallel to the road centerline or direction of traffic. "
            "Often caused by heavy traffic loads, thermal contraction, or weak pavement joints."
        ),
    },
    "D10": {
        "name": "Transverse Crack",
        "description": (
            "Cracks running perpendicular across the road lane. "
            "Commonly triggered by temperature fluctuations and asphalt shrinkage over time."
        ),
    },
    "D20": {
        "name": "Alligator Crack",
        "description": (
            "Interconnected network of cracks resembling alligator skin (fatigue cracking). "
            "Indicates structural weakening of the pavement base under repeated traffic stress."
        ),
    },
    "D40": {
        "name": "Pothole",
        "description": (
            "Bowl-shaped cavity or depression in the road surface. "
            "Forms when water seeps into cracks and traffic breaks away loosened asphalt."
        ),
    },
}

IMAGE_SIZE = 128
# Normalizing [0, 1] tensors with mean=0.5, std=0.5 maps pixel values to [-1, 1]
NORM_MEAN = [0.5, 0.5, 0.5]
NORM_STD = [0.5, 0.5, 0.5]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def parse_voc_xml(xml_path: Path) -> tuple[str | None, list[str]]:
    """Parse a Pascal VOC XML file and return (image_filename, list_of_damage_labels)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename_node = root.find("filename")
    filename = filename_node.text.strip() if filename_node is not None and filename_node.text else None

    labels: list[str] = []
    for obj in root.findall("object"):
        name_node = obj.find("name")
        if name_node is not None and name_node.text:
            labels.append(name_node.text.strip())

    return filename, labels


def find_matching_image(xml_path: Path, filename_in_xml: str | None) -> Path | None:
    """Locate the image file corresponding to an RDD2022 Pascal VOC XML annotation."""
    candidate_dirs = [
        xml_path.parent.parent.parent / "images",  # RDD2022/<Country>/train/annotations/xmls -> .../images
        xml_path.parent.parent / "images",
        xml_path.parent,
    ]

    candidate_names: list[str] = []
    if filename_in_xml:
        candidate_names.append(filename_in_xml)
    for ext in IMAGE_EXTENSIONS:
        candidate_names.append(f"{xml_path.stem}{ext}")

    for directory in candidate_dirs:
        if not directory.exists():
            continue
        for name in candidate_names:
            candidate = directory / name
            if candidate.is_file():
                return candidate.resolve()
    return None


def extract_archives_if_needed(raw_path: Path) -> None:
    """Extract .zip archives placed in dataset/ or dataset/raw/ when no XMLs are unpacked yet."""
    raw_path.mkdir(parents=True, exist_ok=True)
    if any(raw_path.rglob("*.xml")):
        return

    search_dirs = [raw_path, raw_path.parent]
    crdownloads = [p for d in search_dirs if d.exists() for p in d.glob("*.crdownload")]
    zip_files = sorted({p.resolve() for d in search_dirs if d.exists() for p in d.glob("*.zip")})

    if not zip_files and crdownloads:
        names = ", ".join(p.name for p in crdownloads)
        raise RuntimeError(
            f"Found incomplete Chrome download(s): {names}. "
            "Wait until the download finishes and becomes a .zip file before running dataset preparation."
        )

    for zip_path in zip_files:
        print(f"Extracting {zip_path.name} into {raw_path} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_path)

    # Handle archives that contain nested country-level .zip files
    if not any(raw_path.rglob("*.xml")):
        for nested_zip in sorted(raw_path.rglob("*.zip")):
            print(f"Extracting nested archive {nested_zip.name} ...")
            with zipfile.ZipFile(nested_zip, "r") as zf:
                zf.extractall(nested_zip.parent)


def build_classification_manifest(
    raw_dir: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Convert RDD2022 object detection XMLs into single-label 70/15/15 classification CSVs.

    Only images containing exactly ONE unique target damage category among
    {D00, D10, D20, D40} are retained. Images with zero target classes or multiple
    different damage categories are excluded to avoid label ambiguity.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    raw_path = Path(raw_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    extract_archives_if_needed(raw_path)

    xml_files = sorted(raw_path.rglob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(
            f"No XML annotation files found in '{raw_path}'. "
            "Download RDD2022 and place the extracted files or .zip archive inside dataset/raw/."
        )

    records: list[dict[str, object]] = []
    seen_images: set[str] = set()
    stats = {
        "total_xmls": len(xml_files),
        "kept_single_class": 0,
        "excluded_no_target_damage": 0,
        "excluded_multi_class": 0,
        "excluded_missing_image": 0,
        "excluded_duplicate": 0,
    }

    for xml_file in xml_files:
        filename_in_xml, all_labels = parse_voc_xml(xml_file)
        target_labels = [lbl for lbl in all_labels if lbl in CLASS_TO_IDX]
        unique_targets = sorted(set(target_labels))

        if len(unique_targets) == 0:
            stats["excluded_no_target_damage"] += 1
            continue
        if len(unique_targets) > 1:
            stats["excluded_multi_class"] += 1
            continue

        img_path = find_matching_image(xml_file, filename_in_xml)
        if img_path is None:
            stats["excluded_missing_image"] += 1
            continue

        img_key = str(img_path)
        if img_key in seen_images:
            stats["excluded_duplicate"] += 1
            continue
        seen_images.add(img_key)

        class_name = unique_targets[0]
        records.append(
            {
                "image_path": img_key,
                "class_name": class_name,
                "label": CLASS_TO_IDX[class_name],
                "box_count": len(target_labels),
            }
        )
        stats["kept_single_class"] += 1

    if not records:
        raise RuntimeError(
            "No valid single-class images matched. Check that images/ folders sit beside annotations/."
        )

    df = pd.DataFrame(records)
    # First split: 70% train, 30% temp (val + test)
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        random_state=seed,
        stratify=df["label"],
    )

    # Second split: divide remaining 30% equally into 15% val and 15% test
    relative_test_ratio = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=temp_df["label"],
    )

    # Verify zero data leakage between splits
    train_set = set(train_df["image_path"])
    val_set = set(val_df["image_path"])
    test_set = set(test_df["image_path"])
    assert train_set.isdisjoint(val_set), "Data leakage detected between train and val!"
    assert train_set.isdisjoint(test_set), "Data leakage detected between train and test!"
    assert val_set.isdisjoint(test_set), "Data leakage detected between val and test!"

    splits = {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }

    for split_name, split_df in splits.items():
        split_df.to_csv(out_path / f"{split_name}.csv", index=False)

    print("=== Dataset Manifest Summary ===")
    for key, value in stats.items():
        print(f"  {key:<28}: {value}")
    print("\nSplit sizes (70% / 15% / 15%):")
    for split_name, split_df in splits.items():
        counts = split_df["class_name"].value_counts().to_dict()
        print(f"  {split_name:<5}: {len(split_df):>5} images | {counts}")

    return splits


def get_transforms(image_size: int = IMAGE_SIZE) -> tuple[transforms.Compose, transforms.Compose]:
    """Build training (with augmentation) and validation/test preprocessing pipelines."""
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ]
    )
    return train_transform, eval_transform


class RoadDamageDataset(Dataset):
    """Custom PyTorch Dataset for single-label road damage classification."""

    def __init__(
        self,
        csv_file: str | Path,
        transform: transforms.Compose | None = None,
        use_opencv: bool = False,
    ) -> None:
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.use_opencv = use_opencv

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        image_path = row["image_path"]
        label = int(row["label"])

        if self.use_opencv:
            # OpenCV reads images in BGR channel order; convert to RGB
            bgr_img = cv2.imread(image_path)
            if bgr_img is None:
                raise FileNotFoundError(f"Could not load image with OpenCV: {image_path}")
            rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb_img)
        else:
            image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)

        return image, label


def create_dataloaders(
    processed_dir: str | Path,
    batch_size: int = 32,
    image_size: int = IMAGE_SIZE,
    num_workers: int = 0,
    use_opencv: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test PyTorch DataLoaders from processed CSV files."""
    processed_path = Path(processed_dir)
    train_tf, eval_tf = get_transforms(image_size=image_size)

    train_dataset = RoadDamageDataset(
        processed_path / "train.csv", transform=train_tf, use_opencv=use_opencv
    )
    val_dataset = RoadDamageDataset(
        processed_path / "val.csv", transform=eval_tf, use_opencv=use_opencv
    )
    test_dataset = RoadDamageDataset(
        processed_path / "test.csv", transform=eval_tf, use_opencv=use_opencv
    )

    # Shuffle training batches each epoch; keep val/test order fixed for deterministic evaluation
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RoadGuard AI classification dataset.")
    parser.add_argument("--raw-dir", type=str, default="dataset/raw", help="Path to raw RDD2022 folder")
    parser.add_argument(
        "--output-dir", type=str, default="dataset/processed", help="Output folder for split CSVs"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits")
    args = parser.parse_args()

    build_classification_manifest(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
