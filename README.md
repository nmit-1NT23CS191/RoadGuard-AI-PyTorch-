# 🛣️ RoadGuard AI — Road Damage Image Classification Using PyTorch

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN%20From%20Scratch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-RDD2022-green)

**RoadGuard AI** is a beginner-friendly, end-to-end Deep Learning project built **from scratch with PyTorch** (no TensorFlow, no Keras, and no pretrained models in the baseline) to classify road surface damage from photos into four **RDD2022** categories.

> **Why this project exists:** Instead of hiding deep learning behind one-line wrappers, every stage—tensors, dataset parsing, CNN layers, the manual training loop, evaluation metrics, and the Streamlit UI—is written cleanly so you can trace **how data and gradients flow through PyTorch**.

---

## 📌 1. How the Entire Project Works (Big Picture)

```mermaid
flowchart LR
    A["RDD2022 Raw Data (.jpg + .xml)"] --> B["Single-Class Filter (D00, D10, D20, D40)"]
    B --> C["Leakage-Free Split (70% / 15% / 15%)"]
    C --> D["RoadDamageDataset & DataLoader (128x128 RGB)"]
    D --> E["RoadDamageCNN (From Scratch)"]
    E --> F["Evaluation & Plots (Metrics + Confusion Matrix)"]
    E --> G["Streamlit Web App (Upload & Predict)"]
```

---

## 🚧 2. Road Damage Categories (RDD2022)

The dataset comes from [sekilab/RoadDamageDetector](https://github.com/sekilab/RoadDamageDetector) ([CRDDC'2022 Data Page](https://crddc2022.sekilab.global/data/)). RoadGuard AI classifies images into **4 core structural damage classes**:

| Label ID | Code | Damage Type | What It Looks Like | Common Cause |
| :---: | :---: | :--- | :--- | :--- |
| `0` | **D00** | **Longitudinal Crack** | Cracks running **along** (parallel to) the road lane | Heavy traffic loads, weak pavement joints |
| `1` | **D10** | **Transverse Crack** | Cracks running **across** (perpendicular to) the road | Thermal contraction & asphalt shrinkage |
| `2` | **D20** | **Alligator Crack** | Interconnected crack web resembling **alligator skin** | Fatigue of weakened pavement base |
| `3` | **D40** | **Pothole** | Bowl-shaped **hole or cavity** in the road surface | Water seepage + traffic breaking loose asphalt |

### 🔄 Converting Object Detection → Image Classification

RDD2022 originally provides **bounding boxes** in Pascal VOC `.xml` files. To keep this beginner classifier clean and unambiguous:

```mermaid
flowchart TD
    X["Read Image .xml Annotation"] --> Y{"Unique target classes in D00, D10, D20, D40?"}
    Y -->|"0 classes"| Z1["Exclude (No Target Damage)"]
    Y -->|"2+ different classes"| Z2["Exclude (Multi-Damage Ambiguous)"]
    Y -->|"Exactly 1 unique class"| Z3["Keep Image & Assign Single Label"]
```

- **Data Splitting (Zero Leakage):** Kept images are stratified and split into **70% Training**, **15% Validation**, and **15% Testing**, with assertions verifying zero shared images across splits.
- **Limitations of the Beginner Approach:**
  1. Only predicts **one** dominant damage type per image (cannot detect multiple different damages in one frame).
  2. Excludes multi-damage images, reducing total dataset volume.
  3. Predicts *what* damage exists, not *where* (no bounding-box localization).

---

## 🧠 3. CNN Architecture & Tensor Shape Flow

Every input image is resized to **`128 × 128` RGB** (tensor shape `(B, 3, 128, 128)` where `B` = batch size) and normalized to `[-1, 1]`.

```mermaid
flowchart TD
    IN["Input Image Batch: (B, 3, 128, 128)"] --> B1["Block 1: Conv2d(3 to 16, 3x3, p=1) -> BN -> ReLU -> MaxPool(2,2) | (B, 16, 64, 64)"]
    B1 --> B2["Block 2: Conv2d(16 to 32, 3x3, p=1) -> BN -> ReLU -> MaxPool(2,2) | (B, 32, 32, 32)"]
    B2 --> B3["Block 3: Conv2d(32 to 64, 3x3, p=1) -> BN -> ReLU -> MaxPool(2,2) | (B, 64, 16, 16)"]
    B3 --> FL["Flatten -> (B, 16384)"]
    FL --> FC1["Linear(16384 to 128) -> ReLU -> Dropout(0.5) -> (B, 128)"]
    FC1 --> OUT["Output Layer: Linear(128 to 4) -> Logits (B, 4)"]
```

### 🔍 What Each Layer Does (Simple English)

| Layer | Purpose in Plain English | Dimension Effect |
| :--- | :--- | :--- |
| **`Conv2d` (3×3, padding=1, stride=1)** | Slides learnable filters across the image to detect edges, crack orientations, and textures | Keeps `H × W` the same; increases feature channels (`3 → 16 → 32 → 64`) |
| **`BatchNorm2d`** | Keeps feature activations balanced during training for faster, steadier convergence | Shape unchanged |
| **`ReLU`** | Zeroes out negative values (`max(0, x)`) so the network can learn non-linear patterns | Shape unchanged |
| **`MaxPool2d` (2×2, stride=2)** | Keeps only the strongest feature in each `2×2` patch, shrinking image size & computation | Halves height & width (`128 → 64 → 32 → 16`) |
| **`Flatten`** | Unrolls the `64 × 16 × 16` 3D feature cube into a 1D vector of `16,384` numbers per image | `(B, 64, 16, 16) → (B, 16384)` |
| **`Linear` + `Dropout(0.5)`** | Combines extracted visual patterns into class evidence; Dropout randomly disables 50% of neurons during training to prevent memorization | `(B, 16384) → (B, 128) → (B, 4)` |

> **Spatial Size Formula:**
> `H_out = floor((H_in + 2 * padding - kernel_size) / stride) + 1`
> For `Conv2d(k=3, p=1, s=1)`: `(128 + 2 - 3) / 1 + 1 = 128`. For `MaxPool2d(k=2, s=2)`: `128 / 2 = 64`.

---

## 🔁 4. Inside the PyTorch Training Loop

In `src/train.py`, the model learns manually over epochs using **`CrossEntropyLoss`** and the **`Adam`** optimizer:

```mermaid
flowchart LR
    A["1. optimizer.zero_grad() - Clear old gradients"] --> B["2. outputs = model(images) - Forward pass"]
    B --> C["3. loss = criterion(outputs, labels) - CrossEntropyLoss"]
    C --> D["4. loss.backward() - Backpropagation"]
    D --> E["5. optimizer.step() - Adam weight update"]
```

After every training epoch, `model.eval()` and `torch.no_grad()` run on the validation set. Whenever validation loss improves, `models/best_model.pth` is saved with `torch.save()`.

### 📈 Reading Your Loss & Accuracy Curves

| Pattern | What You See in Plots | Meaning | How to Fix |
| :--- | :--- | :--- | :--- |
| **Good Fit** | Train & Val loss both drop and stay close | Model generalizes well to unseen roads | Ready to test! |
| **Overfitting** | Train accuracy keeps rising (95%+) while Val loss rises & Val accuracy stalls | Model memorized training photos | Stronger augmentation, higher `Dropout`, more data |
| **Underfitting** | Both Train and Val losses remain high | Model hasn't learned enough patterns | Train more epochs, adjust learning rate, add capacity |

---

## 📓 5. Step-by-Step Learning Notebooks

Work through `notebooks/` in order if you are learning PyTorch from scratch:

| # | Notebook | What You Practice |
| :---: | :--- | :--- |
| 1 | [01_pytorch_tensor_basics.ipynb](notebooks/01_pytorch_tensor_basics.ipynb) | Tensors, dimensions (`0D–4D`), operations, reshaping, CPU vs. GPU `.to(device)` |
| 2 | [02_dataset_preparation.ipynb](notebooks/02_dataset_preparation.ipynb) | Parsing RDD2022 XMLs, single-class filtering, 70/15/15 split, `Dataset`, transforms, `DataLoader` |
| 3 | [03_cnn_model_development.ipynb](notebooks/03_cnn_model_development.ipynb) | CNN math, building `RoadDamageCNN`, tracing exact tensor shapes layer by layer |
| 4 | [04_model_training.ipynb](notebooks/04_model_training.ipynb) | Forward/backward passes, `CrossEntropyLoss`, `Adam`, saving `best_model.pth` (Colab GPU ready) |
| 5 | [05_model_evaluation.ipynb](notebooks/05_model_evaluation.ipynb) | Loss/accuracy plots, Accuracy/Precision/Recall/F1, Confusion Matrix, single-image prediction |

---

## 📁 6. Project Structure

```text
RoadGuard-AI/
├── dataset/
│   ├── raw/                  # Place RDD2022 extracted folders or .zip here
│   └── processed/            # Auto-generated train.csv, val.csv, test.csv
├── notebooks/
│   ├── 01_pytorch_tensor_basics.ipynb
│   ├── 02_dataset_preparation.ipynb
│   ├── 03_cnn_model_development.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── dataset.py            # Archive extraction, XML parser, 70/15/15 split, Dataset & DataLoaders
│   ├── model.py              # RoadDamageCNN (nn.Module) + layer shape tracer
│   ├── train.py              # Manual epoch training & validation loop
│   ├── evaluate.py           # Test metrics, confusion matrix & training curve plots
│   └── predict.py            # Single-image inference & confidence score
├── app/
│   └── app.py                # Clean Streamlit web application
├── models/
│   └── best_model.pth        # Saved best checkpoint produced by training
├── requirements.txt
└── README.md
```

---

## 🚀 7. Quickstart Guide

### 1️⃣ Install Dependencies (Python 3.10 – 3.12 recommended)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2️⃣ Add the RDD2022 Dataset
Download RDD2022 (full archive or a single country split such as `Czech`, `Japan`, or `India`) from the [CRDDC'2022 data page](https://crddc2022.sekilab.global/data/) and place the extracted folder or `.zip` file inside `dataset/raw/` (or `dataset/`).

### 3️⃣ Prepare Dataset Splits (70% / 15% / 15%)
```powershell
python -m src.dataset --raw-dir dataset/raw --output-dir dataset/processed
```
*(Automatically extracts `.zip` archives in `dataset/` or `dataset/raw/` if XML files are not unpacked yet.)*

### 4️⃣ Verify CNN Layer Shapes
```powershell
python -m src.model
```

### 5️⃣ Train the CNN (Local CPU or Google Colab GPU)
```powershell
python -m src.train --epochs 15 --batch-size 32 --lr 0.001
```
> 💡 **Colab Tip:** For thousands of RDD2022 images, run `notebooks/04_model_training.ipynb` on a free Google Colab T4 GPU and place the downloaded `best_model.pth` in `models/`.

### 6️⃣ Evaluate & Generate Diagnostic Plots
```powershell
python -m src.evaluate
```
Saves `models/confusion_matrix.png` and `models/training_curves.png` and prints Accuracy, Precision, Recall, and F1-score.

### 7️⃣ Predict on One Image or Launch Streamlit UI
```powershell
python -m src.predict --image path/to/road_image.jpg
streamlit run app/app.py
```

---

## 🔮 8. Future Improvements (After Mastering the Baseline)

Once you are comfortable explaining every line of this baseline CNN, try:
1. **Transfer Learning (`ResNet18`)** — Compare a pretrained `torchvision.models.resnet18` against your from-scratch `RoadDamageCNN`.
2. **Optimizer & LR Experiments** — Compare `Adam` vs. `SGD + Momentum`, or add `ReduceLROnPlateau`.
3. **Class Imbalance Handling** — Use weighted `CrossEntropyLoss` or oversampling if one damage class dominates.
4. **Richer Augmentation** — Experiment with random resized crops, perspective transforms, or Gaussian blur.
5. **Multi-Label Classification / Object Detection** — Upgrade to multi-label BCE loss or YOLO/Faster R-CNN to locate multiple damages in one photo.
6. **Cloud Deployment** — Deploy `app/app.py` to Streamlit Community Cloud or Hugging Face Spaces.
