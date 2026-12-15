"""Clean, beginner-friendly Streamlit UI for RoadGuard AI."""

from __future__ import annotations

from pathlib import Path
import sys

from PIL import Image
import streamlit as st

# Ensure the project root is importable when launched via `streamlit run app/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import DAMAGE_INFO  # noqa: E402
from src.predict import predict_image  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pth"


def main() -> None:
    st.set_page_config(page_title="RoadGuard AI", page_icon="🛣️", layout="centered")

    st.title("🛣️ RoadGuard AI")
    st.subheader("Road Damage Image Classification Using PyTorch")
    st.write(
        "Upload a road surface image to classify structural damage into one of four RDD2022 "
        "categories (**D00**, **D10**, **D20**, or **D40**) using a CNN built from scratch in PyTorch."
    )

    if not MODEL_PATH.exists():
        st.warning(
            f"Trained model not found at `{MODEL_PATH}`.\n\n"
            "Train the model first using `python -m src.train` (or run `notebooks/04_model_training.ipynb` "
            "on Google Colab and place `best_model.pth` inside `models/`)."
        )
        return

    uploaded_file = st.file_uploader(
        "Upload a road image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG",
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Road Image", use_container_width=True)

        with st.spinner("Running PyTorch CNN inference..."):
            result = predict_image(image_input=image, model_path=MODEL_PATH)

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            st.metric(
                label="Predicted Damage Category",
                value=f"{result['class_code']} — {result['class_name']}",
            )
        with col2:
            st.metric(
                label="Prediction Confidence",
                value=f"{result['confidence'] * 100:.2f}%",
            )

        st.info(f"**About {result['class_code']} ({result['class_name']}):** {result['description']}")

        st.write("**Class Probability Breakdown:**")
        for code, prob in result["probabilities"].items():
            label = f"{code} ({DAMAGE_INFO[code]['name']})"
            st.progress(prob, text=f"{label}: {prob * 100:.2f}%")


if __name__ == "__main__":
    main()
