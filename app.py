from pathlib import Path
import subprocess
import sys

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


APP_DIR = Path(__file__).resolve().parent
MODEL_NAMES = (
    "mobilenet_v3_small",
    "resnet18",
    "efficientnet_b0",
)


st.set_page_config(
    page_title="Eye Image Classification Using Transfer Learning and Ensemble Learning",
    page_icon="👁",
)
st.title("Eye Image Classification Using Transfer Learning and Ensemble Learning")
st.warning(
    "Research demo only. Grayscale images cannot reliably establish original "
    "eye color. Predictions are experimental outputs from transfer-learning "
    "models and a soft-voting ensemble, not proof of biological eye color."
)


def project_path(value):
    """Resolve relative paths against the directory containing app.py."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else APP_DIR / path


def run_script(script_name, arguments):
    script_path = APP_DIR / script_name
    if not script_path.is_file():
        st.error(f"Script not found: {script_path}")
        return False

    command = [sys.executable, str(script_path), *map(str, arguments)]
    result = subprocess.run(
        command,
        cwd=APP_DIR,
        capture_output=True,
        text=True,
    )

    if result.stdout:
        st.code(result.stdout)
    if result.stderr:
        st.code(result.stderr, language="text")
    if result.returncode != 0:
        st.error(f"{script_name} failed with exit code {result.returncode}.")
        return False

    st.success(f"{script_name} completed successfully.")
    return True


def create_model(model_name, num_classes):
    if model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features, num_classes
        )
    elif model_name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features, num_classes
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model


def read_checkpoint(checkpoint_path, device):
    try:
        return torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        return torch.load(checkpoint_path, map_location=device)


def load_prediction_models(checkpoint_path, device):
    checkpoint = read_checkpoint(checkpoint_path, device)
    classes = checkpoint.get("classes", checkpoint.get("class_names"))
    if not classes:
        raise ValueError("Checkpoint does not contain class names.")

    loaded_models = []

    if "state_dicts" in checkpoint:
        for model_name in checkpoint["model_names"]:
            model = create_model(model_name, len(classes))
            model.load_state_dict(checkpoint["state_dicts"][model_name])
            loaded_models.append((model_name, model.to(device).eval()))
    else:
        model_name = checkpoint.get("model_name")
        if not model_name:
            model_name = next(
                (name for name in MODEL_NAMES if name in checkpoint_path.stem),
                None,
            )
        if not model_name:
            raise ValueError("Could not determine model type from checkpoint.")

        state_dict = checkpoint.get(
            "state_dict", checkpoint.get("model_state_dict")
        )
        if state_dict is None:
            raise ValueError("Checkpoint does not contain model weights.")

        model = create_model(model_name, len(classes))
        model.load_state_dict(state_dict)
        loaded_models.append((model_name, model.to(device).eval()))

    return loaded_models, list(classes)


# ---------------------------------------------------------------------------
# Training and ensemble creation
# ---------------------------------------------------------------------------
st.header("Train models")

with st.sidebar:
    st.subheader("Project settings")
    image_dir_input = st.text_input("Training image directory", "data")
    labels_input = st.text_input(
        "Labels CSV (optional; leave blank to auto-detect)", ""
    )
    model_dir_input = st.text_input("Model directory", "models")
    output_dir_input = st.text_input("Results directory", "results")
    epochs = st.number_input("Epochs", min_value=1, value=20, step=1)
    batch_size = st.number_input("Batch size", min_value=1, value=16, step=1)
    seed = st.number_input("Random seed", min_value=0, value=42, step=1)

image_dir = project_path(image_dir_input)
model_dir = project_path(model_dir_input)
output_dir = project_path(output_dir_input)
labels_path = project_path(labels_input) if labels_input.strip() else None

st.caption(
    "Train.py saves individual checkpoints. The combined ensemble is created "
    "from those trained checkpoints by compare_models.py."
)

selected_model = st.selectbox("Individual model", MODEL_NAMES)

train_one, train_all, create_ensemble = st.columns(3)

with train_one:
    if st.button("Train selected model", use_container_width=True):
        args = [
            "--model", selected_model,
            "--epochs", epochs,
            "--batch-size", batch_size,
            "--image-dir", image_dir,
            "--seed", seed,
        ]
        if labels_path:
            args.extend(["--labels", labels_path])
        run_script("train.py", args)

with train_all:
    if st.button("Train all individual models", use_container_width=True):
        succeeded = True
        for model_name in MODEL_NAMES:
            st.write(f"Training **{model_name}**...")
            args = [
                "--model", model_name,
                "--epochs", epochs,
                "--batch-size", batch_size,
                "--image-dir", image_dir,
                "--seed", seed,
            ]
            if labels_path:
                args.extend(["--labels", labels_path])
            if not run_script("train.py", args):
                succeeded = False
                break
        if succeeded:
            st.success("All individual models finished training.")

with create_ensemble:
    if st.button("Create combined model", use_container_width=True):
        args = [
            "--image-dir", image_dir,
            "--model-dir", model_dir,
            "--output-dir", output_dir,
            "--batch-size", batch_size,
            "--seed", seed,
        ]
        if labels_path:
            args.extend(["--labels", labels_path])
        run_script("model_comparison.py", args)


# ---------------------------------------------------------------------------
# Metrics visualization
# ---------------------------------------------------------------------------
st.header("Model metrics")

metrics_path = output_dir / "model_comparison.csv"
if st.button("Load and visualize metrics"):
    if not metrics_path.is_file():
        st.error(
            f"Metrics file not found: {metrics_path}. "
            "Create the combined model first to run model comparison."
        )
    else:
        try:
            metrics = pd.read_csv(metrics_path)
            required_columns = {"model", "accuracy", "macro_f1"}
            if not required_columns.issubset(metrics.columns):
                st.error(
                    "Metrics CSV must contain model, accuracy, and macro_f1 "
                    "columns."
                )
            else:
                st.dataframe(metrics, use_container_width=True)
                st.bar_chart(
                    metrics.set_index("model")[["accuracy", "macro_f1"]]
                )

                chart_path = output_dir / "model_comparison.png"
                if chart_path.is_file():
                    st.image(
                        str(chart_path),
                        caption="Saved model comparison chart",
                        use_container_width=True,
                    )

                confusion_path = output_dir / "ensemble_confusion_matrix.png"
                if confusion_path.is_file():
                    st.image(
                        str(confusion_path),
                        caption="Ensemble confusion matrix",
                        use_container_width=True,
                    )
        except Exception as error:
            st.error(f"Could not read metrics: {error}")


# ---------------------------------------------------------------------------
# Prediction on an unseen image
# ---------------------------------------------------------------------------
st.header("Predict on an unseen image")

default_checkpoint = model_dir / "combined_ensemble.pt"
checkpoint_input = st.text_input(
    "Checkpoint path",
    str(default_checkpoint),
)
uploaded_image = st.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
)

if uploaded_image:
    try:
        image = Image.open(uploaded_image).convert("L")
        st.image(image, caption="Input image", width=320)

        checkpoint_path = project_path(checkpoint_input)
        if not checkpoint_path.is_file():
            st.error(f"Checkpoint not found: {checkpoint_path}")
        else:
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            loaded_models, classes = load_prediction_models(
                checkpoint_path, device
            )

            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225],
                ),
            ])
            input_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

            outputs = []
            with torch.inference_mode():
                for model_name, model in loaded_models:
                    probabilities = torch.softmax(
                        model(input_tensor), dim=1
                    )[0].cpu()
                    outputs.append((model_name, probabilities))

            ensemble_probabilities = torch.stack(
                [probabilities for _, probabilities in outputs]
            ).mean(dim=0)

            st.subheader(
                "Ensemble prediction"
                if len(outputs) > 1
                else "Individual model prediction"
            )
            ranked = sorted(
                zip(classes, ensemble_probabilities.tolist()),
                key=lambda item: item[1],
                reverse=True,
            )
            st.metric(
                "Top predicted label",
                ranked[0][0].title(),
                f"{ranked[0][1] * 100:.1f}% model score",
            )
            st.bar_chart(
                pd.DataFrame(
                    {"Model score": [score for _, score in ranked]},
                    index=[label for label, _ in ranked],
                )
            )

            if len(outputs) > 1:
                with st.expander("Individual model predictions"):
                    for model_name, probabilities in outputs:
                        best_index = probabilities.argmax().item()
                        st.write(
                            f"**{model_name}:** {classes[best_index]} "
                            f"({probabilities[best_index].item() * 100:.1f}%)"
                        )

            st.caption(
                "Scores are model outputs, not calibrated probabilities or "
                "verification of actual eye color."
            )
    except Exception as error:
        st.error(f"Prediction failed: {error}")
