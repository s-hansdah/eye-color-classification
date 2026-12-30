import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import models, transforms

from train import EyeDataset, load_folder_labels, resolve_image_path


MODEL_NAMES = ("mobilenet_v3_small", "resnet18", "efficientnet_b0")


def load_model(model_name, checkpoint_path, device):
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
    except TypeError:
        # Compatibility with PyTorch versions without weights_only.
        checkpoint = torch.load(checkpoint_path, map_location=device)

    classes = checkpoint["classes"]
    num_classes = len(classes)

    # Use weights=None because the checkpoint supplies the trained weights.
    if model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, num_classes
        )
    elif model_name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    else:
        model = models.efficientnet_b0(weights=None)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, num_classes
        )

    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), classes


def load_labels(image_dir, labels_path):
    if labels_path:
        df = pd.read_csv(labels_path)
    elif (image_dir / "labels.csv").is_file():
        df = pd.read_csv(image_dir / "labels.csv")
    else:
        print("No labels.csv found; loading labels from subfolder names.")
        df = load_folder_labels(image_dir)

    if not {"image", "label"}.issubset(df.columns):
        raise ValueError("Labels must contain image and label columns.")

    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df["image"] = df["image"].astype(str).str.strip().str.replace(
        "\\", "/", regex=False
    )

    resolved = [resolve_image_path(image_dir, path) for path in df["image"]]
    missing = [
        recorded for recorded, path in zip(df["image"], resolved)
        if path is None
    ]
    if missing:
        raise FileNotFoundError(f"Missing image files, e.g. {missing[:5]}")

    df["image"] = [path.as_posix() for path in resolved]
    if df.empty:
        raise ValueError("No labeled images found.")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Compare individual eye-color models with their ensemble."
    )
    parser.add_argument("--image-dir", default="data")
    parser.add_argument("--labels", default=None)
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    df = load_labels(image_dir, args.labels)
    classes = sorted(df["label"].unique())
    if len(classes) < 2 or df["label"].value_counts().min() < 3:
        raise ValueError("Need at least 2 classes and 3 images per class.")

    _, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=args.seed,
        stratify=df["label"],
    )
    _, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=args.seed,
        stratify=temp_df["label"],
    )

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        ),
    ])
    dataset = EyeDataset(test_df, image_dir, classes, eval_transform)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_probabilities = {}
    true_labels = None
    ensemble_state_dicts = {}

    for model_name in MODEL_NAMES:
        checkpoint_path = model_dir / f"best_{model_name}.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}. "
                "Train each model first."
            )

        model, checkpoint_classes = load_model(
            model_name, checkpoint_path, device
        )
        if set(checkpoint_classes) != set(classes):
            raise ValueError(
                f"Classes in {checkpoint_path} do not match the dataset."
            )

        ensemble_state_dicts[model_name] = {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        }

        # Reorder outputs to match the dataset's class order.
        class_order = [checkpoint_classes.index(label) for label in classes]
        probabilities = []

        with torch.no_grad():
            for images, labels in loader:
                probs = torch.softmax(model(images.to(device)), dim=1)
                probabilities.append(probs[:, class_order].cpu().numpy())
                if model_name == MODEL_NAMES[0]:
                    if true_labels is None:
                        true_labels = []
                    true_labels.extend(labels.numpy())

        all_probabilities[model_name] = np.concatenate(probabilities)

    all_probabilities["soft_voting_ensemble"] = np.mean(
        list(all_probabilities.values()), axis=0
    )

    combined_path = model_dir / "combined_ensemble.pt"
    torch.save({
        "model_names": list(MODEL_NAMES),
        "classes": classes,
        "state_dicts": ensemble_state_dicts,
        "ensemble_method": "soft_voting",
    }, combined_path)
    print(f"Saved combined model: {combined_path}")

    y_true = np.asarray(true_labels)
    rows = []
    predictions = {}

    for name, probabilities in all_probabilities.items():
        y_pred = probabilities.argmax(axis=1)
        predictions[name] = y_pred
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(
                y_true, y_pred, average="macro", zero_division=0
            ),
        })

    results = pd.DataFrame(rows)
    csv_path = output_dir / "model_comparison.csv"
    results.to_csv(csv_path, index=False)
    print(results.to_string(index=False))

    ax = results.set_index("model")[["accuracy", "macro_f1"]].plot(
        kind="bar", figsize=(10, 6), ylim=(0, 1), rot=20
    )
    ax.set_title("Individual Models vs Soft-Voting Ensemble")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    chart_path = output_dir / "model_comparison.png"
    plt.savefig(chart_path, dpi=160)
    plt.close()

    ensemble_pred = predictions["soft_voting_ensemble"]
    cm = confusion_matrix(y_true, ensemble_pred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=range(len(classes)),
        yticks=range(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted",
        ylabel="Actual",
        title="Soft-Voting Ensemble Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center")
    fig.tight_layout()
    confusion_path = output_dir / "ensemble_confusion_matrix.png"
    fig.savefig(confusion_path, dpi=160)
    plt.close(fig)

    print(f"\nSaved metrics: {csv_path}")
    print(f"Saved comparison chart: {chart_path}")
    print(f"Saved ensemble confusion matrix: {confusion_path}")


if __name__ == "__main__":
    main()