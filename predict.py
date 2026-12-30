import argparse
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


MODEL_NAMES = (
    "mobilenet_v3_small",
    "resnet18",
    "efficientnet_b0",
)


def build_model(name, num_classes):
    if name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features, num_classes
        )
    elif name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features, num_classes
        )
    else:
        raise ValueError(f"Unsupported model: {name}")
    return model


def read_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def load_models(checkpoint_path, device):
    checkpoint = read_checkpoint(checkpoint_path, device)
    classes = checkpoint.get("classes", checkpoint.get("class_names"))
    if not classes:
        raise ValueError(f"No class names found in checkpoint: {checkpoint_path}")

    loaded = []

    if "state_dicts" in checkpoint:
        for name in checkpoint["model_names"]:
            model = build_model(name, len(classes))
            model.load_state_dict(checkpoint["state_dicts"][name])
            loaded.append((name, model.to(device).eval(), list(classes)))
    else:
        name = checkpoint.get("model_name")
        if not name:
            name = next(
                (
                    model_name
                    for model_name in MODEL_NAMES
                    if model_name in Path(checkpoint_path).stem
                ),
                None,
            )
        if not name:
            raise ValueError(
                f"Cannot determine model type from checkpoint: {checkpoint_path}"
            )

        state_dict = checkpoint.get(
            "state_dict", checkpoint.get("model_state_dict")
        )
        if state_dict is None:
            raise ValueError(f"No model weights in checkpoint: {checkpoint_path}")

        model = build_model(name, len(classes))
        model.load_state_dict(state_dict)
        loaded.append((name, model.to(device).eval(), list(classes)))

    return loaded


def main():
    parser = argparse.ArgumentParser(
        description="Predict using an individual model or an ensemble."
    )
    checkpoint_group = parser.add_mutually_exclusive_group(required=True)
    checkpoint_group.add_argument(
        "--checkpoint",
        help="Individual checkpoint or combined_ensemble.pt",
    )
    checkpoint_group.add_argument(
        "--checkpoints",
        nargs="+",
        help="Multiple individual checkpoints to ensemble",
    )
    parser.add_argument("--image", required=True, help="Input image file")
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        help="Optional ensemble weights, one per loaded model",
    )
    parser.add_argument(
        "--plot-output",
        help="Optional output path for the prediction chart",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_file():
        parser.error(f"Image not found: {image_path}")

    checkpoint_paths = (
        [args.checkpoint] if args.checkpoint else args.checkpoints
    )
    for checkpoint_path in checkpoint_paths:
        if not Path(checkpoint_path).is_file():
            parser.error(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_to_run = []
    for checkpoint_path in checkpoint_paths:
        models_to_run.extend(load_models(checkpoint_path, device))

    class_names = models_to_run[0][2]
    for name, _, model_classes in models_to_run:
        if set(model_classes) != set(class_names):
            raise ValueError(f"Class labels differ for model {name}.")

    if args.weights is None:
        weights = [1.0] * len(models_to_run)
    else:
        if len(args.weights) != len(models_to_run):
            parser.error(f"Provide exactly {len(models_to_run)} weights.")
        if any(weight < 0 for weight in args.weights):
            parser.error("Weights cannot be negative.")
        weights = args.weights

    total_weight = sum(weights)
    if total_weight <= 0:
        parser.error("At least one weight must be greater than zero.")
    weights = [weight / total_weight for weight in weights]

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        ),
    ])
    image = Image.open(image_path).convert("L").convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    individual_probabilities = []
    with torch.inference_mode():
        for (name, model, model_classes), weight in zip(models_to_run, weights):
            probabilities = torch.softmax(model(input_tensor), dim=1)[0]
            class_order = [model_classes.index(label) for label in class_names]
            probabilities = probabilities[class_order].cpu()
            individual_probabilities.append((name, probabilities, weight))

    combined_probabilities = sum(
        probabilities * weight
        for _, probabilities, weight in individual_probabilities
    )

    print(f"Device: {device}")
    for name, probabilities, _ in individual_probabilities:
        best = probabilities.argmax().item()
        print(
            f"{name}: {class_names[best]} "
            f"({probabilities[best].item() * 100:.2f}%)"
        )

    if len(individual_probabilities) > 1:
        print("\nEnsemble scores:")
        for index in combined_probabilities.argsort(descending=True):
            print(
                f"{class_names[index]}: "
                f"{combined_probabilities[index].item() * 100:.2f}%"
            )

    prediction = combined_probabilities.argmax().item()
    print(f"\nPredicted class: {class_names[prediction]}")
    #print("Note: Experimental model output; not verification of actual eye color.")

    if args.plot_output:
        import matplotlib.pyplot as plt

        series = [
            (name, probabilities.tolist())
            for name, probabilities, _ in individual_probabilities
        ]
        if len(individual_probabilities) > 1:
            series.append(("Ensemble", combined_probabilities.tolist()))

        fig, ax = plt.subplots(figsize=(10, 6))
        positions = range(len(class_names))
        width = 0.8 / len(series)

        for index, (name, values) in enumerate(series):
            offset = (index - (len(series) - 1) / 2) * width
            ax.bar(
                [position + offset for position in positions],
                values,
                width,
                label=name,
            )

        ax.set_title("Prediction Scores")
        ax.set_ylabel("Score")
        ax.set_xticks(list(positions))
        ax.set_xticklabels(class_names, rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.legend()
        fig.tight_layout()

        plot_path = Path(args.plot_output)
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path, dpi=160)
        plt.close(fig)
        print(f"Chart saved to: {plot_path}")


if __name__ == "__main__":
    main()
