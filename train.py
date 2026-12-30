import argparse, copy, random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def resolve_image_path(image_dir, recorded_path):
    """Return an existing image path, supporting data/x and x relative paths."""
    image_dir = Path(image_dir)
    recorded_path = Path(str(recorded_path).strip().replace("\\", "/"))

    candidates = [
        image_dir / recorded_path,
        recorded_path,
        image_dir.parent / recorded_path,
    ]

    for candidate in candidates:
        if candidate.is_file():
            try:
                return candidate.resolve().relative_to(image_dir.resolve())
            except ValueError:
                return candidate.resolve()

    return None

class EyeDataset(Dataset):
    def __init__(self, frame, image_dir, classes, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.class_to_idx = {c: i for i, c in enumerate(classes)}

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        image_path = resolve_image_path(self.image_dir, row["image"])

        if image_path is None:
            raise FileNotFoundError(
                f"Could not find image: {row['image']}"
            )

        if not Path(image_path).is_absolute():
            image_path = self.image_dir / image_path

        image = Image.open(image_path).convert("L").convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, self.class_to_idx[row["label"]]

def make_model(name, num_classes):
    if name == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:
        raise ValueError("Unsupported model")

    return m

def load_folder_labels(image_dir):
    records = []

    for label_dir in sorted(Path(image_dir).iterdir(), key=lambda p: p.name.lower()):
        if not label_dir.is_dir():
            continue

        label = label_dir.name.lower().strip()

        for image in label_dir.iterdir():
            if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
                records.append({
                    "image": image.relative_to(image_dir).as_posix(),
                    "label": label
                })

    return pd.DataFrame(records)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mobilenet_v3_small",
                    choices=["mobilenet_v3_small", "resnet18", "efficientnet_b0"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--image-dir", default="data")
    ap.add_argument("--labels", default=None,
                    help="Optional CSV containing image,label columns")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_dir = Path(args.image_dir)

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    if args.labels:
        df = pd.read_csv(args.labels)
        if not {"image", "label"}.issubset(df.columns):
            raise ValueError("labels.csv must contain image,label columns")
        df["label"] = df["label"].astype(str).str.lower().str.strip()
    elif (image_dir / "labels.csv").is_file():
        df = pd.read_csv(image_dir / "labels.csv")
        if not {"image", "label"}.issubset(df.columns):
            raise ValueError("labels.csv must contain image,label columns")
        df["label"] = df["label"].astype(str).str.lower().str.strip()
    else:
        print("No labels.csv found; loading labels from subfolder names.")
        df = load_folder_labels(image_dir)

    df["image"] = df["image"].astype(str).str.strip().str.replace("\\", "/", regex=False)

    resolved_images = [
        resolve_image_path(image_dir, recorded_path)
        for recorded_path in df["image"]
    ]

    missing = [
        recorded
        for recorded, resolved in zip(df["image"], resolved_images)
        if resolved is None
    ]

    if missing:
        raise FileNotFoundError(f"Missing image files, e.g. {missing[:5]}")

    df["image"] = [
        path.as_posix() if isinstance(path, Path) else str(path)
        for path in resolved_images
    ]

    if df.empty:
        raise ValueError("No labeled images found.")

    classes = sorted(df["label"].unique())
    counts = df["label"].value_counts()

    if len(classes) < 2 or counts.min() < 3:
        raise ValueError(
            "Need at least 2 classes and at least 3 images per class."
        )

    print("Classes:", classes)
    print("Class counts:\n", counts)

    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=args.seed, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=args.seed,
        stratify=temp_df["label"]
    )

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    train_ds = EyeDataset(train_df, image_dir, classes, train_tf)
    val_ds = EyeDataset(val_df, image_dir, classes, eval_tf)
    test_ds = EyeDataset(test_df, image_dir, classes, eval_tf)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = make_model(args.model, len(classes)).to(device)

    for parameter in model.parameters():
        parameter.requires_grad = False

    if args.model == "resnet18":
        for parameter in model.fc.parameters():
            parameter.requires_grad = True
    else:
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True

    weights = compute_class_weight(
        "balanced",
        classes=np.array(classes),
        y=train_df["label"]
    )
    class_weight = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weight)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3
    )

    best_f1, best_state, patience = -1, None, 5
    wait = 0

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0

        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)

        model.eval()
        yt, yp = [], []

        with torch.no_grad():
            for x, y in val_dl:
                prediction = model(x.to(device)).argmax(1).cpu().numpy()
                yp.extend(prediction)
                yt.extend(y.numpy())

        val_f1 = f1_score(yt, yp, average="macro", zero_division=0)
        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"loss={total_loss / len(train_ds):.4f} "
            f"val_macro_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")

    model.load_state_dict(best_state)
    model.eval()
    yt, yp = [], []

    with torch.no_grad():
        for x, y in test_dl:
            yp.extend(model(x.to(device)).argmax(1).cpu().numpy())
            yt.extend(y.numpy())

    present = sorted(set(yt) | set(yp))
    names = [classes[i] for i in present]

    print("\nTest accuracy:", round(accuracy_score(yt, yp), 4))
    print("Test macro-F1:",
          round(f1_score(yt, yp, average="macro", zero_division=0), 4))
    print(classification_report(
        yt, yp, labels=present, target_names=names, zero_division=0
    ))

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    checkpoint = f"models/best_{args.model}.pt"

    torch.save({
        "model_name": args.model,
        "classes": classes,
        "state_dict": model.state_dict()
    }, checkpoint)

    cm = confusion_matrix(yt, yp, labels=present)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d",
        xticklabels=names, yticklabels=names, cmap="Blues"
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{args.model} test confusion matrix")
    plt.tight_layout()
    plt.savefig(
        f"results/{args.model}_confusion_matrix.png",
        dpi=160
    )

    print(f"Saved checkpoint: {checkpoint}")

if __name__ == "__main__":
    main()