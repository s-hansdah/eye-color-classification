from pathlib import Path
import csv

data_dir = Path("data") #path to the image directory
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

with open(data_dir / "labels.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["image", "label"])

    for label_dir in data_dir.iterdir():
        if not label_dir.is_dir():
            continue

        for image in label_dir.iterdir():
            if image.suffix.lower() in image_extensions:
                writer.writerow([str(image.as_posix()), label_dir.name])

print("Created data/labels.csv")