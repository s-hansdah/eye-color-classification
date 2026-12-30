# Eye Image Classification Using Transfer Learning and Ensemble Learning

A project exploring eye-image classification with transfer learning. It trains and compares MobileNetV3-Small, ResNet18, and EfficientNet-B0, then combines their predictions using soft voting.

## Important limitation

Grayscale images do not reliably preserve original hue or color information. This project can evaluate statistical associations between image appearance and supplied labels, but cannot reliably establish a person's true eye color. Treat predictions as experimental model outputs, not biological measurements.

## Dataset setup

Organize images into label-named folders:

```text
data/
├── amber/
├── blue/
├── brown/
├── green/
├── grey/
└── hazel/
```

Alternatively, provide `data/labels.csv` with `image` and `label` columns:

```csv
image,label
amber/example1.bmp,amber
blue/example2.jpg,blue
brown/example3.png,brown
```

Use independently verified labels. Remove duplicate images. If multiple images belong to the same person, split by subject so images of the same person do not appear in both training and test sets.

## Installation

Run in PowerShell from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The first training run may need internet access to download pretrained torchvision weights.

## Train individual models

Train each transfer-learning model individually:

```powershell
python train.py --image-dir data --model mobilenet_v3_small --epochs 20
python train.py --image-dir data --model resnet18 --epochs 20
python train.py --image-dir data --model efficientnet_b0 --epochs 20
```

To use a labels CSV:

```powershell
python train.py --image-dir data --labels data\labels.csv --model resnet18 --epochs 10
```

Check `train.py` for the checkpoint output location and filename.

## Compare models and create the ensemble

After training the individual models, run:

```powershell
python model_comparison.py --image-dir data --model-dir models --output-dir results
```

For a labels CSV:

```powershell
python model_comparison.py --image-dir data --labels data\labels.csv --model-dir models --output-dir results
```

The script compares individual model performance with a soft-voting ensemble and is expected to save:

- `models/combined_ensemble.pt` — checkpoint containing the ensemble's component models.
- `results/model_comparison.csv` — accuracy and macro-F1 metrics.
- `results/model_comparison.png` — model comparison chart.
- `results/ensemble_confusion_matrix.png` — ensemble confusion matrix.

The three individual checkpoints must exist in `models/` before comparison can run. Check `model_comparison.py` for the expected checkpoint filenames.

## Predict from the command line

Predict with an individual checkpoint:

```powershell
python predict.py --image "path\to\eye.bmp" --checkpoint "models\best_resnet18.pt"
```

Predict with the saved ensemble:

```powershell
python predict.py --image "path\to\eye.bmp" --checkpoint "models\combined_ensemble.pt"
```

Alternatively, combine individual checkpoints during prediction:

```powershell
python predict.py --image "path\to\eye.bmp" --checkpoints "models\best_mobilenet_v3_small.pt" "models\best_resnet18.pt" "models\best_efficientnet_b0.pt" --plot-output "results\prediction.png"
```

See available options:

```powershell
python predict.py --help
python model_comparison.py --help
```

## Streamlit application

Start the application from the project directory:

```powershell
streamlit run app.py
```

The app provides controls for training individual models, training all models, creating the ensemble, visualizing metrics, and predicting on an uploaded image.

## Evaluation considerations

- Prefer a subject-level split to avoid data leakage between images of the same person.
- Keep a genuinely untouched test set where possible.
- Report macro-F1 and per-class recall alongside accuracy.
- Inspect the confusion matrix and compare against a majority-class baseline.
- Do not claim real-world eye-color accuracy without suitable validation data.

## Project files

- `train.py` — trains an individual transfer-learning model.
- `model_comparison.py` — compares models and creates the ensemble checkpoint.
- `predict.py` — command-line prediction with individual or ensemble checkpoints.
- `app.py` — Streamlit interface for training, comparison, and prediction.
- `data/` — images and optional `labels.csv`.
- `models/` — trained checkpoints.
- `results/` — comparison metrics and visualizations.
- `requirements.txt` — Python dependencies.
