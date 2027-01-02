# Iris Color Classification

This project uses machine learning to classify iris colors from images. It extracts visual features and compares multiple classification algorithms, including Random Forest, SVM, XGBoost, LightGBM, and Logistic Regression.

The best-performing models are combined into a hybrid ensemble for more reliable predictions.

## Features

- Extracts HOG, LAB histogram, and LAB statistical features
- Uses five-fold stratified cross-validation
- Compares models using accuracy, precision, recall, and F1-score
- Builds a soft-voting hybrid model
- Generates confusion matrices and model comparison charts
- Saves trained models and the label encoder
- Predicts the iris color of a custom image

## Models Used

- Random Forest
- Support Vector Machine with an RBF kernel
- XGBoost
- LightGBM
- Logistic Regression
- Soft-voting hybrid model based on the two best-performing classifiers

## Dataset

The project uses a color-labeled dataset of grayscaled iris images containing more than 900 images. The images are organized into folders according to their iris color.

The available classes are:

| Iris Color | Number of Images |
|------------|-----------------|
| Amber      | 170 |
| Blue       | 226 |
| Brown      | 207 |
| Green      | 220 |
| Grey       | 82 |
| Hazel      | 160 |

## Project Structure

```text
eye-color-classification/
├── data/
│   ├── amber/
│   ├── blue/
│   ├── brown/
│   ├── green/
│   ├── grey/
│   └── hazel/
├── results/
│   ├── individual_models.joblib
│   ├── hybrid_model.joblib
│   ├── label_encoder.joblib
│   ├── model_comparison.csv
│   └── confusion matrices
├── eye.png
├── iris_color_classification.ipynb
├── requirements.txt
└── README.md
```

Place the dataset folders inside `data` before running the notebook.

## Installation

Create a virtual environment and activate it:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Upgrade pip and install the required packages:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Project

Make sure the dataset is available inside the `data` folder, then start Jupyter Notebook:

```powershell
jupyter notebook
```

Open `iris_color_classification.ipynb` and run all cells from top to bottom.

The notebook performs the following steps:

1. Loads the images and assigns their class labels.
2. Resizes each image to `128 × 128` pixels.
3. Extracts HOG, LAB histogram, and LAB statistical features.
4. Splits the data into training and test sets.
5. Runs cross-validation for all models.
6. Selects the two best-performing models.
7. Creates a soft-voting hybrid model.
8. Evaluates the models and saves the results.

Supported image formats include JPG, JPEG, PNG, BMP, TIFF, and TIF.

## Feature Extraction

Each image is resized and converted into a single feature vector containing:

- HOG features for shape and texture
- 32-bin histograms for each LAB channel
- Channel mean
- Channel standard deviation
- 25th percentile
- 75th percentile

## Model Evaluation

The models are evaluated using:

- **Accuracy:** The percentage of correctly classified images
- **Macro Precision:** The average precision across all iris color classes
- **Macro Recall:** The average recall across all classes
- **Macro F1-score:** The balance between precision and recall
- **Confusion Matrix:** A visual summary of correct and incorrect predictions

Macro scores treat every color class equally, even when the classes contain different numbers of images.

## Hybrid Model

The hybrid model combines the two classifiers with the highest cross-validation F1-scores. It uses soft voting, so the final result is based on the average probability estimates from both models.

## Results

After running the notebook, the `results` directory will contain:

- `individual_models.joblib`
- `hybrid_model.joblib`
- `label_encoder.joblib`
- `model_comparison.csv`
- Confusion matrices for all models
- A chart comparing model accuracy and macro F1-score

## Predicting an Iris Color

Place any image e.g. `eye.png` in the project directory. The final notebook cell loads the image and compares predictions from every trained model:

```python
image_path = "./eye.png"
```

The output contains:

- The model name
- The predicted iris color
- The prediction confidence
- The probability of every available iris color

## Possible Applications

This project can be used for research and experimentation in areas such as:

- Biometric identification
- Medical image analysis
- Ophthalmic screening
- Iris image classification
- Machine learning feature comparison
- Ensemble model evaluation
